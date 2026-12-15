"""Compare local BM25 and Hybrid encoders on the frozen development set only."""

import argparse
import hashlib
import inspect
import json
import os
import platform
import random
import re
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean
from time import perf_counter

from news_rag import rag, retrieval
from news_rag.rag import CONTACT, select_context

try:
    from .prepare_benchmark import RESEARCH_ROOT, cover_quote, file_hash, timestamp
except ImportError:
    from prepare_benchmark import RESEARCH_ROOT, cover_quote, file_hash, timestamp

DEFAULT_PROTOCOL = RESEARCH_ROOT / "experiments/retrieval_dev_protocol.json"
ENCODER_PROTOCOL = "hw3-embedding-dev-v1"
PROTOCOL = {
    "candidates": 20,
    "context_fragments": 8,
    "context_chars": 17000,
    "context_policy": "production select_context: whole excerpts, dedup, at most 2 per document",
    "hybrid_branch_candidates": 50,
    "rrf_k": 60,
    "reranker": None,
    "time_decay": False,
    "source_freshness_filter": False,
    "positive_label": "answer",
    "metric": "seed fact coverage: OR between sets, AND within each set; exact quote spans",
    "bootstrap_group": "split_group",
    "bootstrap_seed": 20261205,
    "bootstrap_resamples": 10000,
}
METRICS = [
    "seed_fact_recall@5",
    "seed_fact_recall@10",
    "seed_fact_recall@20",
    "seed_fact_recall@context",
    "all_seed_facts@20",
    "all_seed_facts_in_context",
]


KNOWN_POLICIES = {"observed-version-v1", "first-version-by-publication-v2"}
DEFAULT_LABEL_COUNTS = {"answer": 40, "insufficient_evidence": 8, "needs_clarification": 2}


def dev_expectations(manifest):
    declared = "dev_label_counts" in manifest or "dev_fact_count" in manifest
    if declared or manifest.get("schema_version") == "hw3-benchmark-v2":
        if not {"dev_label_counts", "dev_fact_count"} <= manifest.keys():
            raise ValueError("Declare both dev label and fact denominators")
        counts, facts = manifest["dev_label_counts"], manifest["dev_fact_count"]
    else:
        counts, facts = DEFAULT_LABEL_COUNTS, 73
    if (
        not isinstance(counts, dict)
        or counts.keys() != DEFAULT_LABEL_COUNTS.keys()
        or any(type(n) is not int or n < 0 for n in counts.values())
        or sum(counts.values()) != 50
        or counts["answer"] < 1
        or type(facts) is not int
        or facts < counts["answer"]
    ):
        raise ValueError("Invalid declared dev denominators")
    return counts, facts


def validate_facts(rows, expected):
    if (
        any(
            not isinstance(row.get("facts"), list)
            or bool(row["facts"]) != (row["expected_action"] == "answer")
            for row in rows
        )
        or sum(len(row["facts"]) for row in rows) != expected
    ):
        raise ValueError("Unexpected fact denominator or action/fact mismatch")


def check_policy(info, expected):
    if (
        info.get("availability_policy") not in KNOWN_POLICIES
        or info.get("availability_policy") != expected
    ):
        raise ValueError("Index availability policy differs from the frozen bank")


def read_dev(data):
    manifest = json.loads((data / "manifest.json").read_text())
    if (
        manifest.get("schema_version") not in {"hw3-benchmark-v1", "hw3-benchmark-v2"}
        or manifest.get("frozen") is not True
        or manifest.get("counts") != {"dev": 50, "test": 50, "reserve": 23}
    ):
        raise ValueError("A frozen hw3-benchmark-v1 bank with 50 dev questions is required")
    if not {"questions.jsonl", "gold.jsonl"} <= manifest["files"].keys():
        raise ValueError("Missing frozen bank hashes")
    for name, metadata in manifest["files"].items():
        path = (data / name).resolve()
        if not path.is_relative_to(data.resolve()):
            raise ValueError("Unsafe manifest path")
        if path.stat().st_size != metadata["bytes"] or file_hash(path) != metadata["sha256"]:
            raise ValueError(f"Frozen file changed: {name}")
    questions = [json.loads(line) for line in (data / "questions.jsonl").read_text().splitlines()]
    if len({q["qid"] for q in questions}) != len(questions):
        raise ValueError("Duplicate question IDs")
    dev = {q["qid"]: q for q in questions if q["split"] == "dev"}
    selected = []
    for line in (data / "gold.jsonl").read_text().splitlines():
        match = re.search(r'"qid"\s*:\s*"(nr-\d{3})"', line)
        if match and match[1] in dev:
            gold = json.loads(line)
            selected.append({**dev[gold["qid"]], **gold})
    counts, facts = dev_expectations(manifest)
    require_dev(selected, counts)
    validate_facts(selected, facts)
    if "dev_ids" in manifest and set(manifest["dev_ids"]) != {row["qid"] for row in selected}:
        raise ValueError("Frozen dev IDs differ")
    return sorted(selected, key=lambda row: row["qid"]), manifest


def require_dev(rows, expected_counts=None):
    expected_counts = DEFAULT_LABEL_COUNTS if expected_counts is None else expected_counts
    if (
        set(expected_counts) != set(DEFAULT_LABEL_COUNTS)
        or any(type(n) is not int or n < 0 for n in expected_counts.values())
        or sum(expected_counts.values()) != 50
        or len(rows) != 50
        or len({r["qid"] for r in rows}) != 50
        or any(r["split"] != "dev" for r in rows)
        or Counter(r["expected_action"] for r in rows) != expected_counts
    ):
        raise ValueError("Only the full frozen dev set with the declared label counts is allowed")


def coverage(row, hits):
    found = set()
    for ref in row["evidence"]:
        try:
            cover_quote(ref, [h for h in hits if h["version_id"] == ref["version_id"]])
        except ValueError:
            continue
        found.add(ref["ref_id"])
    facts = [
        fact["id"]
        for fact in row["facts"]
        if any(set(group) <= found for group in fact["evidence_sets"])
    ]
    return {
        "reference_ids": sorted(found),
        "fact_ids": facts,
        "required_facts": len(row["facts"]),
        "fraction": len(facts) / len(row["facts"]) if row["facts"] else None,
        "all_facts": len(facts) == len(row["facts"]) if row["facts"] else None,
    }


def visible_context_spans(context, hits):
    """Keep source coordinates while excluding contact text hidden by production packing."""
    by_id = {hit["chunk_id"]: hit for hit in hits}
    spans = []
    for packed in context:
        hit = by_id[packed["chunk_id"]]
        if packed["text"] != CONTACT.sub("[контакт скрыт]", hit["text"]):
            raise ValueError("Context differs from production contact sanitization")
        cursor = 0
        for match in CONTACT.finditer(hit["text"]):
            if cursor < match.start():
                spans.append(
                    {
                        **hit,
                        "start": hit["start"] + cursor,
                        "end": hit["start"] + match.start(),
                        "text": hit["text"][cursor : match.start()],
                    }
                )
            cursor = match.end()
        if cursor < len(hit["text"]):
            spans.append({**hit, "start": hit["start"] + cursor, "text": hit["text"][cursor:]})
    return spans


def diagnostic(row, hits, context):
    covered = {str(k): coverage(row, hits[:k]) for k in [5, 10, 20]}
    covered["context"] = coverage(row, visible_context_spans(context, hits))
    first = {fact["id"]: None for fact in row["facts"]}
    first_all = None
    for rank in range(1, len(hits) + 1):
        current = coverage(row, hits[:rank])
        for fact_id in current["fact_ids"]:
            if first[fact_id] is None:
                first[fact_id] = rank
        if current["all_facts"] and first_all is None:
            first_all = rank
    values = {}
    if row["expected_action"] == "answer":
        values = {
            f"seed_fact_recall@{key}": covered[key]["fraction"]
            for key in ["5", "10", "20", "context"]
        }
        values.update(
            {
                ("all_seed_facts@20" if key == "20" else "all_seed_facts_in_context"): int(
                    covered[key]["all_facts"]
                )
                for key in ["20", "context"]
            }
        )
    return {
        "coverage": covered,
        "metrics": values,
        "first_complete_fact_rank": first,
        "first_all_facts_rank": first_all,
    }


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    offset = (len(values) - 1) * p
    left = int(offset)
    return values[left] + (values[min(left + 1, len(values) - 1)] - values[left]) * (offset - left)


def latency_summary(values):
    return {"n": len(values), "p50_ms": percentile(values, 0.5), "p95_ms": percentile(values, 0.95)}


def summarize(queries):
    positives = [q for q in queries if q["expected_action"] == "answer"]
    require_dev(queries, dict(Counter(q["expected_action"] for q in queries)))
    if not positives:
        raise ValueError("No answerable questions")
    searches = [q["retrieval_ms"] for q in queries if q["search_executed"]]
    return {
        "queries": 50,
        "answerable_questions": len(positives),
        "positive_groups": len({q["split_group"] for q in positives}),
        "required_positive_facts": sum(q["coverage"]["20"]["required_facts"] for q in positives),
        "label_counts": dict(Counter(q["expected_action"] for q in queries)),
        "historical_empty_corpus": sum(not q["search_executed"] for q in queries),
        "current_searches": len(searches),
        "question_macro": {
            metric: mean(q["metrics"][metric] for q in positives) for metric in METRICS
        },
        "fact_micro": {
            f"seed_fact_recall@{key}": sum(len(q["coverage"][key]["fact_ids"]) for q in positives)
            / sum(q["coverage"][key]["required_facts"] for q in positives)
            for key in ["5", "10", "20", "context"]
        },
        "retrieval_latency_current": latency_summary(searches),
        "first_current_search_ms": searches[0] if searches else None,
        "retrieval_latency_after_first": latency_summary(searches[1:]),
        "nonanswer_candidate_counts": [
            {
                "qid": q["qid"],
                "label": q["expected_action"],
                "candidates": len(q["top"]),
                "search_executed": q["search_executed"],
            }
            for q in queries
            if q["expected_action"] != "answer"
        ],
    }


def paired_bootstrap(baseline, hybrid):
    if hybrid["mode"] != "hybrid" or baseline["mode"] not in {"bm25", "hybrid"}:
        raise ValueError("Paired comparison needs BM25 or Hybrid baseline and Hybrid results")
    direction = "hybrid minus bm25"
    if baseline["mode"] == "hybrid":
        before_model = baseline["encoder"]["model"]
        after_model = hybrid["encoder"]["model"]
        if hybrid["protocol"].get("encoder_comparison") != ENCODER_PROTOCOL or (
            before_model == after_model
            or baseline["runtime"]["requested_device"] != hybrid["runtime"]["requested_device"]
        ):
            raise ValueError("Paired Hybrid runs need different registered encoders on one device")
        direction = f"{after_model} minus {before_model}"
    for key in ["protocol", "inputs", "code_sha256"]:
        if baseline[key] != hybrid[key]:
            raise ValueError(f"Paired run differs in {key}")
    before = {q["qid"]: q for q in baseline["queries"]}
    after = {q["qid"]: q for q in hybrid["queries"]}
    if (
        before.keys() != after.keys()
        or len(before) != 50
        or len(baseline["queries"]) != 50
        or len(hybrid["queries"]) != 50
        or any(row["expected_action"] not in DEFAULT_LABEL_COUNTS for row in before.values())
    ):
        raise ValueError("Paired runs must contain the same 50 dev questions")
    groups = defaultdict(list)
    for qid, row in before.items():
        other = after[qid]
        for key in ["question_sha256", "as_of", "expected_action", "split_group"]:
            if row[key] != other[key]:
                raise ValueError(f"Paired query differs: {qid}/{key}")
        if row["expected_action"] == "answer":
            groups[row["split_group"]].append(qid)
    names = sorted(groups)
    if not names:
        raise ValueError("No answerable questions for paired comparison")
    sums = {
        name: {
            metric: sum(
                after[q]["metrics"][metric] - before[q]["metrics"][metric] for q in groups[name]
            )
            for metric in METRICS
        }
        for name in names
    }
    samples = {metric: [] for metric in METRICS}
    rng = random.Random(PROTOCOL["bootstrap_seed"])
    for _ in range(PROTOCOL["bootstrap_resamples"]):
        drawn = rng.choices(names, k=len(names))
        denominator = sum(len(groups[name]) for name in drawn)
        for metric in METRICS:
            samples[metric].append(sum(sums[name][metric] for name in drawn) / denominator)
    return {
        "direction": direction,
        "groups": len(names),
        "questions": sum(len(group) for group in groups.values()),
        "group_key": "split_group",
        "resamples": PROTOCOL["bootstrap_resamples"],
        "seed": PROTOCOL["bootstrap_seed"],
        "estimand": "question-macro paired difference; cluster resampling",
        "metrics": {
            metric: {
                "delta": hybrid["summary"]["question_macro"][metric]
                - baseline["summary"]["question_macro"][metric],
                "percentile_ci95": [
                    percentile(samples[metric], 0.025),
                    percentile(samples[metric], 0.975),
                ],
            }
            for metric in METRICS
        },
    }


def hit_metadata(hit, rank, available):
    return {
        "rank": rank,
        **{
            key: hit.get(key)
            for key in [
                "chunk_id",
                "version_id",
                "id",
                "url",
                "corpus",
                "start",
                "end",
                "published_at",
                "observed_at",
                "score",
            ]
        },
        "available_at": available[hit["version_id"]],
        "text_sha256": hashlib.sha256(hit["text"].encode()).hexdigest(),
    }


def allow_historical_statistics(registered, policy):
    scope = registered.get("historical_bm25_statistics")
    if scope is None:
        return False
    if scope != "whole-corpus-mvp" or policy != "first-version-by-publication-v2":
        raise ValueError("Whole-corpus historical BM25 statistics require explicit MVP v2 policy")
    return True


def validate_protocol(path, inputs, manifest, embedder="bge-m3"):
    registered = json.loads(path.read_text())
    allow_historical_statistics(registered, manifest["index"]["availability_policy"])
    version = registered.get("protocol")
    hybrid = {
        "lexical_depth": PROTOCOL["hybrid_branch_candidates"],
        "dense_depth": PROTOCOL["hybrid_branch_candidates"],
        "rrf_k": PROTOCOL["rrf_k"],
    }
    if version == ENCODER_PROTOCOL:
        encoders = registered.get("hybrid", {}).get("encoders", {})
        if set(encoders) != {"bge-m3", "e5-small", "e5-base"} or embedder not in encoders:
            raise ValueError("Register all three Hybrid encoders")
        for name, arm in encoders.items():
            spec = retrieval.model_spec(name)
            if any(arm.get(key) != value for key, value in spec.items()) or not re.fullmatch(
                r"[0-9a-f]{64}", arm.get("vectors_sha256", "")
            ):
                raise ValueError(f"Invalid registered encoder or vectors: {name}")
        hybrid["encoders"] = encoders
    elif version == "hw3-retrieval-dev-v1" and embedder == "bge-m3":
        spec = retrieval.model_spec(embedder)
        hybrid.update(embedder=spec["model"], revision=spec["revision"])
    else:
        raise ValueError("A matching pre-registered retrieval protocol is required")
    expected = {
        "bank_manifest_sha256": inputs["bank_manifest_sha256"],
        "snapshot": manifest["index"],
        "candidate_depth": PROTOCOL["candidates"],
        "context": {
            "chunks": PROTOCOL["context_fragments"],
            "characters": PROTOCOL["context_chars"],
            "max_chunks_per_document": 2,
            "production_selector": True,
            "whole_chunks": True,
            "deduplicate_text": True,
        },
        "hybrid": hybrid,
        "reranker": PROTOCOL["reranker"],
        "time_decay": PROTOCOL["time_decay"],
    }
    if (
        registered.get("registered_before_new_retrieval_results") is not True
        or registered.get("snapshot", {}).get("sha256") != inputs["index_sha256"]
    ):
        raise ValueError("A matching pre-registered retrieval protocol is required")
    for key, value in expected.items():
        if registered.get(key) != value:
            raise ValueError(f"Registered protocol differs in {key}")
    for key, value in {
        "paired_unit": PROTOCOL["bootstrap_group"],
        "iterations": PROTOCOL["bootstrap_resamples"],
        "seed": PROTOCOL["bootstrap_seed"],
        "confidence": 0.95,
    }.items():
        if registered.get("bootstrap", {}).get(key) != value:
            raise ValueError(f"Registered protocol differs in bootstrap/{key}")
    return file_hash(path)


def run(args):
    started = perf_counter()
    if args.out.exists():
        raise FileExistsError(f"Choose a new --out; existing results stay immutable: {args.out}")
    rows, manifest = read_dev(args.data)
    require_dev(rows, dev_expectations(manifest)[0])
    index_sha = file_hash(args.index)
    if index_sha != manifest["index"]["sha256"]:
        raise ValueError("Index SHA256 differs from the frozen benchmark")
    inputs = {
        "bank_manifest_sha256": file_hash(args.data / "manifest.json"),
        "index_sha256": index_sha,
    }
    inputs["registered_protocol_sha256"] = validate_protocol(
        args.protocol, inputs, manifest, args.embedder
    )
    registered = json.loads(args.protocol.read_text())
    compare_encoders = registered["protocol"] == ENCODER_PROTOCOL
    if compare_encoders and (args.mode != "hybrid" or registered.get("device") != args.device):
        raise ValueError("Encoder comparison requires Hybrid on the registered device")
    if set(registered["dev_ids"]) != {row["qid"] for row in rows}:
        raise ValueError("Registered dev IDs differ from the frozen bank")
    protocol = {
        **PROTOCOL,
        "historical_bm25_statistics": registered.get("historical_bm25_statistics"),
        "context_implementation_sha256": hashlib.sha256(
            inspect.getsource(select_context).encode()
        ).hexdigest(),
    }
    if compare_encoders:
        protocol["encoder_comparison"] = ENCODER_PROTOCOL
    encoder, vectors, encoder_load_ms = None, None, 0.0
    with closing(retrieval.open_index(args.index)) as db:
        info = retrieval.snapshot(db)
        if (
            info["id"] != manifest["index"]["snapshot_id"]
            or info.get("format") != 2
            or info.get("build_as_of") is not None
            or info.get("source_freshness") != 1
        ):
            raise ValueError("The recorded whole-corpus index is required")
        check_policy(info, manifest["index"]["availability_policy"])
        bounds = db.execute(
            "SELECT MIN(available_at),MAX(available_at) FROM documents "
            "WHERE searchable=1 AND deleted=0"
        ).fetchone()
        if not bounds[0] or not bounds[1]:
            raise ValueError("Empty or unversioned index")
        if args.mode == "hybrid":
            import numpy as np

            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            path = retrieval.check_vectors(args.index, info, args.embedder)
            array = np.load(path / "vectors.npy", mmap_mode="r", allow_pickle=False)
            vectors = {
                "metadata": json.loads((path / "metadata.json").read_text()),
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "vectors_sha256": file_hash(path / "vectors.npy"),
                "metadata_sha256": file_hash(path / "metadata.json"),
            }
            del array
            if compare_encoders and (
                vectors["vectors_sha256"]
                != registered["hybrid"]["encoders"][args.embedder]["vectors_sha256"]
                or vectors["metadata"].get("truncated") != 0
                or vectors["dtype"] != "float32"
            ):
                raise ValueError("Use the registered untruncated float32 embeddings")
            cold = perf_counter()
            model = retrieval.load_encoder(retrieval.model_spec(args.embedder), args.device)
            encoder_load_ms = (perf_counter() - cold) * 1000
            encoder = {
                **retrieval.model_spec(args.embedder),
                "device": str(model.device),
                "parameter_dtype": str(next(model.parameters()).dtype),
            }
            if compare_encoders:
                lengths = model.tokenizer(
                    [encoder["query_prefix"] + row["question"] for row in rows],
                    truncation=False,
                    return_length=True,
                    verbose=False,
                )["length"]
                if (
                    max(lengths) > model.max_seq_length
                    or encoder["parameter_dtype"] != "torch.float32"
                ):
                    raise ValueError("Encoder comparison needs untruncated float32 query inference")
                encoder.update(max_query_tokens=max(lengths), max_seq_length=model.max_seq_length)
        validation_ms = (perf_counter() - started) * 1000 - encoder_load_ms
        queries = []
        for row in rows:
            cutoff = timestamp(row["as_of"])
            policy_proof = None
            if cutoff < timestamp(bounds[0]):
                predicate, params = retrieval.time_filter(info, cutoff, None, None, None)
                sql = f"SELECT COUNT(*) FROM documents d WHERE {predicate}"
                count = db.execute(sql, params).fetchone()[0]
                if count != 0:
                    raise ValueError("Historical empty-corpus proof failed")
                policy_proof = {
                    "sql": sql,
                    "parameters": params,
                    "eligible_documents": count,
                    "minimum_corpus_available_at": bounds[0],
                    "reason": "no observed documents at cutoff",
                }
                hits, retrieval_ms, executed = [], None, False
            else:
                if cutoff < timestamp(bounds[1]):
                    if not allow_historical_statistics(registered, info["availability_policy"]):
                        raise ValueError(
                            "Nonempty historical retrieval requires an index "
                            "without future BM25 stats"
                        )
                    predicate, params = retrieval.time_filter(info, cutoff, None, None, None)
                    sql = f"SELECT COUNT(*) FROM documents d WHERE {predicate}"
                    policy_proof = {
                        "sql": sql,
                        "parameters": params,
                        "eligible_documents": db.execute(sql, params).fetchone()[0],
                        "historical_bm25_statistics": "whole-corpus-mvp",
                        "scope": (
                            "Whole-corpus IDF affects ranking only; source texts are as_of-filtered"
                        ),
                    }
                before = perf_counter()
                hits = retrieval.search(
                    db,
                    row["question"],
                    mode=args.mode,
                    top=20,
                    index=args.index,
                    embedder=args.embedder,
                    device=args.device,
                    as_of=cutoff,
                )
                retrieval_ms, executed = (perf_counter() - before) * 1000, True
            ids = [hit["chunk_id"] for hit in hits]
            if len(set(ids)) != len(ids) or len(ids) > 20:
                raise ValueError("Duplicate or excess candidates")
            if [h["chunk_id"] for h in retrieval.eligible_hits(db, ids, as_of=cutoff)] != ids:
                raise ValueError("Retrieved inadmissible evidence")
            context = list(select_context(hits, 8, 17000).values())
            if len(context) > 8 or sum(len(h["text"]) for h in context) > 17000:
                raise ValueError("Production context budget exceeded")
            available = {
                hit["version_id"]: db.execute(
                    "SELECT available_at FROM documents WHERE version_id=?", (hit["version_id"],)
                ).fetchone()[0]
                for hit in hits
            }
            queries.append(
                {
                    "qid": row["qid"],
                    "split": "dev",
                    "expected_action": row["expected_action"],
                    "split_group": row["split_group"],
                    "topic": row["topic"],
                    "origin": "+".join(sorted({ref["corpus"] for ref in row["evidence"]}))
                    or "control",
                    "as_of": row["as_of"],
                    "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest(),
                    "search_executed": executed,
                    "retrieval_ms": retrieval_ms,
                    "policy_proof": policy_proof,
                    "top": [hit_metadata(h, rank, available) for rank, h in enumerate(hits, 1)],
                    "context": {
                        "chunk_ids": [h["chunk_id"] for h in context],
                        "characters": sum(len(h["text"]) for h in context),
                        "fragments": len(context),
                    },
                    **diagnostic(row, hits, context),
                }
            )
            print(
                args.mode,
                len(queries),
                "/50",
                row["qid"],
                "search" if executed else "empty-corpus",
                flush=True,
            )
    result = {
        "schema_version": "hw3-dev-retrieval-v1",
        "mode": args.mode,
        "protocol": protocol,
        "inputs": inputs,
        "index": {
            "snapshot_id": info["id"],
            "availability_policy": info["availability_policy"],
            "minimum_available_at": bounds[0],
            "maximum_available_at": bounds[1],
        },
        "encoder": encoder,
        "vectors": vectors,
        "queries": queries,
        "summary": summarize(queries),
        "runtime": {
            "wall_ms": (perf_counter() - started) * 1000,
            "validation_ms": validation_ms,
            "encoder_cold_load_ms": encoder_load_ms,
            "requested_device": args.device,
            "actual_search_device": "cpu" if args.mode == "bm25" else f"cpu + {encoder['device']}",
            "hardware": platform.platform(),
            "cpu_count": os.cpu_count(),
            "cold_definition": (
                "First process query; OS page cache not flushed; encoder load reported separately"
            ),
        },
        "code_sha256": {
            "runner": file_hash(Path(__file__)),
            "retrieval": file_hash(Path(retrieval.__file__)),
            "context": file_hash(Path(rag.__file__)),
            "coverage_helper": file_hash(Path(inspect.getfile(cover_quote))),
        },
        "generator_prompt_sha256": None,
        "llm_calls": 0,
        "test_inference_runs": 0,
        "limitations": [
            "Incomplete seed gold: diagnostic fact coverage, not exhaustive recall or precision.",
            "No nDCG: the full retrieved pool has not been graded.",
            "Retrieval latency excludes generation and is not end-to-end RAG SLA.",
            "Nonanswers are logged separately and excluded from positive recall denominators.",
            "Context coverage uses source-coordinate spans visible after contact masking.",
            "Labels are LLM-assisted; there is no independent expert annotation.",
        ],
    }
    if args.baseline is not None:
        result["paired_bootstrap"] = paired_bootstrap(json.loads(args.baseline.read_text()), result)
    if file_hash(args.data / "manifest.json") != inputs["bank_manifest_sha256"]:
        raise ValueError("The frozen bank manifest changed during retrieval")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(args.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else RESEARCH_ROOT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["bm25", "hybrid"])
    parser.add_argument("--embedder", default="bge-m3", choices=tuple(retrieval.EMBEDDERS))
    parser.add_argument("--index", required=True, type=project_path)
    parser.add_argument("--data", required=True, type=project_path)
    parser.add_argument("--out", required=True, type=project_path, help="New JSON result file")
    parser.add_argument(
        "--protocol",
        type=project_path,
        default=DEFAULT_PROTOCOL,
        help="Registered protocol JSON; defaults to experiments/retrieval_dev_protocol.json",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument(
        "--baseline",
        type=project_path,
        help="BM25 or registered Hybrid JSON for paired 10000-resample cluster bootstrap",
    )
    args = parser.parse_args()
    if args.baseline is not None and args.mode != "hybrid":
        parser.error("--baseline is only valid for a Hybrid run")
    result = run(args)
    print(
        json.dumps(
            {"out": str(args.out), "summary": result["summary"]}, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
