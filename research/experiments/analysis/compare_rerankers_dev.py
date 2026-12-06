"""Rerank one immutable Hybrid top20 pool on frozen dev; no retrieval or generation."""

import argparse
import hashlib
import inspect
import json
import math
import os
from collections import Counter
from collections.abc import Mapping
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

from news_rag import rag, retrieval

try:
    from . import compare_retrieval_dev as base
except ImportError:
    import compare_retrieval_dev as base

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "experiments/rerankers_dev_protocol.json"
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"


def score_candidates(question, hits, model):
    if not hits:
        return []
    scores = list(
        model.predict(
            [(question, hit["text"]) for hit in hits], batch_size=32, show_progress_bar=False
        )
    )
    if len(scores) != len(hits):
        raise ValueError("Reranker returned the wrong number of scores")
    values = [float(score) for score in scores]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Reranker returned a nonfinite score")
    ranked = sorted(zip(values, hits, strict=True), key=lambda pair: -pair[0])
    return [{**hit, "score": score, "reranker_score": score} for score, hit in ranked]


def model_details(model, name):
    modules = list(model.children())
    first = next(module for module in modules if hasattr(module, "auto_model"))
    tokenizer = first.tokenizer
    details = {
        "model": rag.RERANKERS[name][0],
        "revision": rag.RERANKERS[name][1],
        "device": str(model.device),
        "parameter_dtype": str(next(model.parameters()).dtype),
        "modules": [type(module).__name__ for module in modules],
        "architecture": type(first.auto_model).__name__,
        "transformer_task": first.transformer_task,
        "attention_implementation": getattr(
            getattr(first.auto_model, "config", None), "_attn_implementation", None
        ),
        "default_prompt_name": getattr(model, "default_prompt_name", None),
        "prompts": getattr(model, "prompts", {}),
        "max_length": getattr(model, "max_length", None),
        "chat_template_sha256": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest()
        if tokenizer.chat_template
        else None,
    }
    if name == "qwen3-0.6b":
        logit = next((module for module in modules if type(module).__name__ == "LogitScore"), None)
        if (
            logit is None
            or details["architecture"] != "Qwen3ForCausalLM"
            or first.transformer_task != "text-generation"
            or details["default_prompt_name"] != "query"
            or details["prompts"].get("query") != INSTRUCTION
            or not tokenizer.chat_template
            or logit.true_token_id != tokenizer.convert_tokens_to_ids("yes")
            or logit.false_token_id != tokenizer.convert_tokens_to_ids("no")
            or details["parameter_dtype"] != "torch.float32"
            or details["attention_implementation"] != "eager"
        ):
            raise ValueError(
                "Qwen3 requires the pinned yes/no query adapter and stable FP32/eager backend"
            )
        details["score_adapter"] = {
            "type": "yes-minus-no logits",
            "yes_id": logit.true_token_id,
            "no_id": logit.false_token_id,
        }
    return details


def token_ids(value):
    if isinstance(value, Mapping):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise ValueError("Expected one rendered conversation")
        value = value[0]
    if not value or any(type(token) is not int for token in value):
        raise ValueError("Expected nonempty token IDs")
    return list(value)


def token_preflight(prepared, model, name):
    first = next(module for module in model.children() if hasattr(module, "auto_model"))
    tokenizer = first.tokenizer
    prompt = getattr(model, "prompts", {}).get(getattr(model, "default_prompt_name", None))
    limit = int(model.max_length)
    checked, truncated, mismatches = [], [], []
    for row, _prior, hits in prepared:
        if not hits:
            continue
        pairs = [(row["question"], hit["text"]) for hit in hits]
        native = model.preprocess(pairs, prompt=prompt)
        native_ids = native["input_ids"].tolist()
        masks = native["attention_mask"].tolist()
        for i, (query, document) in enumerate(pairs):
            if name == "qwen3-0.6b":
                messages = [
                    {"role": "system", "content": prompt},
                    {"role": "query", "content": query},
                    {"role": "document", "content": document},
                ]
                ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, truncation=False
                )
            else:
                ids = tokenizer(query, document, add_special_tokens=True, truncation=False)[
                    "input_ids"
                ]
            ids = token_ids(ids)
            visible = [token for token, mask in zip(native_ids[i], masks[i], strict=True) if mask]
            item = {
                "qid": row["qid"],
                "chunk_id": hits[i]["chunk_id"],
                "untruncated_tokens": len(ids),
                "native_tokens": len(visible),
            }
            checked.append(item)
            if len(ids) > limit:
                truncated.append(item)
            elif visible != list(ids):
                mismatches.append(item)
    return {
        "pairs": len(checked),
        "token_limit": limit,
        "maximum_untruncated_tokens": max(item["untruncated_tokens"] for item in checked),
        "truncated_pairs": truncated,
        "native_template_mismatches": mismatches,
        "method": "Qwen native template / BGE pair tokenizer; compare native IDs without padding",
        "checks": checked,
    }


def prepare_pool(args):
    rows, manifest = base.read_dev(args.data)
    protocol = json.loads(args.protocol.read_text())
    pool = json.loads(args.pool.read_text())
    inputs = {
        "bank_manifest_sha256": base.file_hash(args.data / "manifest.json"),
        "index_sha256": base.file_hash(args.index),
        "candidate_pool_sha256": base.file_hash(args.pool),
        "registered_protocol_sha256": base.file_hash(args.protocol),
    }
    expected = {
        key: inputs[key]
        for key in ["bank_manifest_sha256", "index_sha256", "candidate_pool_sha256"]
    }
    if (
        protocol.get("schema_version") != "hw3-rerankers-dev-v1"
        or protocol.get("registered_before_model_runs") is not True
        or any(protocol.get(key) != value for key, value in expected.items())
        or protocol.get("candidate_depth") != 20
        or protocol.get("context") != {"fragments": 8, "characters": 17000}
        or protocol.get("prediction_batch_size") != 32
        or protocol.get("time_decay") is not False
        or set(protocol.get("dev_ids", [])) != {row["qid"] for row in rows}
    ):
        raise ValueError("Registered reranker protocol differs from the fixed inputs/budgets")
    if (
        pool["mode"] != "hybrid"
        or inputs["index_sha256"] != manifest["index"]["sha256"]
        or pool["inputs"]["bank_manifest_sha256"] != inputs["bank_manifest_sha256"]
        or pool["inputs"]["index_sha256"] != inputs["index_sha256"]
    ):
        raise ValueError("Candidate pool must use the same frozen Hybrid index/bank")
    by_id = {q["qid"]: q for q in pool["queries"]}
    if len(pool["queries"]) != 50 or by_id.keys() != {r["qid"] for r in rows}:
        raise ValueError("Pool must contain exactly the same 50 development IDs")
    prepared = []
    with closing(retrieval.open_index(args.index)) as db:
        info = retrieval.snapshot(db)
        if info["id"] != manifest["index"]["snapshot_id"]:
            raise ValueError("Wrong index snapshot")
        base.check_policy(info, manifest["index"]["availability_policy"])
        for row in rows:
            old = by_id[row["qid"]]
            if (
                old["split"] != "dev"
                or old["as_of"] != row["as_of"]
                or old["question_sha256"] != hashlib.sha256(row["question"].encode()).hexdigest()
            ):
                raise ValueError("Pool question identity differs")
            ids = [hit["chunk_id"] for hit in old["top"]]
            if len(set(ids)) != len(ids) or len(ids) not in {0, 20}:
                raise ValueError("Invalid fixed candidate pool")
            hits = retrieval.eligible_hits(db, ids, as_of=row["as_of"])
            if [hit["chunk_id"] for hit in hits] != ids:
                raise ValueError("Pool contains evidence unavailable at the question cutoff")
            for hit, prior in zip(hits, old["top"], strict=True):
                if (
                    any(hit[key] != prior[key] for key in ["version_id", "start", "end"])
                    or hashlib.sha256(hit["text"].encode()).hexdigest() != prior["text_sha256"]
                ):
                    raise ValueError("Pool source coordinates/text changed")
                hit.update(
                    score=prior["score"], hybrid_score=prior["score"], hybrid_rank=prior["rank"]
                )
            prepared.append((row, old, hits))
    return prepared, pool, protocol, inputs


def quality_summary(queries):
    positives = [q for q in queries if q["expected_action"] == "answer"]
    base.require_dev(queries, dict(Counter(q["expected_action"] for q in queries)))
    if not positives:
        raise ValueError("No answerable questions")
    facts = sum(q["coverage"]["20"]["required_facts"] for q in positives)
    if facts < len(positives):
        raise ValueError("Missing positive fact denominators")
    return {
        "queries": 50,
        "answerable_questions": len(positives),
        "positive_groups": len({q["split_group"] for q in positives}),
        "required_positive_facts": sum(q["coverage"]["20"]["required_facts"] for q in positives),
        "label_counts": dict(Counter(q["expected_action"] for q in queries)),
        "empty_candidate_controls": sum(not q["top"] for q in queries),
        "question_macro": {key: mean(q["metrics"][key] for q in positives) for key in base.METRICS},
        "fact_micro": {
            f"seed_fact_recall@{key}": sum(len(q["coverage"][key]["fact_ids"]) for q in positives)
            / facts
            for key in ["5", "10", "20", "context"]
        },
        "reranker_latency_current": base.latency_summary(
            [q["reranker_ms"] for q in queries if q["rerank_executed"]]
        ),
        "full_seed_context_questions": sum(
            q["coverage"]["context"]["all_facts"] for q in positives
        ),
    }


def run(args):
    started = perf_counter()
    if args.out.exists():
        raise FileExistsError("Choose a new --out; previous artifacts remain immutable")
    prepared, pool, protocol, inputs = prepare_pool(args)
    setup_ms = (perf_counter() - started) * 1000
    model, details, smoke = None, None, None
    model_load_ms = 0
    token_preflight_ms, smoke_ms, lengths = 0, 0, None
    if args.reranker != "none":
        if list(rag.RERANKERS[args.reranker]) != protocol["models"][args.reranker]:
            raise ValueError("Reranker model/revision differs from the registered protocol")
        cold = perf_counter()
        model = rag.cross_encoder(args.reranker)
        model.to(args.device)
        details = model_details(model, args.reranker)
        if args.device not in details["device"]:
            raise ValueError("Unexpected scoring device; automatic fallback is forbidden")
        model_load_ms = (perf_counter() - cold) * 1000
        before_lengths = perf_counter()
        lengths = token_preflight(prepared, model, args.reranker)
        token_preflight_ms = (perf_counter() - before_lengths) * 1000
        length_path = args.out.with_name(args.out.stem + "-token-preflight.json")
        length_path.parent.mkdir(parents=True, exist_ok=True)
        with length_path.open("x") as stream:
            json.dump(
                {
                    "inputs": inputs,
                    "model": details,
                    "preflight_ms": token_preflight_ms,
                    "token_lengths": lengths,
                },
                stream,
                ensure_ascii=False,
                indent=2,
            )
            stream.write("\n")
        length_path.chmod(0o600)
        if lengths["truncated_pairs"] or lengths["native_template_mismatches"]:
            raise ValueError(f"Native token/template preflight failed; see {length_path}")
        before_smoke = perf_counter()
        artificial = [
            {"chunk_id": 1, "text": "Учебный порт Альфа экспортировал 42 тонны товара."},
            {"chunk_id": 2, "text": "В океане живут дельфины."},
        ]
        check = score_candidates(
            "Сколько тонн товара экспортировал учебный порт Альфа?", artificial, model
        )
        if check[0]["chunk_id"] != 1:
            raise ValueError(
                "Synthetic relevant passage must outrank the unrelated passage before dev scoring"
            )
        smoke = {
            "synthetic_only": True,
            "scores": {str(h["chunk_id"]): h["score"] for h in check},
            "passed": True,
        }
        smoke_ms = (perf_counter() - before_smoke) * 1000
    queries = []
    for row, prior, hits in prepared:
        before = perf_counter()
        ordered = score_candidates(row["question"], hits, model) if model is not None else hits
        elapsed = (perf_counter() - before) * 1000 if model is not None and hits else None
        if [h["chunk_id"] for h in ordered] and sorted(h["chunk_id"] for h in ordered) != sorted(
            h["chunk_id"] for h in hits
        ):
            raise ValueError("Reranker must only permute the original candidate pool")
        context = list(rag.select_context(ordered, 8, 17000).values())
        diagnostic = base.diagnostic(row, ordered, context)
        if diagnostic["coverage"]["20"] != prior["coverage"]["20"]:
            raise ValueError("Reordering must preserve complete candidate-pool evidence coverage")
        if args.reranker == "none" and (
            diagnostic["coverage"] != prior["coverage"]
            or [h["chunk_id"] for h in context] != prior["context"]["chunk_ids"]
        ):
            raise ValueError("No-reranker control differs from the registered Hybrid baseline")
        available = {h["version_id"]: h["available_at"] for h in prior["top"]}
        queries.append(
            {
                "qid": row["qid"],
                "split": "dev",
                "expected_action": row["expected_action"],
                "topic": row["topic"],
                "split_group": row["split_group"],
                "as_of": row["as_of"],
                "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest(),
                "pool_nonempty": bool(hits),
                "rerank_executed": model is not None and bool(hits),
                "reranker_ms": elapsed,
                "top": [
                    {
                        **base.hit_metadata(hit, rank, available),
                        "hybrid_rank": hit["hybrid_rank"],
                        "hybrid_score": hit["hybrid_score"],
                        "reranker_score": hit.get("reranker_score"),
                    }
                    for rank, hit in enumerate(ordered, 1)
                ],
                "context": {
                    "chunk_ids": [h["chunk_id"] for h in context],
                    "fragments": len(context),
                    "characters": sum(len(h["text"]) for h in context),
                },
                **diagnostic,
            }
        )
        print(args.reranker, len(queries), "/50", row["qid"], flush=True)
    result = {
        "schema_version": "hw3-rerankers-dev-v1",
        "mode": "hybrid",
        "reranker": args.reranker,
        "inputs": inputs,
        "protocol": protocol,
        "index": pool["index"],
        "model": details,
        "queries": queries,
        "summary": quality_summary(queries),
        "synthetic_smoke": smoke,
        "token_preflight": (
            {key: value for key, value in lengths.items() if key != "checks"} if lengths else None
        ),
        "runtime": {
            "wall_ms": (perf_counter() - started) * 1000,
            "validation_ms": setup_ms,
            "model_load_ms": model_load_ms,
            "token_preflight_ms": token_preflight_ms,
            "synthetic_smoke_ms": smoke_ms,
            "requested_device": args.device,
        },
        "code_sha256": {
            "runner": base.file_hash(Path(__file__)),
            "metric_helpers": base.file_hash(Path(base.__file__)),
            "app_rag": base.file_hash(Path(rag.__file__)),
            "retrieval": base.file_hash(Path(retrieval.__file__)),
            "coverage_helper": base.file_hash(Path(inspect.getfile(base.cover_quote))),
        },
        "packages": {
            name: version(name) for name in ["sentence-transformers", "transformers", "torch"]
        },
        "retrieval_calls": 0,
        "generator_calls": 0,
        "judge_calls": 0,
        "api_calls": 0,
        "test_inference_runs": 0,
        "limitations": [
            "Registered seed evidence is incomplete; no answer-quality or precision claim.",
            "Only candidate order changes; top20 recall is invariant by construction.",
            "Reranker latency is an isolated stage and is not end-to-end RAG latency.",
            "Native scores are used only within each model; their scales are not compared.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(args.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reranker", required=True, choices=["none", "qwen3-0.6b", "bge-m3"])
    parser.add_argument("--pool", required=True, type=base.project_path)
    parser.add_argument("--data", required=True, type=base.project_path)
    parser.add_argument("--index", required=True, type=base.project_path)
    parser.add_argument("--protocol", type=base.project_path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--out", required=True, type=base.project_path)
    args = parser.parse_args()
    result = run(args)
    print(
        json.dumps(
            {"out": str(args.out), "summary": result["summary"]}, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
