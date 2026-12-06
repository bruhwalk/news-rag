"""Freeze the HW3 benchmark against an observed-version index, without inference."""

import argparse
import copy
import hashlib
import json
import re
import sqlite3
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urldefrag

RESEARCH_ROOT = Path(__file__).resolve().parents[2]
OLD_AS_OF = "2026-11-09T00:26:01+03:00"
NEW_AS_OF = "2026-11-09T01:00:00+03:00"
HISTORICAL_ANSWERS = {"nr-028", "nr-053", "nr-054", "nr-058", "nr-065", "nr-066"}
QUESTION_FIELDS = {"qid", "question", "as_of", "split", "request"}
GOLD_FIELDS = {
    "qid",
    "event",
    "kind",
    "expected_action",
    "facts",
    "evidence",
    "distractors",
    "topic",
    "split_group",
    "notes",
    "reference_urls",
}
ACTIONS = {"answer", "insufficient_evidence", "needs_clarification"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("A timestamp must be an ISO 8601 string")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("A timestamp must include its timezone")
    return parsed


def load_jsonl(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected JSON objects in {path}")
    ids = [row.get("qid") for row in rows]
    if any(not isinstance(qid, str) or not re.fullmatch(r"nr-\d{3}", qid) for qid in ids):
        raise ValueError(f"Invalid question ID in {path}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate question IDs in {path}")
    return {row["qid"]: row for row in rows}, {"sha256": sha256(raw), "bytes": len(raw)}


def apply_corrections(questions, gold, patch):
    if not isinstance(patch, dict) or set(patch) - {"questions", "gold", "additions"}:
        raise ValueError("Unknown correction section")
    audit = []
    for section, rows, allowed in [
        ("questions", questions, QUESTION_FIELDS),
        ("gold", gold, GOLD_FIELDS),
    ]:
        changes = patch.get(section, {})
        if not isinstance(changes, dict):
            raise ValueError(f"Invalid corrections for {section}")
        for qid, update in sorted(changes.items()):
            if qid not in rows:
                raise ValueError(f"Unknown correction ID: {section}/{qid}")
            if not isinstance(update, dict) or not update or set(update) - (allowed - {"qid"}):
                raise ValueError(f"Invalid correction fields: {section}/{qid}")
            for key, value in update.items():
                if rows[qid].get(key) != value:
                    audit.append(
                        {
                            "operation": "explicit_correction",
                            "section": section,
                            "qid": qid,
                            "field": key,
                            "before": rows[qid].get(key),
                            "after": value,
                        }
                    )
            rows[qid].update(copy.deepcopy(update))
    additions = patch.get("additions", [])
    if not isinstance(additions, list):
        raise ValueError("Additions must be an array")
    for addition in additions:
        if not isinstance(addition, dict) or set(addition) != {"question", "gold"}:
            raise ValueError("Each addition must contain question and gold")
        question, answer = addition["question"], addition["gold"]
        if not isinstance(question, dict) or not isinstance(answer, dict):
            raise ValueError("Addition records must be objects")
        qid = question.get("qid")
        if not isinstance(qid, str) or not re.fullmatch(r"nr-\d{3}", qid):
            raise ValueError("Invalid addition ID")
        if answer.get("qid") != qid or qid in questions or qid in gold:
            raise ValueError(f"Duplicate or unmatched addition ID: {qid}")
        if set(question) - QUESTION_FIELDS or set(answer) - GOLD_FIELDS:
            raise ValueError(f"Unknown addition fields: {qid}")
        questions[qid], gold[qid] = copy.deepcopy(question), copy.deepcopy(answer)
        audit.append({"operation": "addition", "qid": qid})
    return audit


def cover_quote(reference, chunks):
    """Minimal interval cover, allowing only whitespace gaps in the exact quote."""
    start, end, quote = (
        reference.get("start"),
        reference.get("end"),
        reference.get("quote"),
    )
    if (
        type(start) is not int
        or type(end) is not int
        or start < 0
        or end <= start
        or not isinstance(quote, str)
        or not quote.strip()
        or len(quote) != end - start
    ):
        raise ValueError("Invalid quote coordinates")
    relevant = [chunk for chunk in chunks if chunk["start"] < end and chunk["end"] > start]
    for chunk in relevant:
        if len(chunk["text"]) != chunk["end"] - chunk["start"]:
            raise ValueError("Index chunk has inconsistent coordinates")
        left, right = max(start, chunk["start"]), min(end, chunk["end"])
        if (
            chunk["text"][left - chunk["start"] : right - chunk["start"]]
            != quote[left - start : right - start]
        ):
            raise ValueError("Quote does not match the indexed version at its coordinates")
    cursor, selected = start, []
    while cursor < end:
        while cursor < end and quote[cursor - start].isspace():
            cursor += 1
        if cursor == end:
            break
        candidates = [chunk for chunk in relevant if chunk["start"] <= cursor < chunk["end"]]
        if not candidates:
            raise ValueError("The indexed chunks omit non-whitespace quote content")
        best = min(candidates, key=lambda chunk: (-chunk["end"], chunk["chunk_id"]))
        selected.append(best["chunk_id"])
        cursor = min(end, best["end"])
    if not selected:
        raise ValueError("Quote has no indexed evidence")
    return selected


def reference_versions(db, gold):
    versions = set()
    for answer in gold.values():
        for role in ["evidence", "distractors"]:
            refs = answer.get(role, [])
            if not isinstance(refs, list):
                raise ValueError(f"Invalid {role}: {answer['qid']}")
            for ref in refs:
                if not isinstance(ref, dict) or not isinstance(ref.get("version_id"), str):
                    raise ValueError(f"Invalid evidence version: {answer['qid']}")
                versions.add(ref["version_id"])
    placeholders = ",".join("?" for _ in versions)
    documents = {
        row["version_id"]: dict(row)
        for row in db.execute(
            f"SELECT * FROM documents WHERE version_id IN ({placeholders})",
            sorted(versions),
        )
    }
    chunks = defaultdict(list)
    for row in db.execute(
        "SELECT version_id,chunk_id,start,end,text FROM chunks "
        f"WHERE version_id IN ({placeholders}) "
        "ORDER BY version_id,start,chunk_id",
        sorted(versions),
    ):
        chunks[row["version_id"]].append(dict(row))
    return documents, chunks


def remap_reference(reference, documents, chunks):
    if not isinstance(reference, dict) or not reference.get("ref_id"):
        raise ValueError("Invalid evidence reference")
    version_id = reference.get("version_id")
    document = documents.get(version_id)
    if document is None or not document["searchable"] or document["deleted"]:
        raise ValueError(f"Evidence version is not searchable: {version_id}")
    if reference.get("id") != document["id"] or reference.get("url") != document["url"]:
        raise ValueError("Evidence document ID or URL differs from its version")
    if reference.get("corpus") != document["corpus"]:
        raise ValueError("Evidence corpus differs from its version")
    for key in ["available_at", "observed_at"]:
        timestamp(document[key])
    if document["published_at"] is not None:
        timestamp(document["published_at"])
    ids = cover_quote(reference, chunks[version_id])
    return {
        **reference,
        "chunk_ids": ids,
        "chunk_id": ids[0] if len(ids) == 1 else None,
        **{key: document[key] for key in ["published_at", "available_at", "observed_at"]},
    }


def validate_record(question, answer):
    qid = question["qid"]
    if set(question) - QUESTION_FIELDS or set(answer) - GOLD_FIELDS:
        raise ValueError(f"Unknown record fields: {qid}")
    if not isinstance(question.get("question"), str) or not question["question"].strip():
        raise ValueError(f"Empty question: {qid}")
    timestamp(question.get("as_of"))
    if question.get("split") not in {"dev", "test", "reserve"}:
        raise ValueError(f"Invalid split: {qid}")
    if answer.get("qid") != qid or answer.get("expected_action") not in ACTIONS:
        raise ValueError(f"Invalid label: {qid}")
    for field in ["event", "split_group", "kind", "topic"]:
        if not isinstance(answer.get(field), str) or not answer[field].strip():
            raise ValueError(f"Missing {field}: {qid}")
    if not isinstance(answer.get("reference_urls", []), list) or not all(
        isinstance(url, str) and url for url in answer.get("reference_urls", [])
    ):
        raise ValueError(f"Invalid reference URLs: {qid}")
    request = question.get("request", {})
    if not isinstance(request, dict) or set(request) - {"period", "freshness"}:
        raise ValueError(f"Invalid request overrides: {qid}")
    if "freshness" in request and not (
        type(request["freshness"]) is bool or request["freshness"] in {"auto", "latest", "off"}
    ):
        raise ValueError(f"Invalid freshness: {qid}")
    if "period" in request:
        period = request["period"]
        if (
            not isinstance(period, dict)
            or set(period) != {"from", "to", "kind"}
            or period["kind"] not in {"publication", "event"}
            or timestamp(period["from"]) >= timestamp(period["to"])
        ):
            raise ValueError(f"Invalid period: {qid}")
    facts, evidence = answer.get("facts"), answer.get("evidence")
    if not isinstance(facts, list) or not isinstance(evidence, list):
        raise ValueError(f"Facts and evidence must be arrays: {qid}")
    distractors = answer.get("distractors", [])
    if not isinstance(distractors, list):
        raise ValueError(f"Distractors must be an array: {qid}")
    refs = [item.get("ref_id") for item in evidence]
    all_refs = [*refs, *(item.get("ref_id") for item in distractors)]
    if any(not isinstance(ref, str) or not ref for ref in all_refs) or len(set(all_refs)) != len(
        all_refs
    ):
        raise ValueError(f"Duplicate or invalid evidence IDs: {qid}")
    if answer["expected_action"] == "answer":
        if not facts or not evidence:
            raise ValueError(f"Answerable question has no facts/evidence: {qid}")
    elif facts or evidence:
        raise ValueError(f"Non-answer must not assert reference facts: {qid}")
    fact_ids = []
    for fact in facts:
        if (
            not isinstance(fact, dict)
            or set(fact) != {"id", "text", "evidence_sets"}
            or not isinstance(fact["id"], str)
            or not fact["id"]
            or not isinstance(fact["text"], str)
            or not fact["text"].strip()
            or not isinstance(fact["evidence_sets"], list)
            or not fact["evidence_sets"]
        ):
            raise ValueError(f"Invalid fact: {qid}")
        fact_ids.append(fact["id"])
        for group in fact["evidence_sets"]:
            if (
                not isinstance(group, list)
                or not group
                or len(set(group)) != len(group)
                or not set(group) <= set(refs)
            ):
                raise ValueError(f"Invalid AND/OR evidence set: {qid}")
    if len(set(fact_ids)) != len(fact_ids):
        raise ValueError(f"Duplicate fact IDs: {qid}")
    for reference in [*evidence, *distractors]:
        if timestamp(reference["available_at"]) > timestamp(question["as_of"]):
            raise ValueError(f"Future evidence in scoring data: {qid}/{reference['ref_id']}")


def normalized_question(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def material_keys(question, answer):
    keys = [
        ("event", answer["event"]),
        ("split_group", answer.get("split_group")),
        ("normalized_question", normalized_question(question["question"])),
    ]
    for ref in [*answer.get("evidence", []), *answer.get("distractors", [])]:
        keys.extend([("document", ref["id"]), ("url", urldefrag(ref["url"])[0])])
    keys.extend(("url", urldefrag(url)[0]) for url in answer.get("reference_urls", []))
    return {(kind, key) for kind, key in keys if key}


def auxiliary_material(data):
    """Audit all prior development material; never add it to frozen scoring rows."""
    material, hashes = {}, {}
    for name in ["external-dev.jsonl", "shared-dev.jsonl"]:
        raw = (data / name).read_bytes()
        hashes[name] = {"sha256": sha256(raw), "bytes": len(raw)}
        for line in raw.decode("utf-8").splitlines():
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("qid"), str)
                or not isinstance(row.get("event"), str)
                or not row["event"]
                or not isinstance(row.get("question"), str)
                or not row["question"].strip()
            ):
                raise ValueError(f"Invalid auxiliary development row: {name}")
            owner = name + ":" + row["qid"]
            if owner in material:
                raise ValueError(f"Duplicate auxiliary ID: {owner}")
            timestamp(row.get("as_of"))
            refs = []
            if name == "shared-dev.jsonl":
                refs = [
                    ref for fact in row["facts"] for group in fact["evidence_sets"] for ref in group
                ]
            urls = [row["reference_url"]] if name == "external-dev.jsonl" else []
            material[owner] = material_keys(row, {**row, "evidence": refs, "reference_urls": urls})
    return material, hashes


def leakage_report(questions, gold, auxiliary, patch, source_questions=None, source_gold=None):
    owners = defaultdict(set)
    for qid, question in questions.items():
        for key in material_keys(question, gold[qid]):
            owners[key].add(qid)
        if source_questions is not None and qid in source_questions:
            for key in material_keys(source_questions[qid], source_gold[qid]):
                owners[key].add(qid)
    for owner, keys in auxiliary.items():
        for key in keys:
            owners[key].add(owner)
    quarantine = []
    for (kind, key), qids in sorted(owners.items()):
        splits = {questions[qid]["split"] if qid in questions else "auxiliary_dev" for qid in qids}
        if "test" in splits and len(splits) > 1:
            raise ValueError(f"Test/development leakage ({kind}): {key}, IDs={sorted(qids)}")
        if {"dev", "reserve"} <= splits:
            reserved = {
                qid for qid in qids if qid in questions and questions[qid]["split"] == "reserve"
            }
            if not (
                kind == "split_group"
                and key == "china-us-trade-2026-jan-may-updates"
                and reserved == {"nr-068"}
                and patch.get("questions", {}).get("nr-068", {}).get("split") == "reserve"
                and patch.get("gold", {}).get("nr-068", {}).get("split_group") == key
                and gold["nr-068"].get("notes")
            ):
                raise ValueError(
                    f"Unapproved dev/reserve overlap ({kind}): {key}, IDs={sorted(qids)}"
                )
            quarantine.append(
                {
                    "kind": kind,
                    "value": key,
                    "qids": sorted(qids),
                    "splits": sorted(splits),
                    "correction": "known_conservative_leakage_correction",
                    "reason": gold["nr-068"]["notes"],
                    "scoring": False,
                }
            )
    return quarantine


def select_smoke(questions, gold, size=20):
    remaining = [qid for qid in sorted(questions) if questions[qid]["split"] == "dev"]
    selected, used_groups = [], set()
    counts = {key: Counter() for key in ["expected_action", "topic", "kind"]}
    while len(selected) < size:
        eligible = [qid for qid in remaining if gold[qid]["split_group"] not in used_groups]
        if not eligible:
            raise ValueError("Not enough independent dev groups for the smoke subset")
        qid = min(
            eligible,
            key=lambda candidate: (
                *(counts[key][gold[candidate][key]] for key in counts),
                candidate,
            ),
        )
        selected.append(qid)
        used_groups.add(gold[qid]["split_group"])
        remaining.remove(qid)
        for key in counts:
            counts[key][gold[qid][key]] += 1
    return {
        "qids": selected,
        "n": size,
        "distinct_groups": len(used_groups),
        "counts": {key: dict(value) for key, value in counts.items()},
        "inference_run": False,
    }


def serialized_json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def serialized_jsonl(rows):
    return (
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    ).encode()


def prepare(data, index, out, corrections, review_audit=None):
    if out.exists():
        raise FileExistsError(f"Output already exists; choose a new version: {out}")
    source_q, q_hash = load_jsonl(data / "questions.jsonl")
    source_g, g_hash = load_jsonl(data / "gold.jsonl")
    if source_q.keys() != source_g.keys() or len(source_q) != 122:
        raise ValueError("Expected the original 122 question/gold pairs")
    if sum(question.get("as_of") == OLD_AS_OF for question in source_q.values()) != 106:
        raise ValueError("Expected 106 original questions with the common cutoff")
    auxiliary, auxiliary_hashes = auxiliary_material(data)
    patch_bytes = corrections.read_bytes()
    patch = json.loads(patch_bytes)
    review_bytes = review_audit.read_bytes() if review_audit is not None else None
    if review_bytes is not None and not isinstance(json.loads(review_bytes), dict):
        raise ValueError("Review audit must be a JSON object")
    questions, gold = copy.deepcopy(source_q), copy.deepcopy(source_g)
    audit = apply_corrections(questions, gold, patch)
    future = []
    for qid, question in questions.items():
        if question.get("as_of") == OLD_AS_OF:
            question["as_of"] = NEW_AS_OF
            audit.append(
                {
                    "operation": "common_as_of",
                    "qid": qid,
                    "before": OLD_AS_OF,
                    "after": NEW_AS_OF,
                    "reason": "after the snapshot observations",
                }
            )
        if question.get("split") == "test_candidate":
            question["split"] = "test"
            audit.append({"operation": "freeze_test_candidate", "qid": qid})
    index_stat = index.stat()
    with sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        snapshot = json.loads(db.execute("SELECT metadata FROM snapshot").fetchone()[0])
        if (
            snapshot.get("format") != 2
            or snapshot.get("availability_policy") != "observed-version-v1"
            or snapshot.get("source_freshness") != 1
            or snapshot.get("build_as_of") is not None
        ):
            raise ValueError("A whole-corpus observed-version-v1 index is required")
        bounds = db.execute("""SELECT MIN(available_at),MAX(available_at),MAX(observed_at),
            SUM(available_at IS NULL OR observed_at IS NULL) FROM documents
            WHERE searchable = 1 AND deleted = 0""").fetchone()
        if (
            bounds[3]
            or bounds[0] is None
            or timestamp(bounds[1]) > timestamp(NEW_AS_OF)
            or timestamp(bounds[2]) > timestamp(NEW_AS_OF)
        ):
            raise ValueError("Index observations do not fit the common benchmark cutoff")
        documents, chunks = reference_versions(db, gold)
        for qid in sorted(questions):
            question, answer = questions[qid], gold[qid]
            old_answer = copy.deepcopy(answer)
            for role in ["evidence", "distractors"]:
                refs = answer.get(role, [])
                if not isinstance(refs, list):
                    raise ValueError(f"Invalid {role}: {qid}")
                mapped = []
                for reference in refs:
                    updated = remap_reference(reference, documents, chunks)
                    audit.append(
                        {
                            "operation": "remap_reference",
                            "qid": qid,
                            "role": role,
                            "ref_id": updated["ref_id"],
                            "old_chunk_id": reference.get("chunk_id"),
                            "chunk_ids": updated["chunk_ids"],
                            "quote_checked": True,
                            "published_at": updated["published_at"],
                            "available_at": updated["available_at"],
                            "observed_at": updated["observed_at"],
                        }
                    )
                    if role == "distractors" and timestamp(updated["available_at"]) > timestamp(
                        question["as_of"]
                    ):
                        future.append(
                            {
                                "qid": qid,
                                "role": "distractor",
                                "question": question,
                                "original_reference": reference,
                                "remapped_reference": updated,
                                "reason": "not observed by the cutoff; excluded from scoring",
                            }
                        )
                    else:
                        mapped.append(updated)
                if refs or role in answer:
                    answer[role] = mapped
            if qid in HISTORICAL_ANSWERS:
                if old_answer.get("expected_action") != "answer":
                    raise ValueError(f"Unexpected original historical label: {qid}")
                if timestamp(bounds[0]) <= timestamp(question["as_of"]):
                    raise ValueError(f"Historical refusal is not proven on the whole corpus: {qid}")
                future.append(
                    {
                        "qid": qid,
                        "role": "historical_answer",
                        "question": question,
                        "original_question": source_q[qid],
                        "original_gold": source_g[qid],
                        "corrected_gold": old_answer,
                        "remapped_gold": copy.deepcopy(answer),
                        "minimum_corpus_available_at": bounds[0],
                        "reason": "no searchable corpus document was observed by this cutoff",
                    }
                )
                answer.update(
                    {
                        "expected_action": "insufficient_evidence",
                        "facts": [],
                        "evidence": [],
                    }
                )
                audit.append(
                    {
                        "operation": "historical_refusal",
                        "qid": qid,
                        "before": "answer",
                        "after": "insufficient_evidence",
                        "minimum_corpus_available_at": bounds[0],
                    }
                )
            validate_record(question, answer)
    if questions.keys() != gold.keys():
        raise ValueError("Questions and gold do not match one-to-one")
    counts = Counter(question["split"] for question in questions.values())
    if dict(counts) != {"dev": 50, "test": 50, "reserve": 23}:
        raise ValueError(f"Expected exactly dev=50/test=50/reserve=23, got {dict(counts)}")
    quarantine = leakage_report(questions, gold, auxiliary, patch, source_q, source_g)
    smoke = select_smoke(questions, gold)
    source_hashes = {
        "questions.jsonl": q_hash,
        "gold.jsonl": g_hash,
        **auxiliary_hashes,
    }
    blobs = {
        "questions.jsonl": serialized_jsonl(questions[qid] for qid in sorted(questions)),
        "gold.jsonl": serialized_jsonl(gold[qid] for qid in sorted(gold)),
        "dev_smoke.json": serialized_json(smoke),
        "audit/corrections.jsonl": serialized_jsonl(audit),
        "audit/future_evidence.jsonl": serialized_jsonl(future),
        "audit/quarantine.json": serialized_json(quarantine),
        "audit/input_corrections.json": patch_bytes,
        "audit/source_hashes.json": serialized_json(source_hashes),
    }
    if review_bytes is not None:
        blobs["audit/review.json"] = review_bytes
    manifest = {
        "schema_version": "hw3-benchmark-v1",
        "frozen": True,
        "common_as_of": NEW_AS_OF,
        "source_common_as_of": OLD_AS_OF,
        "inputs": {
            **source_hashes,
            "corrections": {"sha256": sha256(patch_bytes), "bytes": len(patch_bytes)},
        },
        "index": {
            "filename": index.name,
            "sha256": file_hash(index),
            "snapshot_id": snapshot["id"],
            "availability_policy": snapshot["availability_policy"],
            "minimum_available_at": bounds[0],
            "maximum_available_at": bounds[1],
            "maximum_observed_at": bounds[2],
        },
        "counts": dict(counts),
        "total": len(questions),
        "files": {
            name: {"sha256": sha256(blob), "bytes": len(blob)} for name, blob in blobs.items()
        },
        "annotations": {
            "origin": "LLM-assisted labels with explicit source-grounded corrections",
            "independent_expert_annotation": False,
            "source_grounded_review_audit": "audit/review.json"
            if review_bytes is not None
            else None,
            "closed_test_inference_run": False,
        },
        "test_inference_runs": 0,
        "limits": [
            "Source-grounded LLM review does not constitute independent expert annotation.",
            "Reserve is quarantined and excluded from frozen dev/test runners.",
            "No auxiliary external/shared questions are included.",
            "Controlled temporal scenarios must be reported separately from this real corpus.",
        ],
        "leakage_scope": (
            "test versus dev, reserve, external-dev and shared-dev, including original references"
        ),
        "closed_test_protocol": (
            "Runner exposes dev only; reserve is development-only; test inference is forbidden."
        ),
        "dev_smoke": {"file": "dev_smoke.json", "n": smoke["n"]},
    }
    after = index.stat()
    if (index_stat.st_ino, index_stat.st_size, index_stat.st_mtime_ns) != (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("The index changed while preparing the benchmark")
    for name, metadata in source_hashes.items():
        if file_hash(data / name) != metadata["sha256"]:
            raise ValueError(f"An original input changed during preparation: {name}")
    blobs["manifest.json"] = serialized_json(manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=out.name + ".partial-", dir=out.parent) as tmp:
        staged = Path(tmp) / "benchmark"
        for name, blob in blobs.items():
            dest = staged / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.parent.chmod(0o700)
            dest.write_bytes(blob)
            dest.chmod(0o600)
        if out.exists():
            raise FileExistsError(out)
        staged.rename(out)
    return manifest


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else RESEARCH_ROOT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=project_path, default=RESEARCH_ROOT / "data/benchmark")
    parser.add_argument("--index", type=project_path, required=True)
    parser.add_argument("--corrections", type=project_path, required=True)
    parser.add_argument("--review-audit", type=project_path)
    parser.add_argument("--out", type=project_path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.data, args.index, args.out, args.corrections, args.review_audit)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "counts": manifest["counts"],
                "frozen": manifest["frozen"],
                "inference_run": False,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
