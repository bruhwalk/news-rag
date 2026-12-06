"""Revalidate dev after restoring publication-date availability; no inference."""

import argparse
import copy
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

import prepare_benchmark as prep

from news_rag.retrieval import time_filter

POLICY = "first-version-by-publication-v2"
HISTORICAL_POSITIVE = {"nr-054", "nr-065", "nr-066"}
FUTURE_RELEASES = {"nr-100": "nr-065", "nr-102": "nr-092", "nr-112": "nr-111"}
SEMANTIC_CORRECTIONS = {"nr-020", "nr-070", "nr-092", "nr-097"}
ROUNDED_FX = {
    "ref_id": "e3",
    "id": "tg:1498653424:25721",
    "url": "https://t.me/selfinvestor/25721",
    "version_id": "016aa2c724b18e7833ed2bf89774c891fd648b6f19706879baf03fded77e749a",
    "corpus": "telegram",
}


def raw_rows(path):
    """Keep every original line, including its line ending, for protected splits."""
    rows, _ = prep.load_jsonl(path)
    lines = path.read_bytes().splitlines(keepends=True)
    parsed = [json.loads(line) for line in lines if line.strip()]
    return (
        rows,
        lines,
        {
            row["qid"]: line
            for row, line in zip(parsed, (x for x in lines if x.strip()), strict=True)
        },
    )


def verify_files(directory, manifest):
    for name, metadata in manifest["files"].items():
        path = directory / name
        if path.stat().st_size != metadata["bytes"] or prep.file_hash(path) != metadata["sha256"]:
            raise ValueError(f"Frozen source file changed: {name}")


def replace_dev_lines(lines, replacements):
    result = []
    for line in lines:
        if not line.strip():
            result.append(line)
            continue
        row = json.loads(line)
        qid = row["qid"]
        result.append(prep.serialized_jsonl([replacements[qid]]) if qid in replacements else line)
    return b"".join(result)


def protected_hashes(questions, question_lines, gold_lines):
    return {
        split: {
            name: prep.sha256(
                b"".join(lines[qid] for qid, q in questions.items() if q["split"] == split)
            )
            for name, lines in [("questions.jsonl", question_lines), ("gold.jsonl", gold_lines)]
        }
        for split in ["test", "reserve"]
    }


def allowed(db, info, question, *, version_id=None, document_id=None):
    period = question.get("request", {}).get("period", {})
    lower, upper = (
        (period.get("from"), period.get("to"))
        if period.get("kind") == "publication"
        else (None, None)
    )
    predicate, params = time_filter(info, question["as_of"], lower, upper, None)
    if version_id is not None:
        predicate += " AND d.version_id = ?"
        params.append(version_id)
    if document_id is not None:
        predicate += " AND d.id = ?"
        params.append(document_id)
    return db.execute(
        f"SELECT COUNT(*) FROM documents d WHERE d.deleted = 0 AND {predicate}", params
    ).fetchone()[0]


def source_span(reference, quote, chunks):
    """Resolve an explicitly reviewed source quote; never search generated answers."""
    candidates = []
    for chunk in chunks[reference["version_id"]]:
        local = chunk["text"].find(quote)
        if local >= 0:
            candidates.append(chunk["start"] + local)
    if len(set(candidates)) != 1:
        raise ValueError(f"Reviewed quote absent or ambiguous: {reference['id']}")
    start = candidates[0]
    return {**reference, "start": start, "end": start + len(quote), "quote": quote}


def semantic_corrections(questions, gold, documents, chunks):
    """Four source-grounded corrections reviewed before the new model run."""
    audit = []
    for qid in sorted(SEMANTIC_CORRECTIONS):
        before_q, before_g = copy.deepcopy(questions[qid]), copy.deepcopy(gold[qid])
        answer = gold[qid]
        if qid == "nr-020":
            questions[qid]["question"] = (
                "Какую чистую прибыль «Диасофта» за I квартал 2026 года по МСФО приводит "
                "публикация «Сам ты инвестор!» от 13 августа 2026 года? Ответь в миллионах рублей."
            )
            quote = (
                "Ранее компания объявила финансовые результаты по МСФО за первый квартал "
                "2026 года. Согласно ним:\n💱Чистая прибыль\u00a0составила ₽0,46\u00a0млрд"
            )
            answer["evidence"][0] = source_span(answer["evidence"][0], quote, chunks)
            published = documents[answer["evidence"][0]["version_id"]]["published_at"]
            if prep.timestamp(published).date().isoformat() != "2026-08-13":
                raise ValueError("nr-020 source post date is not 13 August 2026")
            reason = (
                "Дата относится к публикации поста; слова «ранее компания объявила»"
                " не устанавливают дату отчёта."
            )
        elif qid == "nr-070":
            if [fact["id"] for fact in answer["facts"]] != ["f1", "f2"]:
                raise ValueError("Unexpected nr-070 source facts")
            answer["facts"] = answer["facts"][:1]
            quote = answer["evidence"][0]["quote"]
            if "130 миллиардов" not in quote or "к 2040 году" not in quote:
                raise ValueError("nr-070 volume/horizon is not supported by the source")
            reason = (
                "Вопрос требует объём газа и горизонт поставки; стоимость сделки не"
                " является обязательным фактом."
            )
        elif qid == "nr-092":
            quote = "Официальный курс валют на среду, 15 апреля:\n🔻 доллар — ₽75,85 (-₽0,40);"
            answer["evidence"].append(source_span(ROUNDED_FX, quote, chunks))
            answer["facts"][0].update(
                {
                    "text": (
                        "75,8532 рубля за 1 доллар США; допустимо 75,85 рубля при "
                        "цитировании округлённого представления источника."
                    ),
                    "evidence_sets": [["e1"], ["e2"], ["e3"]],
                }
            )
            if (
                prep.timestamp(documents[ROUNDED_FX["version_id"]]["published_at"])
                .date()
                .isoformat()
                != "2026-04-14"
            ):
                raise ValueError("Rounded FX source publication date is not 14 April 2026")
            reason = (
                "Официальное точное значение и опубликованное округление до копеек "
                "относятся к одной дате и единице; допускаются оба при "
                "подтверждающей цитате."
            )
        else:
            questions[qid]["question"] = (
                "Как правительство изменило базовые экспортные цены на подсолнечное масло "
                "и шрот по сообщению Milknews о подписанном постановлении?"
            )
            quote = answer["evidence"][0]["quote"]
            if "82 500 до 90 750" not in quote or "15 875 до 17 463" not in quote:
                raise ValueError("nr-097 source does not support the benchmark prices")
            reason = (
                "Убрана недоказанная привязка изменения к апрелю; текст источника "
                "подтверждает пары базовых цен, но не дату решения."
            )
        answer["notes"] = (answer.get("notes", "") + " " + reason).strip()
        audit.append(
            {
                "qid": qid,
                "operation": "source_grounded_semantic_correction",
                "before": {"question": before_q, "gold": before_g},
                "after": {"question": copy.deepcopy(questions[qid]), "gold": copy.deepcopy(answer)},
                "reason": reason,
                "source_quote": quote,
                "review": (
                    "LLM-assistant source reading before the new model run; no "
                    "generated answers used"
                ),
            }
        )
    return audit


def remap_and_check(db, info, question, answer, documents, chunks, *, protected=False):
    """Validate exact references and SQL visibility, retaining protected metadata."""
    refs, excluded = [], []
    for role in ["evidence", "distractors"]:
        kept = []
        for reference in answer.get(role, []):
            mapped = prep.remap_reference(reference, documents, chunks)
            visible = bool(allowed(db, info, question, version_id=mapped["version_id"]))
            if protected:
                old_ids = reference.get("chunk_ids", [reference.get("chunk_id")])
                if old_ids != mapped["chunk_ids"]:
                    raise ValueError(
                        f"Protected source chunk coordinates changed: {question['qid']}"
                    )
                if prep.timestamp(mapped["available_at"]) > prep.timestamp(
                    reference["available_at"]
                ):
                    raise ValueError(
                        f"Protected evidence became available later: {question['qid']}"
                    )
                if not visible:
                    raise ValueError(f"Protected reference is not SQL-visible: {question['qid']}")
            elif not visible:
                if role == "evidence":
                    raise ValueError(f"Required dev evidence is not SQL-visible: {question['qid']}")
                excluded.append(
                    {"role": role, "reference": mapped, "reason": "not SQL-visible at as_of"}
                )
                continue
            kept.append(mapped)
            refs.append(
                {
                    "role": role,
                    "ref_id": mapped["ref_id"],
                    "version_id": mapped["version_id"],
                    "id": mapped["id"],
                    "url": mapped["url"],
                    "corpus": mapped["corpus"],
                    "start": mapped["start"],
                    "end": mapped["end"],
                    "quote": mapped["quote"],
                    "chunk_ids": mapped["chunk_ids"],
                    **{key: mapped[key] for key in ["published_at", "available_at", "observed_at"]},
                    "exact_quote_checked": True,
                    "sql_visible": visible,
                }
            )
        if not protected and (role in answer or kept):
            answer[role] = kept
    prep.validate_record(question, answer)
    return refs, excluded


def future_release_check(db, info, question, release, documents, chunks):
    if allowed(db, info, question) == 0:
        raise ValueError(f"Historical negative control has an empty corpus: {question['qid']}")
    checks = []
    for reference in release["evidence"]:
        mapped = prep.remap_reference(reference, documents, chunks)
        visible = bool(allowed(db, info, question, document_id=mapped["id"]))
        if visible or prep.timestamp(mapped["available_at"]) <= prep.timestamp(question["as_of"]):
            raise ValueError(f"Future release is available to negative control: {question['qid']}")
        checks.append(
            {
                "version_id": mapped["version_id"],
                "id": mapped["id"],
                "url": mapped["url"],
                "available_at": mapped["available_at"],
                "as_of": question["as_of"],
                "sql_visible": visible,
            }
        )
    if not checks:
        raise ValueError("A negative control needs an explicit future-release witness")
    return checks


def revalidate(frozen, source, index, out):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    manifest_bytes = (frozen / "manifest.json").read_bytes()
    prior = json.loads(manifest_bytes)
    if prior.get("schema_version") != "hw3-benchmark-v1" or not prior.get("frozen"):
        raise ValueError("Expected the frozen hw3-v1 benchmark")
    verify_files(frozen, prior)
    fq, question_lines, qlines = raw_rows(frozen / "questions.jsonl")
    fg, gold_lines, glines = raw_rows(frozen / "gold.jsonl")
    if fq.keys() != fg.keys() or Counter(q["split"] for q in fq.values()) != {
        "dev": 50,
        "test": 50,
        "reserve": 23,
    }:
        raise ValueError("Expected the same 50 dev / 50 test / 23 reserve IDs")
    oq, _ = prep.load_jsonl(source / "questions.jsonl")
    og, _ = prep.load_jsonl(source / "gold.jsonl")
    if oq.keys() != og.keys() or len(oq) != 122:
        raise ValueError("Expected original 122 question/gold pairs")
    source_hashes = {
        name: prep.file_hash(source / name)
        for name in ["questions.jsonl", "gold.jsonl", "external-dev.jsonl", "shared-dev.jsonl"]
    }
    for name, digest in source_hashes.items():
        if digest != prior["inputs"][name]["sha256"]:
            raise ValueError(f"Original source differs from pre-freeze reviewed input: {name}")
    patch_path = frozen / "audit/input_corrections.json"
    patch = json.loads(patch_path.read_bytes())
    corrected_q, corrected_g = copy.deepcopy(oq), copy.deepcopy(og)
    prep.apply_corrections(corrected_q, corrected_g, patch)
    questions, gold = copy.deepcopy(fq), copy.deepcopy(fg)
    dev_ids = {qid for qid, q in fq.items() if q["split"] == "dev"}
    for qid in dev_ids:
        if qid not in corrected_q or corrected_q[qid]["split"] != "dev":
            raise ValueError(f"Original dev membership differs: {qid}")
        expected_q = {**corrected_q[qid], "as_of": fq[qid]["as_of"]}
        if expected_q != fq[qid]:
            raise ValueError(f"Frozen dev question differs from pre-freeze reviewed source: {qid}")
        gold[qid] = copy.deepcopy(corrected_g[qid])
    before_protected = protected_hashes(fq, qlines, glines)
    index_stat = index.stat()
    index_hash = prep.file_hash(index)
    with sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        info = json.loads(db.execute("SELECT metadata FROM snapshot").fetchone()[0])
        if (
            info.get("format") != 2
            or info.get("availability_policy") != POLICY
            or info.get("build_as_of") is not None
        ):
            raise ValueError(f"A whole-corpus {POLICY} index is required")
        if info["id"] == prior["index"]["snapshot_id"] or index_hash == prior["index"]["sha256"]:
            raise ValueError(
                "Use a new index snapshot; do not overwrite the observed-version index"
            )
        # Include the additional reviewed rounded source only for deterministic resolution.
        refs_for_loading = copy.deepcopy(gold)
        refs_for_loading["nr-092"]["evidence"].append(ROUNDED_FX)
        documents, chunks = prep.reference_versions(db, refs_for_loading)
        semantic = semantic_corrections(questions, gold, documents, chunks)
        review = []
        count_cache = {}
        for qid in sorted(questions):
            question, answer = questions[qid], gold[qid]
            refs, excluded = remap_and_check(
                db, info, question, answer, documents, chunks, protected=qid not in dev_ids
            )
            if qid not in dev_ids:
                continue
            key = (question["as_of"], json.dumps(question.get("request", {}), sort_keys=True))
            if key not in count_cache:
                count_cache[key] = allowed(db, info, question)
            count = count_cache[key]
            if count == 0:
                raise ValueError(f"Dev corpus is unexpectedly empty: {qid}")
            row = {
                "qid": qid,
                "question": question["question"],
                "as_of": question["as_of"],
                "expected_action": answer["expected_action"],
                "split_group": answer["split_group"],
                "fact_count": len(answer["facts"]),
                "sql_admissible_documents": count,
                "references": refs,
                "excluded_references": excluded,
                "semantics_review": "explicit source correction"
                if qid in SEMANTIC_CORRECTIONS
                else "original pre-freeze source review",
                "needs_review": False,
            }
            if qid in HISTORICAL_POSITIVE:
                if (
                    fg[qid]["expected_action"] != "insufficient_evidence"
                    or answer["expected_action"] != "answer"
                ):
                    raise ValueError(f"Unexpected historical restoration labels: {qid}")
                row["label_restoration"] = {
                    "before": fg[qid]["expected_action"],
                    "after": answer["expected_action"],
                    "reason": (
                        "Source-grounded original facts are available under the restored "
                        "publication-date assumption, with SQL-visible exact evidence."
                    ),
                }
            if qid in FUTURE_RELEASES:
                if answer["expected_action"] != "insufficient_evidence":
                    raise ValueError(f"Unexpected historical negative label: {qid}")
                row["future_release_guard"] = future_release_check(
                    db, info, question, gold[FUTURE_RELEASES[qid]], documents, chunks
                )
                row["negative_scope"] = (
                    "Known release is unavailable while prior corpus is "
                    "nonempty; not a proof of absence across all possible "
                    "sources."
                )
            review.append(row)
    auxiliary, auxiliary_hashes = prep.auxiliary_material(source)
    quarantine = prep.leakage_report(questions, gold, auxiliary, patch, oq, og)
    blobs = {
        "questions.jsonl": replace_dev_lines(
            question_lines, {qid: questions[qid] for qid in dev_ids}
        ),
        "gold.jsonl": replace_dev_lines(gold_lines, {qid: gold[qid] for qid in dev_ids}),
        "audit/dev_review.jsonl": prep.serialized_jsonl(review),
        "audit/semantic_corrections.json": prep.serialized_json(semantic),
        "audit/quarantine.json": prep.serialized_json(quarantine),
    }
    # Declare a distinct benchmark version; legacy source files remain immutable.
    parsed_q = {
        r["qid"]: r
        for r in (
            json.loads(line) for line in blobs["questions.jsonl"].splitlines() if line.strip()
        )
    }
    parsed_g = {
        r["qid"]: r
        for r in (json.loads(line) for line in blobs["gold.jsonl"].splitlines() if line.strip())
    }
    after_qlines = {
        json.loads(line)["qid"]: line
        for line in blobs["questions.jsonl"].splitlines(keepends=True)
        if line.strip()
    }
    after_glines = {
        json.loads(line)["qid"]: line
        for line in blobs["gold.jsonl"].splitlines(keepends=True)
        if line.strip()
    }
    after_protected = protected_hashes(parsed_q, after_qlines, after_glines)
    if before_protected != after_protected or any(
        parsed_q[qid] != fq[qid] or parsed_g[qid] != fg[qid] for qid in fq if qid not in dev_ids
    ):
        raise ValueError("Protected test/reserve rows changed")
    smoke = prep.select_smoke(questions, gold)
    blobs["dev_smoke.json"] = prep.serialized_json(smoke)
    protected_audit = {
        "before": before_protected,
        "after": after_protected,
        "identical_bytes": True,
        "reference_temporal_check": (
            "Index availability is no later than preserved reference "
            "availability; exact version/quotes/chunk IDs and SQL guards "
            "checked."
        ),
        "labels_revised": False,
        "inference_runs": 0,
    }
    blobs["audit/protected_splits.json"] = prep.serialized_json(protected_audit)
    audit_metadata = {
        "schema_version": "dev-dates-revalidation-v2",
        "dev_reviewed": len(review),
        "semantic_source_corrections": len(semantic),
        "historical_positive_restorations": len(HISTORICAL_POSITIVE),
        "historical_negative_release_guards": len(FUTURE_RELEASES),
        "needs_review": [],
        "human_annotation": False,
        "model_answers_consulted": False,
        "inference_runs": 0,
        "label_origin": (
            "Original source-reviewed labels, four explicitly reviewed source "
            "corrections, deterministic reference/time validation."
        ),
        "prior_semantic_review_sha256": prep.file_hash(frozen / "audit/review.json"),
        "corrections_sha256": prep.sha256(blobs["audit/semantic_corrections.json"]),
        "dev_review_sha256": prep.sha256(blobs["audit/dev_review.jsonl"]),
    }
    blobs["audit/review.json"] = prep.serialized_json(audit_metadata)
    new_manifest = {
        "schema_version": "hw3-benchmark-v2",
        "benchmark_version": "hw3-dates-v2",
        "frozen": True,
        "common_as_of": prior["common_as_of"],
        "counts": prior["counts"],
        "total": len(questions),
        "dev_label_counts": dict(Counter(gold[qid]["expected_action"] for qid in dev_ids)),
        "dev_fact_count": sum(len(gold[qid]["facts"]) for qid in dev_ids),
        "dev_positive_groups": len(
            {
                gold[qid]["split_group"]
                for qid in dev_ids
                if gold[qid]["expected_action"] == "answer"
            }
        ),
        "dev_groups": len({gold[qid]["split_group"] for qid in dev_ids}),
        "derived_from": {
            "benchmark": "hw3-v1",
            "manifest_sha256": prep.sha256(manifest_bytes),
            "questions_sha256": prep.file_hash(frozen / "questions.jsonl"),
            "gold_sha256": prep.file_hash(frozen / "gold.jsonl"),
        },
        "index": {
            "filename": index.name,
            "sha256": index_hash,
            "snapshot_id": info["id"],
            "availability_policy": POLICY,
        },
        "inputs": {
            "original_questions_sha256": prep.file_hash(source / "questions.jsonl"),
            "original_gold_sha256": prep.file_hash(source / "gold.jsonl"),
            "pre_freeze_corrections_sha256": prep.file_hash(patch_path),
            "original_review_sha256": prep.file_hash(frozen / "audit/review.json"),
            "auxiliary": auxiliary_hashes,
            "script_sha256": prep.file_hash(Path(__file__)),
        },
        "files": {
            name: {"sha256": prep.sha256(blob), "bytes": len(blob)} for name, blob in blobs.items()
        },
        "annotations": {
            "origin": audit_metadata["label_origin"],
            "independent_expert_annotation": False,
            "source_grounded_review_audit": "audit/review.json",
            "closed_test_inference_run": False,
        },
        "protected_splits": protected_audit,
        "test_inference_runs": 0,
        "dev_smoke": {"file": "dev_smoke.json", "n": smoke["n"]},
        "limits": [
            (
                "First archived text is assumed available since publication; "
                "unobserved historical edits cannot be excluded."
            ),
            (
                "Web publication time uses the restored calendar-day assumption, "
                "conservatively available at Moscow end-of-day."
            ),
            (
                "Test/reserve labels are byte-preserved from hw3-v1 and not "
                "reannotated; their historical refusal semantics require review "
                "before a future closed test."
            ),
            (
                "This corrected dev and observed-version dev are different "
                "benchmarks; do not pair their model results as one experiment."
            ),
            (
                "Source-based LLM-assisted review is not human annotation or "
                "independent real-world fact checking."
            ),
        ],
    }
    after = index.stat()
    if (index_stat.st_ino, index_stat.st_size, index_stat.st_mtime_ns, index_stat.st_ctime_ns) != (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("Index changed during revalidation")
    if (frozen / "manifest.json").read_bytes() != manifest_bytes:
        raise ValueError("Frozen manifest changed during revalidation")
    verify_files(frozen, prior)
    if any(prep.file_hash(source / name) != digest for name, digest in source_hashes.items()):
        raise ValueError("An original source changed during revalidation")
    blobs["manifest.json"] = prep.serialized_json(new_manifest)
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
    return new_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frozen", type=prep.project_path, default=prep.RESEARCH_ROOT / "data/benchmark/hw3-v1"
    )
    parser.add_argument(
        "--source", type=prep.project_path, default=prep.RESEARCH_ROOT / "data/benchmark"
    )
    parser.add_argument("--index", type=prep.project_path, required=True)
    parser.add_argument("--out", type=prep.project_path, required=True)
    args = parser.parse_args()
    result = revalidate(args.frozen, args.source, args.index, args.out)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "counts": result["counts"],
                "dev_label_counts": result["dev_label_counts"],
                "dev_fact_count": result["dev_fact_count"],
                "inference_run": False,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
