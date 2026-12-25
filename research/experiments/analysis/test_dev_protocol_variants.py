"""Synthetic alternate-bank, source-policy, multi-arm and vector-rebinding checks."""

import copy
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compare_rerankers_dev as rerank
import compare_retrieval_dev as search
import evaluate_rag_dev as evaluate
import test_evaluate_rag_dev as fixtures

from news_rag import retrieval

try:
    import numpy as np
except ImportError:
    np = None


def bank(folder, answers=43, fact_count=80, declare=True):
    rows, gold = [], []
    extra = fact_count - answers
    for i in range(50):
        qid = f"nr-{i + 1:03d}"
        action = (
            "answer"
            if i < answers
            else "insufficient_evidence"
            if i < 48
            else "needs_clarification"
        )
        rows.append({"qid": qid, "question": "Synthetic question", "split": "dev"})
        facts = [{"id": "f1"}] * (1 + (i < extra)) if i < answers else []
        gold.append({"qid": qid, "expected_action": action, "facts": facts})
    manifest = {
        "schema_version": "hw3-benchmark-v2" if declare else "hw3-benchmark-v1",
        "frozen": True,
        "counts": {"dev": 50, "test": 50, "reserve": 23},
        "files": {},
    }
    if declare:
        manifest.update(
            dev_label_counts={
                "answer": answers,
                "insufficient_evidence": 48 - answers,
                "needs_clarification": 2,
            },
            dev_fact_count=fact_count,
        )
    for name, values in (("questions.jsonl", rows), ("gold.jsonl", gold)):
        path = folder / name
        path.write_text("".join(json.dumps(value) + "\n" for value in values))
        manifest["files"][name] = {"sha256": search.file_hash(path), "bytes": path.stat().st_size}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return manifest


class ProtocolVariants(unittest.TestCase):
    def test_historical_idf_requires_explicit_mvp_only_opt_in(self):
        mvp, strict = "first-version-by-publication-v2", "observed-version-v1"
        self.assertFalse(search.allow_historical_statistics({}, mvp))
        self.assertFalse(search.allow_historical_statistics({}, strict))
        allowed = {"historical_bm25_statistics": "whole-corpus-mvp"}
        self.assertTrue(search.allow_historical_statistics(allowed, mvp))
        for protocol, policy in [
            (allowed, strict),
            (allowed, "unknown"),
            ({"historical_bm25_statistics": "other"}, mvp),
        ]:
            with self.assertRaises(ValueError):
                search.allow_historical_statistics(protocol, policy)

    def test_explicit_alternate_denominators_and_legacy_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            manifest = bank(folder)
            self.assertEqual(len(search.read_dev(folder)[0]), 50)
            self.assertEqual(len(evaluate.read_bank(folder)[0]), 50)
            for field, value in (
                ("dev_fact_count", 81),
                ("dev_label_counts", search.DEFAULT_LABEL_COUNTS),
            ):
                broken = {**manifest, field: value}
                (folder / "manifest.json").write_text(json.dumps(broken))
                for reader in (search.read_dev, evaluate.read_bank):
                    with self.assertRaises(ValueError):
                        reader(folder)
            for bad in (
                {**manifest, "dev_fact_count": True},
                {key: value for key, value in manifest.items() if key != "dev_label_counts"},
            ):
                (folder / "manifest.json").write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    search.read_dev(folder)
            bank(folder, answers=40, fact_count=73, declare=False)
            self.assertEqual(len(evaluate.read_bank(folder)[0]), 50)
            bank(folder, answers=43, fact_count=80, declare=False)
            with self.assertRaises(ValueError):
                search.read_dev(folder)
            with self.assertRaises(ValueError):
                evaluate.read_bank(folder)

    def test_reranker_summary_uses_actual_facts_and_rejects_bad_actions(self):
        queries = []
        for i in range(50):
            action = (
                "answer" if i < 43 else "insufficient_evidence" if i < 48 else "needs_clarification"
            )
            covered = {
                "required_facts": 2 if i < 43 else 0,
                "fact_ids": ["f1"] if i < 43 else [],
                "all_facts": False,
            }
            queries.append(
                {
                    "qid": str(i),
                    "split": "dev",
                    "expected_action": action,
                    "split_group": str(i),
                    "coverage": dict.fromkeys(("5", "10", "20", "context"), covered),
                    "metrics": dict.fromkeys(search.METRICS, 0.5),
                    "rerank_executed": False,
                    "reranker_ms": None,
                    "top": [],
                }
            )
        summary = rerank.quality_summary(queries)
        self.assertEqual(summary["answerable_questions"], 43)
        self.assertEqual(summary["required_positive_facts"], 86)
        self.assertEqual(summary["fact_micro"]["seed_fact_recall@20"], 0.5)
        for query in queries:
            query.update(
                search_executed=False,
                retrieval_ms=None,
                question_sha256=query["qid"],
                as_of="2026-11-09T01:00:00+03:00",
            )
        retrieved = search.summarize(queries)
        self.assertEqual(retrieved["answerable_questions"], 43)
        before = {
            "mode": "bm25",
            "protocol": {},
            "inputs": {},
            "code_sha256": {},
            "queries": queries,
            "summary": retrieved,
        }
        after = {**copy.deepcopy(before), "mode": "hybrid"}
        with patch.dict(search.PROTOCOL, bootstrap_resamples=20):
            paired = search.paired_bootstrap(before, after)
        self.assertEqual(paired["questions"], 43)
        self.assertEqual(paired["metrics"]["seed_fact_recall@20"]["percentile_ci95"], [0, 0])
        queries[0]["expected_action"] = "invalid"
        with self.assertRaises(ValueError):
            rerank.quality_summary(queries)
        for policy in search.KNOWN_POLICIES:
            search.check_policy({"availability_policy": policy}, policy)
        for actual, expected in (
            ("unknown", "unknown"),
            ("observed-version-v1", "first-version-by-publication-v2"),
        ):
            with self.assertRaises(ValueError):
                search.check_policy({"availability_policy": actual}, expected)

    def fixture(self):
        fixture = fixtures.ScorecardTests(
            methodName="test_structural_success_does_not_create_semantic_success"
        )
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        return fixture

    def test_source_policies_keep_their_own_first_version_contract(self):
        fixture = self.fixture()
        fixture.db.execute(
            "UPDATE snapshot SET metadata=?",
            (
                json.dumps(
                    {
                        "id": "snapshot",
                        "format": 2,
                        "availability_policy": "first-version-by-publication-v2",
                    }
                ),
            ),
        )
        fixture.db.execute("UPDATE documents SET available_at=published_at")
        sources = evaluate.Sources(fixture.db, "snapshot", "first-version-by-publication-v2")
        _, issues = sources.get("c1", "2026-03-19T13:00:00+00:00")
        self.assertEqual(issues, [])
        with self.assertRaises(ValueError):
            evaluate.Sources(fixture.db, "snapshot", "observed-version-v1")
        fixture.db.execute(
            "UPDATE snapshot SET metadata=?",
            (json.dumps({"id": "snapshot", "format": 2, "availability_policy": "unknown"}),),
        )
        with self.assertRaises(ValueError):
            evaluate.Sources(fixture.db, "snapshot")

    def test_single_arm_roundtrip_and_zero_or_four_arm_rejection(self):
        fixture = self.fixture()
        card = evaluate.evaluate_record(fixture.row, fixture.record(), fixture.sources)
        rows = [{**copy.deepcopy(card), "qid": f"nr-{i:03d}"} for i in range(1, 51)]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            paths = []
            for arm in ("selected", "other-a", "other-b", "other-c"):
                path = folder / f"{arm}.json"
                evaluate.write_new(
                    path,
                    {
                        "schema_version": "hw3-rag-dev-scorecard-v1",
                        "arm": arm,
                        "rows": rows,
                        "inputs": {
                            "plan_sha256": "plan",
                            "bank_manifest_sha256": "bank",
                            "index_sha256": "index",
                            "records_sha256": {row["qid"]: arm for row in rows},
                        },
                    },
                )
                paths.append(path)
            for invalid in ([], paths):
                with self.assertRaises(ValueError):
                    evaluate.blind(
                        SimpleNamespace(
                            scorecards=invalid, seed=7, reviewers=["a"], out_dir=folder / "invalid"
                        )
                    )
            result = evaluate.blind(
                SimpleNamespace(
                    scorecards=paths[:1], seed=7, reviewers=["a"], out_dir=folder / "blind"
                )
            )
            self.assertEqual(result["packets"], 50)
            reviews = folder / "reviews"
            reviews.mkdir()
            for path in (folder / "blind/packets").glob("*.json"):
                packet = evaluate.read_json(path)
                evaluate.write_new(
                    reviews / path.name,
                    {key: packet[key] for key in ("packet_id", "packet_sha256", "review")},
                )
            result = evaluate.unblind(
                SimpleNamespace(
                    mapping=folder / "blind/private-mapping.json",
                    reviews_dir=reviews,
                    out_dir=folder / "mapped",
                )
            )
            self.assertEqual(result, {"mapped_reviews": 50, "arms": 1, "API_calls": 0})
            bundle = evaluate.read_json(folder / "mapped/selected-reviews.json")
            self.assertEqual(set(bundle["reviews"]), {row["qid"] for row in rows})
            self.assertEqual(bundle["plan_sha256"], "plan")
            self.assertEqual(bundle["records_sha256"], {row["qid"]: "selected" for row in rows})

    def test_three_arm_blinding_roundtrip_and_safe_aliases(self):
        fixture = self.fixture()
        card = evaluate.evaluate_record(fixture.row, fixture.record(), fixture.sources)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            paths = []
            for arm in ("qwen-small", "qwen-large", "gemma"):
                rows = [{**copy.deepcopy(card), "qid": f"nr-{i:03d}"} for i in range(1, 51)]
                path = folder / f"{arm}.json"
                evaluate.write_new(
                    path,
                    {
                        "schema_version": "hw3-rag-dev-scorecard-v1",
                        "arm": arm,
                        "rows": rows,
                        "inputs": {
                            "plan_sha256": "plan",
                            "bank_manifest_sha256": "bank",
                            "index_sha256": "index",
                            "records_sha256": {row["qid"]: arm for row in rows},
                        },
                    },
                )
                paths.append(path)
            summary = evaluate.blind(
                SimpleNamespace(
                    scorecards=paths, seed=7, reviewers=["a", "b"], out_dir=folder / "blind"
                )
            )
            self.assertEqual(summary["packets"], 150)
            reviews = folder / "reviews"
            reviews.mkdir()
            for path in (folder / "blind/packets").glob("*.json"):
                packet = evaluate.read_json(path)
                evaluate.write_new(
                    reviews / path.name,
                    {key: packet[key] for key in ("packet_id", "packet_sha256", "review")},
                )
            summary = evaluate.unblind(
                SimpleNamespace(
                    mapping=folder / "blind/private-mapping.json",
                    reviews_dir=reviews,
                    out_dir=folder / "mapped",
                )
            )
            self.assertEqual(summary["mapped_reviews"], 150)
            self.assertEqual(summary["arms"], 3)
            self.assertEqual(
                len(evaluate.read_json(folder / "mapped/gemma-reviews.json")["reviews"]), 50
            )
            with self.assertRaises(ValueError):
                evaluate.blind(
                    SimpleNamespace(
                        scorecards=[paths[0], paths[0]],
                        seed=7,
                        reviewers=["a"],
                        out_dir=folder / "duplicate",
                    )
                )
        for arm in ("../secret", "a/b", "", ".."):
            with self.assertRaises(ValueError):
                evaluate.safe_arm(arm)


@unittest.skipIf(np is None, "Install semantic extras for vector rebinding checks")
class CorpusCompatibility(unittest.TestCase):
    def test_trade_dates_audit_and_exact_bge_vector_rebinding(self):
        import prepare_corpus as corpus

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "docs/reference").mkdir(parents=True)
            (folder / "schemas").mkdir()
            (folder / "schemas/news_document.schema.json").write_text('{"type":"object"}')
            observed = "2026-11-08T20:00:00+00:00"
            inputs = []
            for name, filename in (
                ("telegram", "telegram_all12.json"),
                ("trade", "trade_news_full.json"),
            ):
                doc = {
                    "id": f"{name}:1",
                    "source": "example.org",
                    "url": "https://example.org/1",
                    "text": "Synthetic 42 tonnes.",
                    "language": "ru",
                    "published_at": "2026-09-17T12:00:00Z" if name == "telegram" else None,
                    "metadata": {"observed_at": observed, "records": [{"dates": "2026-09-18"}]},
                }
                path = folder / f"{name}.jsonl"
                path.write_text(json.dumps(doc) + "\n")
                inputs.append(path)
                meta = {"path": path.name, "sha256": corpus.sha256(path), "documents": 1}
                (folder / "docs/reference" / filename).write_text(
                    json.dumps({"files": [meta], "normalized": meta})
                )
            old, new = folder / "old.sqlite3", folder / "new.sqlite3"
            old_info = retrieval.build_index(old, *inputs)
            info = retrieval.build_index(new, *inputs)
            path = retrieval.vector_path(old, "bge-m3")
            path.mkdir()
            vectors = np.zeros((2, 1024), dtype=np.float32)
            vectors[:, 0] = 1
            np.save(path / "vectors.npy", vectors)
            corpus.save(
                path / "metadata.json",
                dict(
                    retrieval.model_spec("bge-m3"), index_id=old_info["id"], chunks=2, truncated=0
                ),
            )
            with closing(retrieval.open_index(new)) as db:
                verified = corpus.verify_inputs(folder, db, info)
                self.assertEqual(verified["trade"]["checks"]["unknown_published_at"], 0)
                rebound = corpus.reuse_vectors(old, new, db, info, "bge-m3")
                self.assertEqual(rebound["index_id"], info["id"])
                np.testing.assert_array_equal(
                    np.load(retrieval.vector_path(new, "bge-m3") / "vectors.npy"), vectors
                )
            with sqlite3.connect(new) as db:
                db.execute("UPDATE documents SET available_at=observed_at WHERE corpus='trade'")
            with (
                closing(retrieval.open_index(new)) as db,
                self.assertRaisesRegex(ValueError, "Invalid availability"),
            ):
                corpus.verify_inputs(folder, db, info)
            with sqlite3.connect(new) as db:
                db.execute("UPDATE chunks SET text='changed' WHERE chunk_id=1")
            with (
                closing(retrieval.open_index(new)) as db,
                self.assertRaisesRegex(ValueError, "alignment/text"),
            ):
                corpus.reuse_vectors(old, new, db, info, "bge-m3")


if __name__ == "__main__":
    unittest.main()
