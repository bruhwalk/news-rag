"""Synthetic offline checks; no retrieval models or evaluation questions are executed."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compare_retrieval_dev as compare


def hit(chunk_id, text, *, start=0, document=None):
    return {
        "chunk_id": chunk_id,
        "version_id": "v1",
        "id": document or str(chunk_id),
        "text": text,
        "start": start,
        "end": start + len(text),
    }


def synthetic_rows():
    return [
        {
            "qid": f"dev-{i}",
            "split": "dev",
            "expected_action": "answer"
            if i < 40
            else "insufficient_evidence"
            if i < 48
            else "needs_clarification",
        }
        for i in range(50)
    ]


class RetrievalComparisonTests(unittest.TestCase):
    def test_complete_multichunk_quotes_and_or_logic(self):
        row = {
            "evidence": [
                {"ref_id": "e1", "version_id": "v1", "start": 0, "end": 10, "quote": "42\n tonnes"},
                {"ref_id": "e2", "version_id": "v2", "start": 0, "end": 1, "quote": "7"},
            ],
            "facts": [
                {"id": "and", "evidence_sets": [["e1", "e2"]]},
                {"id": "or", "evidence_sets": [["e1"], ["e2"]]},
            ],
        }
        first, second = hit(1, "42"), hit(2, "tonnes", start=4)
        self.assertEqual(compare.coverage(row, [first])["fact_ids"], [])
        self.assertEqual(compare.coverage(row, [first, second])["fact_ids"], ["or"])
        other = {**hit(3, "7"), "version_id": "v2"}
        self.assertEqual(compare.coverage(row, [first, second, other])["fact_ids"], ["and", "or"])

    def test_production_budget_and_masked_quote_visibility(self):
        hits = [
            hit(1, "a" * 6000, document="a"),
            hit(2, "b" * 6000, document="a"),
            hit(3, "c" * 5, document="a"),
            hit(4, "d" * 6000),
            hit(5, "e" * 4000),
            hit(6, "f" * 1000),
            hit(7, "g"),
        ]
        packed = list(compare.select_context(hits, 8, 17000).values())
        self.assertEqual([h["chunk_id"] for h in packed], [1, 2, 5, 6])
        self.assertEqual(sum(len(h["text"]) for h in packed), 17000)
        self.assertEqual(
            len(compare.select_context([hit(i, str(i)) for i in range(10)], 8, 17000)), 8
        )
        raw = hit(20, "mail a@example.org 42")
        packed = list(compare.select_context([raw], 8, 17000).values())
        spans = compare.visible_context_spans(packed, [raw])
        for quote, expected in [("42", True), ("a@example.org", False)]:
            start = raw["text"].index(quote)
            row = {
                "evidence": [
                    {
                        "ref_id": "e",
                        "version_id": "v1",
                        "quote": quote,
                        "start": start,
                        "end": start + len(quote),
                    }
                ],
                "facts": [{"id": "f", "evidence_sets": [["e"]]}],
            }
            self.assertEqual(compare.coverage(row, spans)["all_facts"], expected)

    def test_closed_ids_and_wrong_denominators_are_rejected_before_search(self):
        rows = synthetic_rows()
        compare.require_dev(rows)
        rows[0]["split"] = "test"
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(
                out=Path(temp) / "unused.json", data=Path(temp), protocol=compare.DEFAULT_PROTOCOL
            )
            with (
                patch.object(compare, "read_dev", return_value=(rows, {})),
                patch.object(compare.retrieval, "search") as search,
            ):
                with self.assertRaises(ValueError):
                    compare.run(args)
                search.assert_not_called()
                self.assertFalse(args.out.exists())
        with self.assertRaises(ValueError):
            compare.require_dev(synthetic_rows()[:-1])

    def test_registered_protocol_binds_inputs_and_fixed_budgets(self):
        registered = json.loads(compare.DEFAULT_PROTOCOL.read_text())
        inputs = {
            "bank_manifest_sha256": registered["bank_manifest_sha256"],
            "index_sha256": registered["snapshot"]["sha256"],
        }
        manifest = {"index": registered["snapshot"]}
        self.assertEqual(
            compare.validate_protocol(compare.DEFAULT_PROTOCOL, inputs, manifest),
            compare.file_hash(compare.DEFAULT_PROTOCOL),
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "protocol.json"
            for key, value in [
                ("candidate_depth", 19),
                ("bank_manifest_sha256", "changed"),
                ("context", {**registered["context"], "characters": 16999}),
            ]:
                path.write_text(json.dumps({**registered, key: value}))
                with self.assertRaises(ValueError):
                    compare.validate_protocol(path, inputs, manifest)
            with self.assertRaises(ValueError):
                compare.validate_protocol(
                    compare.DEFAULT_PROTOCOL, {**inputs, "index_sha256": "changed"}, manifest
                )

    def test_summary_excludes_nonanswers_and_bootstrap_checks_implementation(self):
        queries = []
        for i, row in enumerate(synthetic_rows()):
            positive = row["expected_action"] == "answer"
            covered = {
                "fact_ids": ["f1"] if positive else [],
                "required_facts": 2 if positive else 0,
            }
            queries.append(
                {
                    **row,
                    "split_group": f"group-{i % 36}",
                    "question_sha256": str(i),
                    "as_of": "2026-11-09T01:00:00+03:00",
                    "search_executed": i < 44,
                    "retrieval_ms": 1 if i < 44 else None,
                    "top": [],
                    "metrics": {key: 0.5 for key in compare.METRICS} if positive else {},
                    "coverage": {key: covered for key in ["5", "10", "20", "context"]},
                }
            )
        summary = compare.summarize(queries)
        self.assertEqual(summary["question_macro"]["seed_fact_recall@20"], 0.5)
        self.assertEqual(summary["positive_groups"], 36)
        self.assertEqual(summary["required_positive_facts"], 80)
        self.assertEqual(summary["retrieval_latency_current"]["n"], 44)
        self.assertEqual(summary["historical_empty_corpus"], 6)
        baseline = {
            "mode": "bm25",
            "protocol": {},
            "inputs": {},
            "code_sha256": {},
            "queries": queries,
            "summary": summary,
        }
        hybrid = {**copy.deepcopy(baseline), "mode": "hybrid"}
        paired = compare.paired_bootstrap(baseline, hybrid)
        self.assertEqual(paired["groups"], 36)
        self.assertEqual(paired["metrics"]["seed_fact_recall@20"]["percentile_ci95"], [0, 0])
        hybrid["code_sha256"]["coverage_helper"] = "changed"
        with self.assertRaises(ValueError):
            compare.paired_bootstrap(baseline, hybrid)


if __name__ == "__main__":
    unittest.main()
