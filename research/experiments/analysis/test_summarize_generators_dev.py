"""Synthetic checks for cohort/provenance guards, billing uncertainty and grouped comparison."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import summarize_generators_dev as run


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(root, aliases=("qwen36", "qwen38", "gemma4", "baseline")):
    data = root / "bank"
    write(data / "manifest.json", {"synthetic": True})
    manifest = {"index": {"sha256": "index-hash"}}
    rows = []
    for i in range(50):
        action = (
            "answer" if i < 40 else "insufficient_evidence" if i < 48 else "needs_clarification"
        )
        rows.append(
            {
                "qid": f"nr-{i:03d}",
                "split": "dev",
                "expected_action": action,
                "facts": [{"id": "f1"}] if i < 40 else [],
                "split_group": f"g{i // 2}",
                "question": "Synthetic question",
                "as_of": "2026-11-09T01:00:00+03:00",
            }
        )
    scorecards, directories = {}, {}
    for alias in aliases:
        inner = "old-mvp" if alias == "qwen36" else alias
        cards, hashes = [], {}
        directory = root / alias / "records"
        for i, row in enumerate(rows):
            positive = row["expected_action"] == "answer"
            accepted = not (alias == "qwen36" and i == 0 or alias == "gemma4" and i < 2)
            claims = [{"text": "Synthetic answer", "evidence_ids": ["c1"]}] if positive else []
            status = "answered" if positive else row["expected_action"]
            response = {"status": status, "claims": claims, "answer": "Synthetic answer"}
            record = {
                "qid": row["qid"],
                "arm": inner,
                "split": "dev",
                "state": "done",
                "plan_sha256": "plan-" + alias,
                "response": response,
                "error": None,
                "generation": {
                    "reserved_cost_usd": "0.01",
                    "actual_cost_usd": "0.00001",
                    "charged_upper_bound_usd": "0.00001",
                    "http_latency_ms": 10 + i,
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10},
                    "http_response": {
                        "status_code": 200,
                        "json": {"choices": [{"finish_reason": "stop"}]},
                    },
                },
            }
            path = directory / f"{row['qid']}.json"
            write(path, record)
            hashes[row["qid"]] = run.file_hash(path)
            cards.append(
                {
                    "qid": row["qid"],
                    "expected_action": row["expected_action"],
                    "actual_action": status,
                    "gold_facts": row["facts"],
                    "as_of": row["as_of"],
                    "question": row["question"],
                    "response": response,
                    "semantic_review_complete": True,
                    "acceptable": accepted,
                    "deterministic": {"pass": True, "action_match": True, "violations": []},
                    "answer_fact_correct_count": len(row["facts"]),
                    "answer_fact_completeness": 1 if positive else None,
                    "claim_admissibility": {"c1": True} if positive else {},
                    "seed_proofs_in_context": {"fraction": 1 if positive else None},
                    "review": {
                        "reviewer": "synthetic",
                        "origin": "human_source_review",
                        "facts": {"f1": "correct"} if positive else {},
                        "claims": {"c1": "supported"} if positive else {},
                        "criteria": dict.fromkeys(run.CRITERIA, "pass"),
                        "critical": [] if accepted else ["synthetic error"],
                        "notes": "",
                    },
                }
            )
        card = {
            "schema_version": "hw3-rag-dev-scorecard-v1",
            "arm": inner,
            "rows": cards,
            "inputs": {
                "bank_manifest_sha256": run.file_hash(data / "manifest.json"),
                "index_sha256": "index-hash",
                "plan_sha256": "plan-" + alias,
                "records_sha256": hashes,
            },
        }
        scorecards[alias] = root / alias / "scorecard.json"
        directories[alias] = directory
        write(scorecards[alias], card)
    return data, rows, manifest, scorecards, directories


class SummaryTests(unittest.TestCase):
    def test_full_cohort_outer_alias_baseline_exclusion_and_public_aggregate(self):
        with tempfile.TemporaryDirectory() as temp:
            data, rows, manifest, cards, dirs = fixture(Path(temp))
            with (
                patch.object(run, "read_dev", return_value=(rows, manifest)),
                patch.object(run, "DRAWS", 200),
            ):
                result = run.aggregate(data, cards, dirs, ["qwen36", "qwen38", "gemma4"])
            self.assertEqual(result["selection"]["winner"], "qwen38")
            self.assertNotIn("baseline", result["selection"]["candidates"])
            self.assertEqual(result["cohort"]["all_groups"], 25)
            self.assertEqual(result["cohort"]["positive_groups"], 20)
            qwen = result["arms"]["qwen38"]
            self.assertEqual(qwen["quality"]["acceptable"]["pass"], 50)
            self.assertEqual(qwen["receipts"]["total_actual_cost_usd"], "0.00050")
            self.assertEqual(qwen["receipts"]["tokens"]["prompt_tokens"]["total_known"], 1500)
            self.assertEqual(qwen["receipts"]["http_stage_api"]["p50_ms"], 34.5)
            pair = result["paired"]["qwen38-minus-qwen36"]
            self.assertEqual(pair["wins"], ["nr-000"])
            self.assertAlmostEqual(pair["all"]["delta"], 0.02)
            public = json.dumps(result)
            self.assertNotIn("Synthetic question", public)
            self.assertNotIn("Synthetic answer", public)
            self.assertNotIn(temp, public)

    def test_pending_label_and_record_mutations_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            data, rows, manifest, cards, dirs = fixture(Path(temp), ("qwen36",))
            original = run.read_json(cards["qwen36"])
            with patch.object(run, "read_dev", return_value=(rows, manifest)):
                for mutate in [
                    lambda c: c["rows"][0].update(semantic_review_complete=False),
                    lambda c: c["rows"][0]["review"]["facts"].update(f1="pending"),
                    lambda c: c["rows"][0].update(expected_action="needs_clarification"),
                    lambda c: c["inputs"].update(index_sha256="other"),
                    lambda c: c["inputs"].update(plan_sha256="other"),
                ]:
                    broken = copy.deepcopy(original)
                    mutate(broken)
                    write(cards["qwen36"], broken)
                    with self.assertRaises(ValueError):
                        run.aggregate(data, cards, dirs, ["qwen36"])
                write(cards["qwen36"], original)
                path = dirs["qwen36"] / "nr-000.json"
                record = run.read_json(path)
                record["response"]["answer"] = "Changed after review"
                write(path, record)
                with self.assertRaisesRegex(ValueError, "Record bytes differ"):
                    run.aggregate(data, cards, dirs, ["qwen36"])

    def test_unknown_billing_and_time_are_not_zero_or_a_cost_winner(self):
        record = {
            "error": {"type": "Timeout"},
            "response": None,
            "generation": {
                "reserved_cost_usd": "0.03",
                "charged_upper_bound_usd": "0.03",
                "actual_cost_usd": None,
            },
        }
        result = run.receipts([record])
        self.assertTrue(result["unknown_billing"])
        self.assertIsNone(result["total_actual_cost_usd"])
        self.assertEqual(result["charged_upper_bound_usd"], "0.03")
        self.assertEqual(result["missing_api_timing_rows"], 1)
        self.assertIsNone(result["http_stage_api"]["p95_ms"])
        self.assertEqual(result["execution_errors"], 1)
        arms = {
            a: {
                "quality": {"acceptable": {"pass": 40}, "claims": {"supported_rate": 1}},
                "receipts": {
                    "execution_errors": 0,
                    "total_actual_cost_usd": None if a == "qwen36" else "0.01",
                },
            }
            for a in ["qwen36", "qwen38"]
        }
        self.assertIsNone(run.choose(arms, list(arms))["winner"])
        arms["qwen36"]["receipts"]["total_actual_cost_usd"] = "0.01"
        self.assertEqual(run.choose(arms, list(arms))["winner"], "qwen36")

    def test_grouped_bootstrap_has_exact_paired_effect_when_every_group_wins(self):
        bank = {"a": {"split_group": "g1"}, "b": {"split_group": "g1"}, "c": {"split_group": "g2"}}
        with patch.object(run, "DRAWS", 200):
            result = run.bootstrap(
                dict.fromkeys(bank, False), dict.fromkeys(bank, True), bank, list(bank)
            )
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["questions"], 3)
        self.assertEqual(result["delta"], 1)
        self.assertEqual(result["ci95"], [1, 1])
        self.assertEqual(result["seed"], 20261206)


if __name__ == "__main__":
    unittest.main()
