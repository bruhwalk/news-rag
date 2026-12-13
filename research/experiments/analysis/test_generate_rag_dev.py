"""Billing/context/resume checks use only synthetic requests and MockTransport."""

import json
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import generate_rag_dev as run
import httpx

from news_rag.llm import LLMError
from news_rag.rag import validate_answer


class GenerationSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.temp)
        self.enterContext(
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "synthetic-only"}, clear=True)
        )
        self.path = self.root / "records/baseline/nr-001.json"
        self.record = {
            "qid": "nr-001",
            "arm": "baseline",
            "plan_sha256": "plan",
            "state": "running",
            "trace": {},
            "generation": {},
        }
        self.payload = {"question": "Синтетический вопрос", "evidence": []}
        self.job = {
            "requires_api": True,
            "generator_input": {"system": "Система", "payload": self.payload},
        }
        self.calls = 0

    def client(
        self,
        *,
        raw='{"status":"insufficient_evidence","claims":[],"message":"Нет данных"}',
        finish="stop",
        usage=None,
        budget="5",
        choices_override=None,
    ):
        def respond(request):
            self.calls += 1
            body = json.loads(request.content)
            self.assertEqual(body["model"], run.MODEL)
            self.assertEqual(
                body["provider"],
                {"only": [run.PROVIDER], "allow_fallbacks": False, "max_price": run.PRICE_CAP},
            )
            self.assertEqual(body["max_tokens"], 1024)
            return httpx.Response(
                200,
                json={
                    "id": "synthetic",
                    "model": run.MODEL,
                    "provider": "DeepInfra",
                    "usage": usage
                    if usage is not None
                    else {"prompt_tokens": 50, "completion_tokens": 20, "cost": 0.0001},
                    "choices": choices_override
                    if choices_override is not None
                    else [{"finish_reason": finish, "message": {"content": raw}}],
                },
            )

        return run.CapturingClient(
            self.job,
            self.record,
            self.path,
            run.Budget(self.root, "plan", budget),
            transport=httpx.MockTransport(respond),
        )

    def test_context_mismatch_never_reserves_or_sends(self):
        client = self.client()
        with self.assertRaises(run.ProtocolError):
            client.complete("Система", {"question": "Другая строка"}, 1)
        self.assertEqual(self.calls, 0)
        self.assertNotIn("reserved_cost_usd", self.record["generation"])

    def test_hard_budget_rejects_before_http(self):
        client = self.client(budget="0.000001")
        with self.assertRaises(run.ProtocolError):
            client.complete("Система", self.payload, 1)
        self.assertEqual(self.calls, 0)

    def test_invalid_draft_retains_raw_usage_cost_and_no_headers(self):
        client = self.client(raw="{invalid-json")
        raw, _meta = client.complete("Система", self.payload, 1)
        with self.assertRaises(ValueError):
            validate_answer(raw, {})
        stored = json.loads(self.path.read_text())
        self.assertEqual(stored["generation"]["raw"], "{invalid-json")
        self.assertEqual(stored["generation"]["actual_cost_usd"], "0.0001")
        self.assertEqual(stored["trace"]["generator_input"], self.job["generator_input"])
        self.assertNotIn("synthetic-only", run.canonical(stored))
        self.assertNotIn("Authorization", run.canonical(stored))

    def test_sdk_incomplete_response_still_retains_billed_body(self):
        client = self.client(raw="partial", finish="length")
        with self.assertRaises(LLMError):
            client.complete("Система", self.payload, 1)
        stored = json.loads(self.path.read_text())
        self.assertEqual(stored["generation"]["raw"], "partial")
        self.assertEqual(stored["generation"]["usage"]["prompt_tokens"], 50)
        self.assertEqual(self.calls, 1)

    def test_malformed_choices_remain_sdk_format_error_with_raw_body_saved(self):
        client = self.client(choices_override=["not-a-choice-object"])
        with self.assertRaises(LLMError):
            client.complete("Система", self.payload, 1)
        saved = json.loads(self.path.read_text())
        self.assertEqual(
            saved["generation"]["http_response"]["json"]["choices"], ["not-a-choice-object"]
        )
        self.assertEqual(saved["generation"]["actual_cost_usd"], "0.0001")

    def test_usage_bounds_are_detected_and_unknown_cost_stays_reserved(self):
        client = self.client(usage={"prompt_tokens": run.INPUT_LIMIT + 1, "completion_tokens": 20})
        client.complete("Система", self.payload, 1)
        generation = json.loads(self.path.read_text())["generation"]
        self.assertIn("budget_violation", generation)
        self.assertNotIn("actual_cost_usd", generation)
        self.assertEqual(generation["charged_upper_bound_usd"], generation["reserved_cost_usd"])

    def test_uncertain_resume_does_not_retry_and_changed_plan_rejected(self):
        self.record["state"] = "reserved"
        self.record["generation"] = {"reserved_cost_usd": "0.01", "charged_upper_bound_usd": "0.01"}
        run.write(self.path, self.record)
        self.assertTrue(run.resume_done(self.path, "plan"))
        self.assertEqual(json.loads(self.path.read_text())["error"]["type"], "UnknownOutcome")
        with self.assertRaises(ValueError):
            run.resume_done(self.path, "different-plan")

    def test_fatal_guard_stops_execute_before_the_next_job(self):
        questions = [{"qid": f"nr-{i:03d}", "split": "dev"} for i in range(50)]
        jobs = [
            {
                "qid": q["qid"],
                "arm": arm,
                "requires_api": True,
                "request": {
                    "question": "Синтетика?",
                    "as_of": "2026-11-09T01:00:00+03:00",
                    "freshness": "off",
                },
                "expected_action": "answer",
                "context_ids": [],
                "generator_input": {"system": "p", "payload": {"ok": True}},
            }
            for q in questions
            for arm in ["baseline", "mvp"]
        ]
        manifest = self.root / "manifest.json"
        run.write(manifest, {"synthetic": True})
        plan = {
            "paths": {"bank_manifest": str(manifest), "index": str(manifest)},
            "sha256": {"bank_manifest": run.sha(manifest), "index": run.sha(manifest)},
            "model": run.MODEL,
            "provider": run.PROVIDER,
            "rows": 100,
            "jobs": jobs,
            "budget_usd": "5",
            "arms": {"baseline": {"reranker": None}, "mvp": {"reranker": None}},
            "prompt": "p",
            "prompt_sha256": "p",
            "index_snapshot_id": "s",
        }
        run.write(self.root / "plan.json", plan)
        counter = {"paid_pipeline_entries": 0}

        class FakeRAG:
            def __init__(self, *args, generator, **kwargs):
                self.generator = generator

            def run(self, *args, **kwargs):
                if isinstance(self.generator, run.DryClient):
                    return self.generator.complete("p", {"ok": True}, 1)
                counter["paid_pipeline_entries"] += 1
                return self.generator.complete("p", {"WRONG": True}, 1)

        encoder = SimpleNamespace(
            device="cpu", parameters=lambda: iter([SimpleNamespace(dtype="float32")])
        )
        args = SimpleNamespace(
            output=self.root, approved_plan_sha256=run.sha(self.root / "plan.json"), dotenv=None
        )
        with (
            patch.object(run, "read_dev", return_value=(questions, {})),
            patch.object(run.llm, "load_settings"),
            patch.object(run, "RAG", FakeRAG),
            patch.object(run.retrieval, "load_encoder", return_value=encoder),
            self.assertRaises(run.ProtocolError),
        ):
            run.execute(args)
        self.assertEqual(counter["paid_pipeline_entries"], 1)
        saved = list((self.root / "records").glob("*/*.json"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(json.loads(saved[0].read_text())["error"]["type"], "ProtocolError")

    def test_wrong_arm_and_closed_ids_fail_before_any_pipeline(self):
        questions = [{"qid": f"nr-{i:03d}", "split": "dev"} for i in range(50)]
        index = self.root / "index.sqlite3"
        index.write_text("synthetic index")
        run.write(self.root / "manifest.json", {"synthetic": True})
        manifest = {"index": {"sha256": run.sha(index), "snapshot_id": "s"}}
        source = {
            "schema_version": "hw3-rerankers-dev-v1",
            "mode": "hybrid",
            "reranker": "none",
            "index": {"snapshot_id": "s"},
            "model": None,
            "inputs": {
                "bank_manifest_sha256": run.sha(self.root / "manifest.json"),
                "index_sha256": run.sha(index),
                "candidate_pool_sha256": "pool",
            },
            "protocol": {
                "candidate_depth": 20,
                "context": {"fragments": 8, "characters": 17000},
                "time_decay": False,
            },
            "queries": [{"qid": q["qid"]} for q in questions],
        }
        context_path = self.root / "context.json"
        args = SimpleNamespace(
            data=self.root,
            index=index,
            baseline=context_path,
            mvp=context_path,
            mvp_reranker="qwen3-0.6b",
            budget_usd="5",
            output=self.root,
        )
        for change in ["wrong_arm", "closed_id"]:
            broken = json.loads(json.dumps(source))
            if change == "wrong_arm":
                broken["reranker"] = "qwen3-0.6b"
            else:
                broken["queries"][0]["qid"] = "closed-test-id"
            run.write(context_path, broken)
            with (
                patch.object(run, "read_dev", return_value=(questions, manifest)),
                patch.object(
                    run.retrieval, "open_index", return_value=SimpleNamespace(close=lambda: None)
                ),
                patch.object(run.retrieval, "snapshot", return_value={"id": "s"}),
                patch.object(run, "RAG") as pipeline,
                self.assertRaises(ValueError),
            ):
                run.prepare(args)
            pipeline.assert_not_called()

    def test_interleaved_order_balances_first_arm_and_is_deterministic(self):
        jobs = [
            {"qid": f"nr-{i:03d}", "arm": arm} for i in range(50) for arm in ["baseline", "mvp"]
        ]
        ordered = run.interleaved_jobs(list(reversed(jobs)))
        self.assertEqual(ordered, run.interleaved_jobs(jobs))
        self.assertEqual([j["arm"] for j in ordered[:4]], ["baseline", "mvp", "mvp", "baseline"])
        first = [ordered[i]["arm"] for i in range(0, 100, 2)]
        self.assertEqual(first.count("baseline"), 25)
        self.assertEqual(first.count("mvp"), 25)
        self.assertTrue(all(ordered[i]["qid"] == ordered[i + 1]["qid"] for i in range(0, 100, 2)))

    def test_project_paths_are_independent_of_cwd(self):
        self.assertEqual(run.project_path("artifacts/demo"), run.ROOT / "artifacts/demo")
        self.assertEqual(run.project_path(str(self.root)), self.root)

    def test_utf8_upper_bound_and_output_reservation(self):
        payload = {"question": "я" * 100}
        bound = run.input_bound("система", payload)
        self.assertGreater(bound, 2048 + 100)
        self.assertEqual(run.reservation(60000), Decimal("0.014048"))
        with self.assertRaises(run.ProtocolError):
            run.input_bound("", {"question": "😀" * 16000})


if __name__ == "__main__":
    unittest.main()
