"""Synthetic offline checks for three-model comparison and durable billing guards."""

import copy
import json
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compare_generators_dev as run
import httpx

CAP = {"prompt": 0.2, "completion": 2.0, "request": 0}
INPUT = {"system": "Same system", "payload": {"question": "How much?", "evidence": []}}


def job(arm="qwen36", qid="nr-001"):
    bound = run.input_bound(**INPUT)
    return {
        "qid": qid,
        "arm": arm,
        "split": "dev",
        "request": {"question": "How much?"},
        "as_of": "2026-11-09T01:00:00+03:00",
        "expected_action": "answer",
        "context_ids": [],
        "context": {},
        "generator_input": copy.deepcopy(INPUT),
        "requires_api": True,
        "input_token_upper_bound": bound,
        "reservation_usd": str(run.reservation(bound, CAP)),
        "local_response": None,
        "local_trace": None,
    }


def plan():
    jobs = [job(arm, f"nr-{i:03d}") for i in range(1, 51) for arm in run.MODELS]
    return {
        "schema": "generator-comparison-dev-v1",
        "rows": 150,
        "jobs": jobs,
        "arms": {
            arm: {"model": model, "provider": run.PROVIDER, "price_cap": CAP}
            for arm, model in run.MODELS.items()
        },
        "budget_usd": "4.95",
        "maximum_calls": 150,
        "paths": {"bank_manifest": "/unused/manifest.json"},
        "prompt_sha256": "synthetic",
        "index_snapshot_id": "snapshot",
    }


class GeneratorComparisonTests(unittest.TestCase):
    def test_exact_fifty_dev_three_models_and_same_context_are_required(self):
        value = plan()
        questions = [{"qid": f"nr-{i:03d}"} for i in range(1, 51)]
        with patch.object(run, "read_dev", return_value=(questions, {})):
            run.validate_plan(value)
            for mutate in [
                lambda p: p["jobs"][0].update(qid="nr-999"),
                lambda p: p["jobs"][0].update(split="test"),
                lambda p: p["jobs"][0]["generator_input"].update(system="different"),
                lambda p: p["arms"]["qwen36"].update(model="other"),
                lambda p: p.update(budget_usd="5.00"),
                lambda p: p.update(maximum_calls=149),
            ]:
                broken = copy.deepcopy(value)
                mutate(broken)
                with self.assertRaises(run.ProtocolError):
                    run.validate_plan(broken)

    def test_single_known_model_baseline_is_supported_without_extra_jobs(self):
        value = plan()
        value["arms"] = {"qwen36": value["arms"]["qwen36"]}
        value["jobs"] = [j for j in value["jobs"] if j["arm"] == "qwen36"]
        value.update(rows=50, maximum_calls=50)
        questions = [{"qid": f"nr-{i:03d}"} for i in range(1, 51)]
        with patch.object(run, "read_dev", return_value=(questions, {})):
            run.validate_plan(value)

    def test_pricing_requires_exact_models_provider_and_finite_nonnegative_caps(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pricing.json"
            value = {
                "checked_at_utc": "2026-12-06T00:00:00+00:00",
                "models": {
                    model: {
                        "provider": run.PROVIDER,
                        "prompt_per_million_usd": "0.2",
                        "completion_per_million_usd": "2",
                        "request_usd": "0",
                    }
                    for model in run.MODELS.values()
                },
            }
            run.write(path, value)
            self.assertEqual(len(run.read_pricing(path)), 3)
            for field, invalid in [
                ("provider", "fallback"),
                ("prompt_per_million_usd", "NaN"),
                ("completion_per_million_usd", "-1"),
            ]:
                bad = copy.deepcopy(value)
                bad["models"][next(iter(run.MODELS.values()))][field] = invalid
                run.write(path, bad)
                with self.assertRaises(run.ProtocolError):
                    run.read_pricing(path)

    def test_one_shared_budget_across_models_and_unknown_reservations(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            budget = run.Budget(root, "sha", "0.01", 2)
            first = {"plan_sha256": "sha", "generation": {}}
            budget.reserve(first, root / "records/qwen36/nr-001.json", Decimal(".006"))
            second = {"plan_sha256": "sha", "generation": {}}
            with self.assertRaises(run.ProtocolError):
                budget.reserve(second, root / "records/gemma4/nr-001.json", Decimal(".006"))
            self.assertEqual(first["state"], "reserved")
            self.assertEqual(first["generation"]["charged_upper_bound_usd"], "0.006")
            first["generation"]["charged_upper_bound_usd"] = "0.001"
            run.write(root / "records/qwen36/nr-001.json", first)
            budget.reserve(second, root / "records/gemma4/nr-001.json", Decimal(".006"))
            with self.assertRaises(run.ProtocolError):
                budget.reserve(
                    {"plan_sha256": "sha", "generation": {}},
                    root / "records/qwen38/nr-001.json",
                    Decimal(".001"),
                )

    def test_mock_http_has_pinned_body_reservation_before_send_and_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "records/qwen38/nr-001.json"
            record = {"plan_sha256": "sha", "generation": {}}
            calls = []

            def respond(request):
                persisted = run.read_json(target)
                self.assertEqual(persisted["state"], "reserved")
                body = json.loads(request.content)
                calls.append(body)
                self.assertEqual(body["model"], run.MODELS["qwen38"])
                self.assertEqual(
                    body["provider"],
                    {"only": [run.PROVIDER], "allow_fallbacks": False, "max_price": CAP},
                )
                self.assertEqual(body["temperature"], 0)
                self.assertEqual(body["reasoning"], {"enabled": False})
                return httpx.Response(
                    200,
                    json={
                        "model": run.MODELS["qwen38"],
                        "provider": "DeepInfra",
                        "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 2, "cost": 0.00001},
                    },
                )

            client = run.CapturingClient(
                {"model": run.MODELS["qwen38"], "price_cap": CAP},
                job("qwen38"),
                record,
                target,
                run.Budget(root, "sha", "1", 150),
                transport=httpx.MockTransport(respond),
            )
            with patch.dict(
                os.environ,
                {
                    "OPENROUTER_API_KEY": "synthetic",
                    "NEWS_RAG_API_KEY": "synthetic",
                    "NEWS_RAG_PROVIDER": run.PROVIDER,
                    "NEWS_RAG_BASE_URL": "https://openrouter.ai/api/v1",
                },
            ):
                raw, _ = client.complete(**INPUT, timeout=60)
            self.assertEqual(raw, "{}")
            self.assertEqual(len(calls), 1)
            receipt = run.read_json(target)["generation"]
            self.assertEqual(receipt["charged_upper_bound_usd"], "0.00001")
            self.assertIn("http_latency_ms", receipt)
            self.assertIn("http_response", receipt)

    def test_timeout_keeps_reservation_receipt_and_is_not_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "records/qwen36/nr-001.json"
            record = {"plan_sha256": "sha", "generation": {}}
            calls = []

            def fail(request):
                calls.append(request)
                raise httpx.ReadTimeout("synthetic timeout", request=request)

            client = run.CapturingClient(
                {"model": run.MODELS["qwen36"], "price_cap": CAP},
                job(),
                record,
                target,
                run.Budget(root, "sha", "1", 150),
                transport=httpx.MockTransport(fail),
            )
            with (
                patch.dict(
                    os.environ,
                    {
                        "OPENROUTER_API_KEY": "synthetic",
                        "NEWS_RAG_API_KEY": "synthetic",
                        "NEWS_RAG_PROVIDER": run.PROVIDER,
                        "NEWS_RAG_BASE_URL": "https://openrouter.ai/api/v1",
                    },
                ),
                self.assertRaises(run.LLMError),
            ):
                client.complete(**INPUT, timeout=60)
            receipt = run.read_json(target)
            self.assertEqual(len(calls), 1)
            self.assertEqual(
                receipt["generation"]["charged_upper_bound_usd"],
                receipt["generation"]["reserved_cost_usd"],
            )
            self.assertIn("http_latency_ms", receipt["generation"])
            self.assertTrue(run.resume_done(target, "sha"))
            self.assertEqual(run.read_json(target)["error"]["type"], "UnknownOutcome")

    def test_overbilling_is_saved_and_stops_before_another_job(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "records/qwen36/nr-001.json"
            bad = {
                "budget_violation": "Billed cost exceeded reservation",
                "actual_cost_usd": "2",
                "charged_upper_bound_usd": "2",
            }

            def billed_then_invalid(client, **kwargs):
                client.record["generation"].update(bad)
                return "not json", {}

            with (
                patch.object(run.CapturingClient, "complete", new=billed_then_invalid),
                self.assertRaises(run.ProtocolError),
            ):
                run.run_job(plan(), "sha", job(), root, run.Budget(root, "sha", "4.95", 150))
            saved = run.read_json(target)
            self.assertEqual(saved["state"], "done")
            self.assertEqual(saved["generation"]["actual_cost_usd"], "2")
            self.assertIsNotNone(saved["error"])

    def test_prompt_mismatch_fails_before_reservation_or_http(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            budget = run.Budget(root, "sha", "1", 150)
            with patch.object(budget, "reserve") as reserve:
                client = run.CapturingClient(
                    {"model": run.MODELS["qwen36"], "price_cap": CAP},
                    job(),
                    {"generation": {}},
                    root / "receipt.json",
                    budget,
                )
                with self.assertRaises(run.ProtocolError):
                    client.complete("Changed", INPUT["payload"], 60)
                with self.assertRaises(run.ProtocolError):
                    client.complete(
                        INPUT["system"], dict(reversed(list(INPUT["payload"].items()))), 60
                    )
                reserve.assert_not_called()

    def test_unknown_billing_is_never_retried_on_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "records/qwen36/nr-001.json"
            run.write(
                target,
                {
                    "state": "reserved",
                    "plan_sha256": "sha",
                    "generation": {"reserved_cost_usd": "0.01", "charged_upper_bound_usd": "0.01"},
                },
            )
            with patch.object(run, "CapturingClient") as client:
                run.run_job(plan(), "sha", job(), root, None)
                client.assert_not_called()
            saved = run.read_json(target)
            self.assertEqual(saved["state"], "done")
            self.assertEqual(saved["error"]["type"], "UnknownOutcome")
            self.assertEqual(saved["generation"]["charged_upper_bound_usd"], "0.01")

    def test_invalid_answer_is_recorded_and_local_policy_never_calls_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(run.CapturingClient, "complete", return_value=("not json", {})):
                run.run_job(plan(), "sha", job(), root, None)
            saved = run.read_json(root / "records/qwen36/nr-001.json")
            self.assertEqual(saved["state"], "done")
            self.assertIsNotNone(saved["error"])
            self.assertIsNone(saved["response"])
            local = job("gemma4")
            local.update(
                requires_api=False,
                generator_input=None,
                local_response={"status": "insufficient_evidence"},
                local_trace={},
            )
            with patch.object(run, "CapturingClient") as client:
                run.run_job(plan(), "sha", local, root, None)
                client.assert_not_called()
            self.assertIsNone(run.read_json(root / "records/gemma4/nr-001.json")["error"])

    def test_previous_billing_violation_blocks_resume_before_credentials(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            value = {"paths": {}, "sha256": {}}
            run.write(root / "plan.json", value)
            plan_sha = run.sha(root / "plan.json")
            run.write(
                root / "records/qwen36/nr-001.json",
                {
                    "plan_sha256": plan_sha,
                    "generation": {"budget_violation": "Billed cost exceeded reservation"},
                },
            )
            args = SimpleNamespace(output=root, approved_plan_sha256=plan_sha, dotenv=None)
            with patch.object(run, "validate_plan"), patch.object(run.llm, "load_settings") as load:
                with self.assertRaises(run.ProtocolError):
                    run.execute(args)
                load.assert_not_called()

    def test_unapproved_or_modified_plan_cannot_load_credentials(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run.write(
                root / "plan.json",
                {"paths": {"x": str(root / "missing")}, "sha256": {"x": "not the hash"}},
            )
            args = SimpleNamespace(output=root, approved_plan_sha256="wrong", dotenv=None)
            with patch.object(run.llm, "load_settings") as load:
                with self.assertRaises(run.ProtocolError):
                    run.execute(args)
                load.assert_not_called()
            args.approved_plan_sha256 = run.sha(root / "plan.json")
            with patch.object(run.llm, "load_settings") as load:
                with self.assertRaises(FileNotFoundError):
                    run.execute(args)
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
