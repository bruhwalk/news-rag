import json
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

import httpx

from scripts import benchmark_api as bench


def response(status="answered", generated="1", snapshot="s1", code=200):
    return httpx.Response(
        code,
        headers={"X-Generation-Attempted": generated, "X-Request-ID": "req"},
        json={
            "status": status,
            "snapshot_id": snapshot,
            "answer": "private text",
            "request_id": "req",
        },
    )


class BenchmarkTests(unittest.TestCase):
    def client(self, handler):
        return self.enterContext(
            httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
        )

    def test_errors_and_early_refusals_are_not_dropped(self):
        replies = iter(
            [
                response(),
                response("insufficient_evidence", "0"),
                response("insufficient_evidence"),
                response("needs_clarification", "0"),
                response(code=504),
                httpx.Response(200, text="private text"),
            ]
        )

        def handler(request):
            reply = next(replies, None)
            if reply is None:
                raise httpx.ReadTimeout("private text")
            return reply

        client = self.client(handler)
        with patch.object(
            bench,
            "perf_counter",
            side_effect=[0, 0, 1, 1, 3, 3, 6, 6, 10, 10, 15, 15, 35, 35, 56, 56],
        ):
            result = bench.run(client, [{}] * 7, 1, "s1")
        self.assertTrue(result["valid"])
        self.assertEqual((result["n"], result["rps"]), (7, 0.125))
        self.assertEqual((result["p50_s"], result["p95_s"]), (4, 21))
        self.assertEqual((result["max_s"], result["over_20s"]), (21, 1))
        self.assertEqual((result["errors"], result["timeouts"]), (3, 2))
        self.assertEqual(result["generation_unknown"], 2)
        self.assertEqual(result["generation_attempts"], 3)
        self.assertEqual(result["generated_responses"], 2)
        self.assertEqual(result["status_counts"]["insufficient_evidence"], 2)
        self.assertNotIn("private text", json.dumps(result))

    def test_rejects_200_with_invalid_answer_or_request_id(self):
        for answer, header, body in [
            (" ", "req", "req"),
            (None, "req", "req"),
            ("ok", "req", "other"),
            ("ok", " ", " "),
            ("ok", None, None),
        ]:
            with self.subTest(answer=answer, header=header, body=body):
                headers = {"X-Generation-Attempted": "1"}
                if header is not None:
                    headers["X-Request-ID"] = header
                data = {
                    "status": "answered",
                    "snapshot_id": "s1",
                    "request_id": body,
                    "answer": answer,
                }
                reply = httpx.Response(200, headers=headers, json=data)
                client = self.client(lambda request, reply=reply: reply)
                self.assertEqual(bench.measure(client, (1, {}))["status"], "invalid_response")

    def test_invalid_without_generation_or_with_snapshot_change(self):
        for reply in [response("insufficient_evidence", "0"), response(snapshot="s2")]:
            client = self.client(lambda request, reply=reply: reply)
            self.assertFalse(bench.run(client, [{}], 1, "s1")["valid"])

    def test_warmup_excluded_and_clients_actually_overlap(self):
        barrier = Barrier(2, timeout=5)
        posts = []

        def handler(request):
            if request.url.path == "/health":
                return httpx.Response(200, json={"ready": True})
            posts.append(request.content)
            if len(posts) > 1:
                barrier.wait()
            return response()

        client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
        root = Path(self.enterContext(TemporaryDirectory()))
        questions, output = root / "input.jsonl", root / "report.json"
        raw = b'{"question":"private text","as_of":"2026-01-01T10:00:00Z"}\n' * 2
        questions.write_bytes(raw)
        argv = ["bench", str(questions), "--output", str(output), "--clients", "2"]
        with (
            patch.object(sys, "argv", argv),
            patch.object(httpx, "Client", return_value=client),
            patch("builtins.print"),
        ):
            bench.main()
        report = json.loads(output.read_text())
        self.assertEqual(len(posts), 3)
        self.assertEqual(report["questions_sha256"], sha256(raw).hexdigest())
        self.assertEqual(report["runs"][0]["n"], 2)
        self.assertEqual(report["runs"][0]["errors"], 0)
        self.assertNotIn("private text", output.read_text())
