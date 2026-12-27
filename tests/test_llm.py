import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from news_rag.api import create_app
from news_rag.llm import DEFAULT_MODEL, ChatClient, LLMError, load_settings


class LLMClientTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-only"}, clear=True))

    def test_api_shares_openrouter_client_and_preserves_each_timeout(self):
        overlap = Barrier(2, timeout=5)

        def respond(request):
            self.assertNotIn("cookie", request.headers)
            timeout = json.loads(request.content)["messages"][0]["content"]
            self.assertEqual(request.extensions["timeout"]["read"], float(timeout))
            if timeout != "1":
                overlap.wait()
            choice = {"finish_reason": "stop", "message": {"content": "ok"}}
            return httpx.Response(
                200, headers={"set-cookie": "upstream=1; Path=/"}, json={"choices": [choice]}
            )

        transport = httpx.MockTransport(respond)
        client = ChatClient(transport=transport)
        app = create_app(SimpleNamespace(generator=client, warmup=lambda: None))
        with patch.object(transport, "close") as close:
            with TestClient(app), ThreadPoolExecutor(2) as workers:
                client.complete("1", {}, 1)
                replies = list(workers.map(lambda t: client.complete(str(t), {}, t)[0], (2, 3)))
                self.assertEqual(replies, ["ok", "ok"])
                close.assert_not_called()
            close.assert_called_once_with()
            client.complete("1", {}, 1)
            self.assertEqual(close.call_count, 2)

    def test_chat_request_and_trace(self):
        payload = {"question": "Вопрос", "evidence": [{"id": "s1", "text": "Синтетика."}]}

        def respond(request):
            self.assertEqual(request.url, "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer test-only")
            body = json.loads(request.content)
            self.assertEqual(body["model"], DEFAULT_MODEL)
            self.assertEqual(
                body["provider"],
                {"only": ["deepinfra/fp8"], "allow_fallbacks": False, "max_price": cap},
            )
            self.assertEqual(body["reasoning"], {"enabled": False})
            self.assertEqual(body["messages"][0], {"role": "system", "content": "Системный промпт"})
            self.assertEqual(json.loads(body["messages"][1]["content"]), payload)
            return httpx.Response(
                200,
                headers={"x-request-id": "synthetic-request"},
                json={
                    "model": "synthetic-response-model",
                    "usage": {"total_tokens": 64},
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
                },
            )

        cap = {"prompt": 0.15, "completion": 1.875, "request": 0}
        client = ChatClient(transport=httpx.MockTransport(respond), max_price=cap)
        content, trace = client.complete("Системный промпт", payload, timeout=1)
        self.assertEqual(json.loads(content), {"ok": True})
        self.assertEqual(trace["requested_model"], DEFAULT_MODEL)
        self.assertEqual(trace["response_model"], "synthetic-response-model")
        self.assertEqual(trace["usage"], {"total_tokens": 64})
        self.assertEqual(trace["request_id"], "synthetic-request")

    def test_local_generation_constrains_citations_without_sending_any_credentials(self):
        def respond(request):
            self.assertEqual(str(request.url), "http://127.0.0.1:18081/v1/chat/completions")
            self.assertNotIn("Authorization", request.headers)
            body = json.loads(request.content)
            self.assertNotIn("provider", body)
            schema = body["response_format"]["json_schema"]["schema"]
            ids = schema["$defs"]["Claim"]["properties"]["evidence_ids"]
            self.assertEqual(ids["items"]["enum"], ["c123"])
            self.assertEqual(ids["maxItems"], 2)
            self.assertEqual(schema["properties"]["claims"]["maxItems"], 1)
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                },
            )

        client = ChatClient(transport=httpx.MockTransport(respond))
        with patch.dict(
            os.environ,
            {
                "NEWS_RAG_BASE_URL": "http://127.0.0.1:18081/v1",
                "NEWS_RAG_API_KEY": "private",
            },
        ):
            self.assertTrue(client.ready)
            reply, meta = client.complete("Промпт", {"evidence": [{"evidence_id": "c123"}]}, 1)
            self.assertEqual((reply, meta["provider"]), ("ok", "llama.cpp"))
        for base in ("http://127.0.0.1:80@other.host/v1", "http://127.0.0.1:99999/v1"):
            with patch.dict(os.environ, {"NEWS_RAG_BASE_URL": base}):
                self.assertFalse(client.ready)

    def test_rejects_insecure_url_before_sending_key(self):
        def unexpected(_):
            self.fail("request must not leave the approved endpoints")

        client = ChatClient(transport=httpx.MockTransport(unexpected))
        with (
            patch.dict(os.environ, {"NEWS_RAG_BASE_URL": "http://example.com/v1"}),
            self.assertRaises(LLMError) as raised,
        ):
            client.complete("Промпт", {}, timeout=1)
        self.assertEqual(raised.exception.status_code, 503)

    def test_invalid_upstream_responses_do_not_leak_body_or_follow_redirects(self):
        def respond(request, response):
            self.assertEqual(request.url.host, "openrouter.ai")
            return response

        for response in (
            httpx.Response(401, text="hidden-body"),
            httpx.Response(429, text="hidden-body"),
            httpx.Response(307, headers={"location": "https://example.com"}, text="hidden-body"),
            httpx.Response(200, text="hidden-body"),
            httpx.Response(200, json={"choices": [{"finish_reason": "length"}]}),
        ):
            with self.subTest(status=response.status_code), self.assertRaises(LLMError) as raised:
                client = ChatClient(
                    transport=httpx.MockTransport(lambda req, res=response: respond(req, res))
                )
                client.complete("Промпт", {}, timeout=1)
            self.assertEqual(raised.exception.status_code, 503)
            self.assertNotIn("hidden-body", str(raised.exception))

    def test_timeout_is_distinct_from_invalid_response(self):
        def time_out(request):
            raise httpx.ReadTimeout("hidden-body", request=request)

        with self.assertRaises(LLMError) as raised:
            ChatClient(transport=httpx.MockTransport(time_out)).complete("Промпт", {}, timeout=1)
        self.assertEqual(raised.exception.status_code, 504)
        self.assertNotIn("hidden-body", str(raised.exception))

    def test_public_compatible_api_has_no_openrouter_specific_fields(self):
        def respond(request):
            self.assertEqual(str(request.url), "https://example.org/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer alternate-test-key")
            body = json.loads(request.content)
            self.assertNotIn("provider", body)
            self.assertNotIn("reasoning", body)
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                },
            )

        with patch.dict(
            os.environ,
            {
                "NEWS_RAG_BASE_URL": "https://example.org/v1",
                "NEWS_RAG_API_KEY": "alternate-test-key",
            },
        ):
            self.assertEqual(
                ChatClient(transport=httpx.MockTransport(respond)).complete("test", {}, 1)[0], "ok"
            )

    def test_dotenv_is_project_local_and_provider_must_be_pinned(self):
        from pathlib import Path

        with patch("news_rag.llm.load_dotenv") as load:
            load_settings()
            load.assert_called_once_with(
                dotenv_path=Path(".env"), override=False, interpolate=False
            )
        with patch.dict(os.environ, {"NEWS_RAG_PROVIDER": " "}):
            self.assertFalse(ChatClient().ready)
            with self.assertRaises(LLMError):
                ChatClient().complete("test", {}, 1)

    def test_incomplete_settings_fail_before_generation(self):
        for model, base in (
            (" ", "https://openrouter.ai/api/v1"),
            (DEFAULT_MODEL, "https://openrouter.ai:99999/api/v1"),
            (DEFAULT_MODEL, "https://[broken/v1"),
        ):
            with self.subTest(base=base), patch.dict(os.environ, {"NEWS_RAG_BASE_URL": base}):
                client = ChatClient(model, transport=httpx.MockTransport(lambda _: self.fail()))
                self.assertFalse(client.ready)
                with self.assertRaises(LLMError) as error:
                    client.complete("test", {}, 1)
                self.assertEqual(error.exception.status_code, 503)

    def test_openrouter_key_is_not_sent_to_a_different_api(self):
        def unexpected(request):
            self.fail("No request should be sent without a key for the configured API")

        with patch.dict(os.environ, {"NEWS_RAG_BASE_URL": "https://example.org/v1"}):
            client = ChatClient(transport=httpx.MockTransport(unexpected))
            self.assertFalse(client.ready)
            with self.assertRaises(LLMError):
                client.complete("test", {}, 1)
