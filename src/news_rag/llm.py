"""Bounded OpenAI-compatible chat client, using OpenRouter by default."""

import json
import math
import os
import ssl
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter
from typing import Literal
from urllib.parse import urlsplit

import httpx
import truststore
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_MODEL = "qwen/qwen3.8-27b"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_URL = DEFAULT_BASE_URL + "/chat/completions"
MAX_OUTPUT_TOKENS = 1024


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=1500)
    # The per-request limit is the actual context. validate_answer checks IDs and uniqueness.
    evidence_ids: list[str] = Field(min_length=1, max_length=20)


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    status: Literal["answered", "needs_clarification", "insufficient_evidence"]
    claims: list[Claim] = Field(max_length=12)
    message: str | None = Field(max_length=1000)


class LLMError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def load_settings() -> None:
    path = Path(os.getenv("NEWS_RAG_DOTENV", ".env")).expanduser()
    load_dotenv(dotenv_path=path, override=False, interpolate=False)


def completion_url() -> str:
    base = os.getenv("NEWS_RAG_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    try:
        parts = urlsplit(base)
        port = parts.port
    except ValueError:
        raise LLMError(503, "Некорректный NEWS_RAG_BASE_URL.") from None
    if port and base == f"http://127.0.0.1:{port}/v1":
        return base + "/chat/completions"
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise LLMError(503, "NEWS_RAG_BASE_URL требует HTTPS или http://127.0.0.1:порт/v1.")
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def api_key(url):
    if url.startswith("http:"):
        return ""
    token = os.getenv("NEWS_RAG_API_KEY", "").strip()
    if not token and urlsplit(url).hostname == "openrouter.ai":
        token = os.getenv("OPENROUTER_API_KEY", "").strip()
    return token


class ChatClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        transport: httpx.BaseTransport | None = None,
        max_price: dict | None = None,
    ):
        self.model = model
        self._transport = transport
        self._pool: httpx.Client | None = None
        self.max_price = max_price

    def _settings(self):
        url = completion_url()
        token = api_key(url)
        provider = os.getenv("NEWS_RAG_PROVIDER", "deepinfra/fp8").strip()
        if not self.model.strip():
            raise LLMError(503, "Задайте NEWS_RAG_MODEL.")
        if not url.startswith("http:") and not token:
            raise LLMError(503, "Задайте OPENROUTER_API_KEY или NEWS_RAG_API_KEY.")
        if urlsplit(url).hostname == "openrouter.ai" and not provider:
            raise LLMError(503, "Задайте NEWS_RAG_PROVIDER для фиксации endpoint OpenRouter.")
        return url, token, provider

    @property
    def ready(self) -> bool:
        try:
            self._settings()
        except LLMError:
            return False
        return True

    def _client(self, local: bool) -> httpx.Client:
        verify = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        if not local:
            try:
                verify = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                if bundle := os.getenv("SSL_CERT_FILE"):
                    verify.load_verify_locations(cafile=Path(bundle).expanduser())
            except OSError:
                raise LLMError(503, "Не удалось загрузить доверенные сертификаты.") from None

        # Upstream cookies must not be shared between analysts.
        def strip_cookies(request):
            request.headers.pop("Cookie", None)

        return httpx.Client(
            verify=verify,
            trust_env=not local,
            follow_redirects=False,
            transport=self._transport,
            event_hooks={"request": [strip_cookies]},
        )

    @contextmanager
    def openrouter_pool(self):
        """Share a thread-safe client only during the API lifespan."""
        if not self.ready or completion_url() != OPENROUTER_URL:
            yield
            return
        with self._client(local=False) as client:
            self._pool = client
            try:
                yield
            finally:
                self._pool = None

    def complete(self, system: str, payload: dict, timeout: float) -> tuple[str, dict]:
        url, token, provider = self._settings()
        local = url.startswith("http:")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Таймаут LLM должен быть конечным положительным числом.")
        request = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "max_tokens": MAX_OUTPUT_TOKENS,
            "temperature": 0,
        }
        if local:
            # llama.cpp constrains decoding to IDs actually present in this request.
            schema = Draft.model_json_schema()
            schema["properties"]["claims"]["maxItems"] = 1
            ids = schema["$defs"]["Claim"]["properties"]["evidence_ids"]
            ids["maxItems"] = 2
            ids["items"]["enum"] = [row["evidence_id"] for row in payload["evidence"]]
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema},
            }
            provider = "llama.cpp"
        elif urlsplit(url).hostname == "openrouter.ai":
            request["reasoning"] = {"enabled": False}
            request["provider"] = {"allow_fallbacks": False, "only": [provider]}
            if self.max_price is not None:
                request["provider"]["max_price"] = self.max_price

        started = perf_counter()
        pool = self._pool if url == OPENROUTER_URL else None
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            with nullcontext(pool) if pool is not None else self._client(local) as client:
                response = client.post(url, json=request, headers=headers, timeout=timeout)
        except httpx.TimeoutException:
            raise LLMError(504, "LLM не ответила за отведённое время.") from None
        except (httpx.RequestError, UnicodeError):
            raise LLMError(503, "Не удалось выполнить запрос к LLM.") from None
        if not response.is_success:
            raise LLMError(503, f"LLM API вернул HTTP {response.status_code}.")
        try:
            result = response.json()
            choice = result["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise LLMError(503, "LLM не завершила генерацию ответа.")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise LLMError(503, "LLM API вернул некорректный ответ.") from None
        return content, {
            "requested_model": self.model,
            "response_model": result.get("model"),
            "provider": result.get("provider") or provider or None,
            "base_url": url.rsplit("/chat/completions", 1)[0],
            "usage": result.get("usage"),
            "latency_ms": round((perf_counter() - started) * 1000, 1),
            "request_id": response.headers.get("x-request-id") or result.get("id"),
        }
