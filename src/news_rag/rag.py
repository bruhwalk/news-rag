"""Shared answer pipeline for the CLI, API and research runs."""

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    model_validator,
)

from .llm import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    MAX_OUTPUT_TOKENS,
    ChatClient,
    Draft,
    LLMError,
    load_settings,
)
from .retrieval import (
    AVAILABILITY_POLICY,
    EMBEDDERS,
    INDEX,
    check_vectors,
    corpus_coverage,
    eligible_hits,
    file_signature,
    needs_frozen_rebuild,
    open_index,
    search,
    snapshot,
    source_coverage,
    time_filter,
)

LOGGER = logging.getLogger(__name__)
LATEST = re.compile(
    r"\b(?:сегодня|вчера|сейчас|актуальн\w*|свеж\w*|последн\w* (?:новост\w*|данн\w*|сводк\w*))\b",
    re.IGNORECASE,
)
LAST_DAY = re.compile(
    r"\b(?:за|последние|минувшие|прошедшие)\s+(?:сутки|24\s*(?:часа|ч))\b(?!\s+до\b)", re.I
)
CURRENT_FX_QUOTE = re.compile(
    r"(?:какой (?:сейчас )?курс (?:доллара|евро|юаня)(?: к рублю)?"
    r"|сколько (?:сейчас )?стоит (?:доллар|евро|юань))"
    r"(?: (?:сейчас|сегодня))?[?!.]*",
    re.IGNORECASE,
)
KNOWLEDGE_DATE = re.compile(r"\b(?:было известно|знали|была известна)\b.*\b(?:на|к|до)\b", re.I)
HISTORICAL_PERIOD = re.compile(
    r"\b20\d{2}\b|\b(?:в прошлом|год назад|месяц назад|раньше|тогда)\b|"
    r"\b(?:в|за|на|к|до)\s+(?:январ\w*|феврал\w*|март\w*|апрел\w*|ма[ейя]|"
    r"июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)\b",
    re.I,
)
LINK = re.compile(r"(?:\b(?:https?://|www\.|t\.me/)|\]\()", re.I)
CHANNEL = re.compile(r"(?<![\w@])@([a-zA-Z][a-zA-Z0-9_]{0,31})\b")
CONTACT = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-zА-Яа-я]{2,}|"
    r"(?<!\w)\+\d{1,3}[ \t-]*(?:\(\d{2,4}\)|\d{2,4})(?:[ \t-]*\d){6,10}(?!\d)",
    re.I,
)
RERANKERS = {
    "qwen3-0.6b": ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473"),
    "bge-m3": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
}
MAX_LAG = timedelta(hours=24)
RECENT_WINDOW = timedelta(days=30)


def check_utc_range(value: datetime) -> datetime:
    try:
        value.astimezone(UTC)
    except OverflowError:
        raise ValueError("Дата выходит за допустимые границы при переводе в UTC.") from None
    return value


Timestamp = Annotated[AwareDatetime, AfterValidator(check_utc_range)]


class Period(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: Timestamp = Field(alias="from")
    end: Timestamp = Field(alias="to")
    kind: Literal["publication", "event"]

    @model_validator(mode="after")
    def check_order(self):
        if self.end <= self.start:
            raise ValueError("Конец периода должен быть позже начала.")
        return self


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)
    as_of: Timestamp | None = None
    period: Period | None = None

    @model_validator(mode="after")
    def check_cutoff(self):
        if self.as_of and self.as_of > datetime.now(UTC):
            raise ValueError("as_of не может быть в будущем.")
        return self


class Ask(AskRequest):
    freshness: StrictBool | Literal["auto", "latest", "off"] = True


class RAGError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def unique_keys(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return data


def validate_answer(raw, context):
    draft = Draft.model_validate(json.loads(raw, object_pairs_hook=unique_keys))
    claims = [item.model_dump() for item in draft.claims]
    if draft.status == "answered":
        if not claims or draft.message is not None:
            raise ValueError("Missing claims")
        cited = {key for item in claims for key in item["evidence_ids"]}
        if not cited <= context.keys():
            raise ValueError("Unknown evidence")
        if any(len(set(item["evidence_ids"])) != len(item["evidence_ids"]) for item in claims):
            raise ValueError("Duplicate evidence")
        answer = "\n".join(item["text"] for item in claims)
        sources = [item for key, item in context.items() if key in cited]
    else:
        if claims or not draft.message:
            raise ValueError("Missing explanation")
        answer = (
            "В найденных источниках недостаточно данных для ответа."
            if draft.status == "insufficient_evidence"
            else draft.message
        )
        sources = []
    if LINK.search(answer):
        raise ValueError("Model produced a link")
    return {"status": draft.status, "answer": answer, "claims": claims, "sources": sources}


def select_context(candidates, limit, chars, *, fixed=False):
    selected, counts, seen = {}, Counter(), set()
    for hit in candidates:
        text = CONTACT.sub("[контакт скрыт]", hit["text"])
        normalized = " ".join(text.split()).casefold()
        if not fixed and (normalized in seen or counts[hit["id"]] >= 2):
            continue
        # Never slice an excerpt mid-claim to fit the budget.
        if len(text) > chars or len(selected) >= limit:
            if fixed:
                raise ValueError("Фиксированный контекст превышает заданный бюджет.")
            continue
        key = f"c{hit['chunk_id']}"
        selected[key] = {
            **{
                k: hit.get(k)
                for k in (
                    "id",
                    "chunk_id",
                    "version_id",
                    "url",
                    "source",
                    "published_at",
                    "observed_at",
                    "edited_at",
                    "forwarded_at",
                    "start",
                    "end",
                )
            },
            "evidence_id": key,
            "text": text,
        }
        chars -= len(text)
        counts[hit["id"]] += 1
        seen.add(normalized)
    return selected


def freshness_order(hits, as_of):
    def score(pair):
        rank, hit = pair
        published = hit["published_at"]
        if not published:
            return 1 / (60 + rank)
        dates = [datetime.fromisoformat(published)]
        if hit.get("forwarded_at"):
            dates.append(datetime.fromisoformat(hit["forwarded_at"]))
        days = max(0, (as_of - min(dates)).total_seconds() / 86400)
        return 1 / (60 + rank) + 0.10 / 61 * 2 ** (-days / 7)

    return [hit for _, hit in sorted(enumerate(hits, 1), key=score, reverse=True)]


@lru_cache(maxsize=2)
def cross_encoder(name="qwen3-0.6b"):
    from sentence_transformers import CrossEncoder

    model, revision = RERANKERS[name]
    model_kwargs = {"use_safetensors": True}
    if name == "qwen3-0.6b":
        # Padded causal SDPA can produce NaN on MPS; keep one stable scoring path.
        model_kwargs.update(dtype="float32", attn_implementation="eager")
    options = {
        "revision": revision,
        "trust_remote_code": False,
        "model_kwargs": model_kwargs,
    }
    try:
        return CrossEncoder(model, local_files_only=True, **options)
    except OSError:
        return CrossEncoder(model, **options)


_rerank_lock = Lock()


def rerank(question, hits, name):
    model = cross_encoder(name)
    options = {}
    if name == "bge-m3" and str(model.device).startswith("mps"):
        # Bound peak memory and the number of sequence lengths compiled by Metal.
        options = {"batch_size": 8, "processing_kwargs": {"text": {"pad_to_multiple_of": 64}}}
    # The cached cross-encoder shares a mutable tokenizer and one device.
    with _rerank_lock:
        scores = model.predict(
            [(question, hit["text"]) for hit in hits], show_progress_bar=False, **options
        )
    try:
        scores = [float(score) for score in scores]
    except (TypeError, ValueError, OverflowError) as error:
        raise RuntimeError("Реранкер вернул некорректные оценки.") from error
    if len(scores) != len(hits) or not all(math.isfinite(score) for score in scores):
        raise RuntimeError("Реранкер вернул некорректные оценки.")
    ranked = sorted(zip(scores, hits, strict=True), key=lambda pair: -pair[0])
    return [hit for _, hit in ranked]


def rerank_bge(question, hits):
    return rerank(question, hits, "bge-m3")


def rerank_qwen(question, hits):
    return rerank(question, hits, "qwen3-0.6b")


class RAG:
    def __init__(
        self,
        index: Path,
        mode="bm25",
        embedder="bge-m3",
        model=DEFAULT_MODEL,
        timeout=30.0,
        *,
        reranker=None,
        generator=None,
        candidates=20,
        context_size=8,
        context_chars=17000,
        prompt: str | None = None,
        max_lag_hours=24,
        recent_window_days=30,
    ):
        if mode not in {"bm25", "dense", "hybrid"} or embedder not in EMBEDDERS:
            raise ValueError("Неизвестный режим поиска или эмбеддер.")
        if not (0 < timeout <= 300 and 0 < context_size <= candidates and context_chars > 0):
            raise ValueError("Некорректный бюджет RAG.")
        if not all(
            math.isfinite(value) and value > 0 for value in (max_lag_hours, recent_window_days)
        ):
            raise ValueError(
                "Окно актуальности и допустимое отставание должны быть положительными."
            )
        self.index, self.mode, self.embedder = index, mode, embedder
        self.generator = generator if generator is not None else ChatClient(model)
        self.max_lag = timedelta(hours=max_lag_hours)
        self.recent_window = timedelta(days=recent_window_days)
        self.model, self.timeout, self.reranker = model, timeout, reranker
        self.candidates, self.context_size, self.context_chars = (
            candidates,
            context_size,
            context_chars,
        )
        self.prompt = (
            files("news_rag").joinpath("prompts/answer.md").read_text(encoding="utf-8")
            if prompt is None
            else prompt
        )
        if not self.prompt.strip():
            raise ValueError("Промпт не может быть пустым.")
        self.prompt_sha256 = hashlib.sha256(self.prompt.encode()).hexdigest()
        self._archive_marks = (None, None)
        self._reader_lock = None
        self._reader = None
        self._reader_key = None

    @classmethod
    def from_env(cls, *, mode=None):
        load_settings()
        mode = mode or os.getenv("NEWS_RAG_RETRIEVAL", "hybrid")
        base_url = os.getenv("NEWS_RAG_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        pilot = mode == "hybrid" and base_url.removesuffix("/chat/completions") == DEFAULT_BASE_URL
        reranker = os.getenv("NEWS_RAG_RERANKER", "bge-m3" if pilot else "off")
        if reranker not in {"off", *RERANKERS}:
            raise ValueError("NEWS_RAG_RERANKER: используйте off, qwen3-0.6b или bge-m3.")
        local = base_url.startswith("http://127.0.0.1:")
        model = os.getenv("NEWS_RAG_MODEL", DEFAULT_MODEL)
        provider = os.getenv("NEWS_RAG_PROVIDER", "deepinfra/fp8").strip()
        cap = None
        if pilot and model == DEFAULT_MODEL and provider == "deepinfra/fp8":
            cap = {"prompt": 0.15, "completion": 1.875, "request": 0}
        return cls(
            Path(os.getenv("NEWS_RAG_INDEX", str(INDEX))),
            prompt=files("news_rag").joinpath("prompts/local.md").read_text(encoding="utf-8")
            if local
            else None,
            mode=mode,
            embedder=os.getenv("NEWS_RAG_EMBEDDER", "bge-m3"),
            model=model,
            generator=ChatClient(model, max_price=cap),
            timeout=float(os.getenv("NEWS_RAG_TIMEOUT", "30")),
            context_size=int(os.getenv("NEWS_RAG_CONTEXT_SIZE", "12" if pilot else "8")),
            reranker={"off": None, "bge-m3": rerank_bge, "qwen3-0.6b": rerank_qwen}[reranker],
            max_lag_hours=float(os.getenv("NEWS_RAG_MAX_LAG_HOURS", "24")),
            recent_window_days=float(os.getenv("NEWS_RAG_RECENT_WINDOW_DAYS", "30")),
        )

    def warmup(self):
        """Exercise the configured local inference path before serving HTTP requests."""
        started = monotonic()
        index = self.index.resolve()
        if not self.health()["index_ready"]:
            raise RuntimeError("Индекс не готов к прогреву.")
        probes = ["Экспорт зерна"]
        if self.mode == "hybrid" and self.reranker is rerank_bge:
            probes.append(
                "Как изменился объём импорта за первое полугодие по сравнению с прошлым годом?"
            )
        with self._read(index) as db:
            now = datetime.now(UTC)
            source_coverage(db, now)
            for probe in probes:
                hits = search(
                    db,
                    probe,
                    mode=self.mode,
                    top=self.candidates if self.reranker else 1,
                    index=index,
                    embedder=self.embedder,
                    as_of=now,
                )
                if self.mode != "bm25" and not hits:
                    raise RuntimeError("Не удалось прогреть векторный поиск на пустой выдаче.")
                if self.reranker is not None:
                    self.reranker(probe, hits or [{"text": probe}])
        LOGGER.info("rag_warmup_ms %.1f", 1000 * (monotonic() - started))

    def health(self):
        try:
            index = self.index.resolve()
            with self._read(index) as db:
                info = snapshot(db)
                index_ready = (
                    info["format"] == 2
                    and info.get("source_freshness") == 1
                    and info.get("availability_policy") == AVAILABILITY_POLICY
                    and not needs_frozen_rebuild(info)
                )
                if index_ready and self.mode != "bm25":
                    check_vectors(index, info, self.embedder)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError, ImportError):
            index_ready = False
        model_configured = bool(getattr(self.generator, "ready", True))
        return {
            "ready": index_ready and model_configured,
            "index_ready": index_ready,
            "model_configured": model_configured,
        }

    def ask(self, request, *, metrics=None):
        """Log technical fields only, including failures before or after generation."""
        started = monotonic()
        if metrics is None:
            metrics = {}
        metrics.update(status=500, model=self.model, generation_attempted=False)
        try:
            response, _ = self.run(request, _metrics=metrics)
            metrics["status"] = response["status"]
            return response
        except RAGError as error:
            metrics["status"] = error.status_code
            if error.__cause__:
                metrics["error_type"] = type(error.__cause__).__name__
            raise
        finally:
            metrics["latency_ms"] = round(1000 * (monotonic() - started))
            LOGGER.info("rag_result %s", json.dumps(metrics))

    def run(
        self, request, *, candidate_ids=None, context_ids=None, snapshot_id=None, _metrics=None
    ):
        """Offline runs can freeze candidates or the exact ordered context by chunk ID."""
        if candidate_ids is not None and context_ids is not None:
            raise ValueError("Зафиксируйте либо кандидатов, либо контекст.")
        start = monotonic()
        index = self.index.resolve()
        request_id = uuid4().hex
        metrics = {} if _metrics is None else _metrics
        metrics["request_id"] = request_id
        as_of = (request.as_of or datetime.now(UTC)).astimezone(UTC)
        current_quote = request.period is None and bool(
            CURRENT_FX_QUOTE.fullmatch(request.question)
        )
        last_day = request.period is None and bool(LAST_DAY.search(request.question))
        latest = request.freshness == "latest" or (
            request.freshness != "off"
            and request.period is None
            and (
                (request.as_of is None and not HISTORICAL_PERIOD.search(request.question))
                or current_quote
                or last_day
                or bool(LATEST.search(request.question))
            )
        )
        window = self.recent_window
        if latest and last_day:
            window = min(window, timedelta(days=1))
        trace = {
            "request_id": request_id,
            "request": request.model_dump(mode="json", by_alias=True),
            "as_of": as_of.isoformat(),
            "mode": self.mode,
            "embedder": self.embedder,
            "model": self.model,
            "prompt_sha256": self.prompt_sha256,
            "reranker": dict(zip(("model", "revision"), RERANKERS["qwen3-0.6b"], strict=True))
            if self.reranker is rerank_qwen
            else dict(zip(("model", "revision"), RERANKERS["bge-m3"], strict=True))
            if self.reranker is rerank_bge
            else (
                getattr(self.reranker, "__name__", type(self.reranker).__name__)
                if self.reranker
                else None
            ),
            "candidates_limit": self.candidates,
            "context_limit": self.context_size,
            "context_chars": self.context_chars,
            "generation_params": {"temperature": 0, "max_output_tokens": MAX_OUTPUT_TOKENS}
            if isinstance(self.generator, ChatClient)
            else None,
        }

        stage_start = start

        def checkpoint(stage):
            nonlocal stage_start
            now = monotonic()
            metrics[f"{stage}_ms"] = round((now - stage_start) * 1000, 1)
            stage_start = now

        def remaining():
            seconds = self.timeout - (monotonic() - start)
            if seconds <= 0:
                raise RAGError(504, "Истёк бюджет времени запроса.")
            return seconds

        def done(result):
            remaining()
            trace["latency_ms"] = round(1000 * (monotonic() - start))
            return {
                **result,
                "request_id": request_id,
                "snapshot_id": info["id"],
                "as_of": as_of.isoformat(),
                "freshness": freshness,
            }, trace

        def stop(status, message):
            return done({"status": status, "answer": message, "claims": [], "sources": []})

        with self._index(index) as db:
            metrics["index_acquire_ms"] = round((self.timeout - remaining()) * 1000, 1)
            info = snapshot(db)
            metrics["snapshot_id"] = info["id"]
            if snapshot_id is not None and info["id"] != snapshot_id:
                raise ValueError("ID индекса не совпадает со снимком эксперимента.")
            if info.get("format") != 2:
                raise RAGError(503, "Для ответа пересоберите индекс с поддержкой версий.")
            if info.get("availability_policy") != AVAILABILITY_POLICY:
                raise RAGError(
                    503,
                    "Пересоберите индекс с временной политикой first-version-by-publication-v2.",
                )
            if needs_frozen_rebuild(info):
                raise RAGError(503, "Пересоберите замороженный индекс для учёта удалений.")
            if info.get("source_freshness") != 1:
                raise RAGError(503, "Пересоберите индекс для контроля свежести по источникам.")
            if info.get("build_as_of") and as_of < datetime.fromisoformat(info["build_as_of"]):
                raise RAGError(422, "as_of раньше границы, на которую собран индекс.")
            # Archive questions often share a cutoff. Publish one immutable entry
            # atomically and decorate only request-local copies with freshness flags.
            key = (info["id"], as_of)
            previous, cached = self._archive_marks
            if request.as_of is None:
                marks = source_coverage(db, as_of)
            else:
                if key != previous:
                    cached = source_coverage(db, as_of)
                    self._archive_marks = (key, cached)
                marks = {source: row.copy() for source, row in cached.items()}
                metrics["marks_cache_hit"] = key == previous
            fresh_sources = []
            metrics["telegram_lag_s"] = {}
            for source, row in marks.items():
                observed = row["observed_at"]
                lag = as_of - datetime.fromisoformat(observed) if observed else None
                if row["corpus"] == "telegram":
                    metrics["telegram_lag_s"][source] = (
                        round(lag.total_seconds()) if lag is not None else None
                    )
                row["stale"] = lag is None or lag > self.max_lag
                row["recent_publications"] = bool(row["published_at"]) and (
                    as_of - datetime.fromisoformat(row["published_at"]) <= window
                )
                if not row["stale"] and row["recent_publications"]:
                    fresh_sources.append(source)
            stale = not fresh_sources
            freshness = {
                "mode": "latest" if latest else "archive",
                "sources": marks,
                "corpora": corpus_coverage(info["corpora"], marks),
                "excluded_sources": [source for source in marks if source not in fresh_sources]
                if latest
                else [],
                "stale": stale,
                "window_days": window.total_seconds() / 86400 if latest else None,
                "max_lag_hours": self.max_lag.total_seconds() / 3600,
                "limitations": [
                    "Первый сохранённый текст считается доступным с публикации, "
                    "но не раньше последней известной правки этой версии.",
                    "Время публикации Trade может быть известно только с точностью до дня.",
                ],
            }
            trace["snapshot"] = info
            sources = fresh_sources if latest else None
            handles = set(CHANNEL.findall(request.question.lower()))
            if handles and request.freshness is True:
                selected = set()
                predicate, params = time_filter(info, as_of, None, None, "telegram")
                for name in sorted(handles):
                    rows = db.execute(
                        "SELECT DISTINCT d.source FROM documents d WHERE lower(d.url) GLOB ? "
                        f"AND {predicate}",
                        (f"https://t.me/{name}/*", *params),
                    ).fetchall()
                    if len(rows) != 1:
                        return stop(
                            "needs_clarification",
                            f"Канал @{name} недоступен в этом срезе. "
                            "Искать по всем доступным источникам?",
                        )
                    selected.add(rows[0][0])
                if latest and not selected.issubset(fresh_sources):
                    return stop(
                        "insufficient_evidence", "Нет свежих данных по запрошенным каналам."
                    )
                sources = sorted(selected)
            if request.period and request.period.kind == "event":
                return stop(
                    "needs_clarification",
                    "Даты событий не размечены. Можно искать по периоду публикации?",
                )
            if request.as_of is None and KNOWLEDGE_DATE.search(request.question):
                return stop(
                    "needs_clarification", "Укажите точный момент знания в as_of с часовым поясом."
                )
            if latest and current_quote:
                return stop(
                    "insufficient_evidence",
                    "В новостном корпусе нет источника текущих котировок. "
                    "Для поиска опубликованного курса укажите дату.",
                )
            if latest and stale:
                return stop(
                    "insufficient_evidence", "Снимок устарел для ответа о последних новостях."
                )
            start_date = request.period.start if request.period else None
            end_date = request.period.end if request.period else None
            window_start = as_of - window if latest else None
            if window_start and (start_date is None or start_date < window_start):
                start_date = window_start
            if start_date and end_date and start_date >= end_date:
                return stop("insufficient_evidence", "Период не пересекается с окном свежести.")
            filters = dict(
                as_of=as_of,
                publication_from=start_date,
                publication_to=end_date,
                forwarded_from=window_start,
                sources=sources,
            )
            checkpoint("filter")
            remaining()
            fixed = candidate_ids if context_ids is None else context_ids
            if fixed is None:
                try:
                    hits = search(
                        db,
                        request.question,
                        mode=self.mode,
                        top=self.candidates,
                        index=index,
                        embedder=self.embedder,
                        **filters,
                    )
                except (ValueError, KeyError) as error:
                    raise RAGError(
                        503, "Конфигурация или артефакты поиска несовместимы."
                    ) from error
            else:
                if len(fixed) > self.candidates or len(set(fixed)) != len(fixed):
                    raise ValueError(
                        "Фиксированные ID должны быть уникальны и укладываться в бюджет."
                    )
                hits = eligible_hits(db, fixed, **filters)
                if [hit["chunk_id"] for hit in hits] != list(fixed):
                    raise ValueError(
                        "В фиксированном списке есть недопустимый для запроса фрагмент."
                    )

        checkpoint("search")
        trace["candidates"] = [
            {"chunk_id": hit["chunk_id"], "score": hit.get("score")} for hit in hits
        ]
        if not hits:
            return stop("insufficient_evidence", "В доступном срезе нет подходящих публикаций.")
        if context_ids is None:
            if self.reranker:
                remaining()
                try:
                    by_id = {hit["chunk_id"]: hit for hit in hits}
                    order = [hit["chunk_id"] for hit in self.reranker(request.question, hits)]
                    if len(order) != len(hits) or set(order) != by_id.keys():
                        raise ValueError("Реранкер должен вернуть перестановку кандидатов.")
                    hits = [by_id[key] for key in order]
                except (
                    ImportError,
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                    KeyError,
                ) as error:
                    raise RAGError(503, "Реранкер недоступен.") from error
                finally:
                    checkpoint("rerank")
            if request.freshness is True or (latest and request.freshness is not False):
                hits = freshness_order(hits, as_of)

        trace["ranked_chunk_ids"] = [hit["chunk_id"] for hit in hits]
        context = select_context(
            hits, self.context_size, self.context_chars, fixed=context_ids is not None
        )
        if not context:
            return stop("insufficient_evidence", "Ни один фрагмент не помещается в контекст.")
        payload = {
            "question": CONTACT.sub("[контакт скрыт]", request.question),
            "as_of": as_of.isoformat(),
            "latest": latest,
            "explicit_as_of": request.as_of is not None,
            "period": request.period.model_dump(mode="json", by_alias=True)
            if request.period
            else None,
            "evidence": [
                {
                    key: row[key]
                    for key in ("evidence_id", "text", "source", "published_at", "forwarded_at")
                }
                for row in context.values()
            ],
        }
        checkpoint("context")
        trace["generator_input"] = {"system": self.prompt, "payload": payload}
        try:
            budget = remaining()
            if not getattr(self.generator, "ready", True):
                raise RAGError(503, "Генератор не настроен.")
            metrics["generation_attempted"] = True
            try:
                raw, generation = self.generator.complete(self.prompt, payload, budget)
            finally:
                checkpoint("generation")
            trace["generation"] = generation
            for key in ("response_model", "provider"):
                if isinstance(generation.get(key), str):
                    metrics[key] = generation[key]
            usage = generation.get("usage")
            if isinstance(usage, dict):
                metrics["usage"] = {
                    key: usage[key]
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost")
                    if isinstance(usage.get(key), (int, float))
                }
            result = validate_answer(raw, context)
        except LLMError as error:
            metrics["error_type"] = type(error).__name__
            raise RAGError(error.status_code, str(error)) from None
        except (ValidationError, ValueError, TypeError) as error:
            metrics["error_type"] = type(error).__name__
            raise RAGError(
                503, "Модель вернула невалидный ответ или ссылки на чужие фрагменты."
            ) from None
        return done(result)

    @contextmanager
    def serving_index(self):
        """Own one read-only SQLite connection for the HTTP worker's lifespan."""
        self._reader_lock = Lock()
        try:
            yield
        finally:
            with self._reader_lock:
                self._close_reader()
            self._reader_lock = None

    def _close_reader(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = self._reader_key = None

    @contextmanager
    def _read(self, index):
        lock = self._reader_lock
        if lock is None:
            with closing(open_index(index)) as db:
                yield db
            return
        # A request pins a resolved immutable snapshot. Release before reranking
        # and generation, so a slow provider never holds the database lock.
        with lock:
            key = (index, file_signature(index))
            if key != self._reader_key:
                self._close_reader()
                self._reader = open_index(index, shared=True)
                self._reader_key = key
            try:
                yield self._reader
            except sqlite3.Error:
                self._close_reader()
                raise

    @contextmanager
    def _index(self, index=None):
        try:
            with self._read(index or self.index) as db:
                yield db
        except (
            OSError,
            sqlite3.Error,
            ImportError,
            RuntimeError,
            json.JSONDecodeError,
            TypeError,
            IndexError,
            KeyError,
        ) as error:
            raise RAGError(503, "Индекс или обязательный компонент поиска недоступен.") from error
