import json
import os
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from news_rag.api import create_app
from news_rag.llm import LLMError
from news_rag.rag import RAG, Ask, RAGError, rerank_bge, validate_answer
from news_rag.retrieval import (
    INDEX,
    build_index,
    model_spec,
    open_index,
    search,
    snapshot,
    vector_path,
)

CUTOFF = "2026-09-20T10:00:00+00:00"


class RecordingGenerator:
    def __init__(self, citation=None):
        self.calls = []
        self.citation = citation

    def complete(self, system, payload, timeout):
        self.calls.append(payload)
        first = payload["evidence"][0]
        return json.dumps(
            {
                "status": "answered",
                "claims": [
                    {
                        "text": "Данные опубликованы.",
                        "evidence_ids": [self.citation or first["evidence_id"]],
                    }
                ],
                "message": None,
            }
        ), {
            "usage": {"total_tokens": 10},
            "provider": "example",
            "response_model": "model-v1",
            "request_id": "upstream-private",
        }


def telegram(message_id, text, *, published_at, observed_at):
    return {
        "id": f"tg:1:{message_id}",
        "text": text,
        "source": "tg:1",
        "url": f"https://t.me/example/{message_id}",
        "published_at": published_at,
        "language": None,
        "metadata": {"channel_username": "example", "observed_at": observed_at},
    }


class RAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.index = folder / "news.sqlite3"
        tg, trade = folder / "telegram.jsonl", folder / "trade.jsonl"
        now = datetime.now(UTC)
        records = [
            telegram(
                1,
                "Экспорт зерна составил миллион тонн.",
                published_at="2026-09-19T13:00:00+03:00",
                observed_at=CUTOFF,
            ),
            telegram(
                2,
                "Экспорт зерна 12,5%. Экспорт зерна 12,5%.",
                published_at="2026-09-21T00:00:00Z",
                observed_at="2026-09-21T00:00:00Z",
            ),
            telegram(
                3,
                "Экспорт нефти ограничили.",
                published_at="2026-09-15T00:00:00Z",
                observed_at="2026-09-19T00:00:00Z",
            ),
            telegram(
                4,
                "Архивный экспорт. О результатах сообщалось давно.",
                published_at=(now - timedelta(days=90)).isoformat(),
                observed_at=now.isoformat(),
            ),
            telegram(
                5,
                "Экспорт зерна 12,5%.",
                published_at="2026-09-19T14:00:00+03:00",
                observed_at=CUTOFF,
            ),
        ]
        tg.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8"
        )
        trade.write_text("", encoding="utf-8")
        build_index(cls.index, tg, trade)

    def test_warmup_exercises_configured_reranker_without_generation(self):
        generator = RecordingGenerator()
        with patch("news_rag.rag.rerank_bge") as rank:
            for reranker in (None, rank):
                RAG(self.index, generator=generator, reranker=reranker).warmup()
            rank.assert_called_once()
            self.assertTrue(rank.call_args.args[1][0]["text"])
        self.assertFalse(generator.calls)

    def test_hybrid_bge_warms_short_and_long_queries_without_generation(self):
        generator = RecordingGenerator()
        with (
            patch("news_rag.rag.rerank_bge") as rank,
            patch("news_rag.rag.search", return_value=[{"text": "новость"}]) as find,
            patch.object(RAG, "health", return_value={"index_ready": True}),
        ):
            RAG(self.index, mode="hybrid", generator=generator, reranker=rank).warmup()
        self.assertEqual(len({call.args[0] for call in rank.call_args_list}), 2)
        self.assertEqual([call.kwargs["top"] for call in find.call_args_list], [20, 20])
        self.assertFalse(generator.calls)

    def test_warmup_refuses_conflicting_sources_before_serving(self):
        copy = Path(self.enterContext(TemporaryDirectory())) / "ambiguous.sqlite3"
        copy.write_bytes(self.index.read_bytes())
        with closing(sqlite3.connect(copy)) as db, db:
            db.execute(
                "INSERT INTO observations SELECT 'trade', observed_at, available_at, source "
                "FROM observations WHERE corpus='telegram' LIMIT 1"
            )
        with self.assertRaises(sqlite3.IntegrityError):
            RAG(copy, generator=RecordingGenerator()).warmup()

    def test_local_profile_has_its_own_packaged_prompt(self):
        with patch("news_rag.rag.load_settings"), patch.dict(os.environ, clear=True):
            main = RAG.from_env()
            os.environ["NEWS_RAG_BASE_URL"] = "https://openrouter.ai/api/v1/chat/completions"
            self.assertIs(RAG.from_env().reranker, rerank_bge)
            os.environ["NEWS_RAG_BASE_URL"] = "http://127.0.0.1:18081/v1"
            local = RAG.from_env()
        self.assertNotEqual(local.prompt_sha256, main.prompt_sha256)
        self.assertIsNone(local.reranker)
        self.assertEqual(local.context_size, 8)
        self.assertNotIn("Факт с нужными оговорками", local.prompt)
        self.assertEqual(main.prompt, RAG(self.index).prompt)

    def test_application_defaults_and_research_overrides(self):
        with patch("news_rag.rag.load_settings"), patch.dict(os.environ, clear=True):
            rag = RAG.from_env()
            self.assertEqual((rag.index, rag.mode, rag.embedder), (INDEX, "hybrid", "bge-m3"))
            self.assertIs(rag.reranker, rerank_bge)
            self.assertIsNone(RAG.from_env(mode="bm25").reranker)
            self.assertEqual(
                rag.generator.max_price, {"prompt": 0.15, "completion": 1.875, "request": 0}
            )
            self.assertEqual((rag.candidates, rag.context_size, rag.context_chars), (20, 12, 17000))
            os.environ.update(
                NEWS_RAG_RETRIEVAL="dense",
                NEWS_RAG_RERANKER="off",
                NEWS_RAG_EMBEDDER="e5-small",
                NEWS_RAG_CONTEXT_SIZE="9",
            )
            rag = RAG.from_env()
        self.assertEqual(rag.mode, "dense")
        self.assertEqual(rag.context_size, 9)
        self.assertEqual(rag.embedder, "e5-small")
        self.assertIsNone(rag.reranker)

    @unittest.skipUnless(find_spec("numpy"), "Install NumPy for vector tests")
    def test_health_rejects_invalid_vectors_and_mismatched_revisions(self):
        import numpy as np

        with TemporaryDirectory() as folder:
            index = Path(folder) / "health.sqlite3"
            index.write_bytes(self.index.read_bytes())
            path = vector_path(index, "e5-small")
            path.mkdir()
            matrix = path / "vectors.npy"
            with closing(open_index(index)) as db:
                info = snapshot(db)
            meta = dict(model_spec("e5-small"), index_id=info["id"], chunks=info["chunks"])
            manifest = path / "metadata.json"
            manifest.write_text(json.dumps(meta), encoding="utf-8")
            rag = RAG(index, mode="hybrid", embedder="e5-small", generator=RecordingGenerator())
            valid = np.eye(info["chunks"], 384, dtype=np.float32)
            np.save(matrix, valid)
            self.assertTrue(rag.health()["ready"])
            for bad in [valid[:-1], valid[:, :-1], valid.astype(np.float64)]:
                np.save(matrix, bad)
                self.assertFalse(rag.health()["ready"])
            np.save(matrix, valid)
            for broken in [matrix.read_bytes()[:-1], b"bad header", b""]:
                matrix.write_bytes(broken)
                self.assertFalse(rag.health()["ready"])
                with (
                    patch("news_rag.retrieval.load_encoder") as load,
                    self.assertRaises(RAGError) as err,
                ):
                    rag.ask(Ask(question="Экспорт зерна", as_of=CUTOFF))
                self.assertEqual(err.exception.status_code, 503)
                load.assert_not_called()
            np.save(matrix, valid)
            self.assertTrue(rag.health()["ready"])
            manifest.write_text(json.dumps(meta | {"revision": "other"}), encoding="utf-8")
            self.assertFalse(rag.health()["ready"])

    def test_unsupported_snapshot_is_not_ready_and_cannot_answer(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        cases = (
            ("missing-policy", {"availability_policy": None}, "first-version-by-publication-v2"),
            (
                "observed-policy",
                {"availability_policy": "observed-version-v1"},
                "first-version-by-publication-v2",
            ),
            ("format-1", {"format": 1}, "поддержкой версий"),
            ("format-3", {"format": 3}, "поддержкой версий"),
            (
                "unsafe-frozen",
                {"build_as_of": CUTOFF, "edited_at_guard": None, "corpora": {}},
                "учёта удалений",
            ),
        )
        for name, changes, message in cases:
            with self.subTest(snapshot=name):
                index = folder / f"{name}.db"
                index.write_bytes(self.index.read_bytes())
                with sqlite3.connect(index) as db:
                    info = snapshot(db)
                    info.update(changes)
                    db.execute("UPDATE snapshot SET metadata = ?", (json.dumps(info),))
                generator = RecordingGenerator()
                rag = RAG(index, generator=generator)
                self.assertFalse(rag.health()["ready"])
                with self.assertRaisesRegex(RAGError, message) as error:
                    rag.ask(Ask(question="Экспорт зерна?", as_of=CUTOFF))
                self.assertEqual(error.exception.status_code, 503)
                self.assertEqual(generator.calls, [])

    def test_first_snapshot_uses_publication_and_exposes_the_assumption(self):
        generator = RecordingGenerator()
        pipeline = RAG(self.index, generator=generator)
        publication = "2026-09-19T10:00:00+00:00"
        with closing(open_index(self.index)) as db:
            hit = next(
                row
                for row in search(db, "миллион тонн", as_of=publication)
                if row["id"] == "tg:1:1"
            )
        result, _ = pipeline.run(
            Ask(question="Объём экспорта зерна?", as_of=publication, freshness="off"),
            context_ids=[hit["chunk_id"]],
        )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["sources"][0]["observed_at"], CUTOFF)
        self.assertIn(
            "Первый сохранённый текст считается доступным с публикации, "
            "но не раньше последней известной правки этой версии.",
            result["freshness"]["limitations"],
        )
        self.assertEqual(len(generator.calls), 1)

    def test_late_edit_cannot_reveal_channel_or_enter_fixed_context(self):
        index = Path(self.enterContext(TemporaryDirectory())) / "index.db"
        index.write_bytes(self.index.read_bytes())
        with closing(sqlite3.connect(index)) as db, db:
            db.execute("UPDATE documents SET edited_at='2026-09-22T00:00:00.000000+00:00'")
        generator = RecordingGenerator()
        rag = RAG(index, generator=generator)
        result = rag.ask(Ask(question="Новости @example?", as_of=CUTOFF))
        self.assertEqual(result["status"], "needs_clarification")
        with self.assertRaisesRegex(ValueError, "недопустимый"):
            rag.run(Ask(question="Экспорт?", as_of=CUTOFF), context_ids=[1])
        self.assertFalse(generator.calls)

    def test_time_filters_precede_top_k_and_cutoff_is_inclusive(self):
        generator = RecordingGenerator()
        rag = RAG(self.index, generator=generator, candidates=1, context_size=1)
        request = Ask.model_validate(
            {
                "question": "Экспорт зерна 12,5%",
                "as_of": "2026-09-20T13:00:00+03:00",
                "period": {
                    "from": "2026-09-19T10:00:00Z",
                    "to": "2026-09-19T11:00:00Z",
                    "kind": "publication",
                },
            }
        )
        with closing(open_index(self.index)) as db:
            unfiltered = search(db, request.question, top=1)
        self.assertIn(unfiltered[0]["id"], {"tg:1:2", "tg:1:5"})
        result, trace = rag.run(request)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["as_of"], CUTOFF)
        self.assertEqual(result["sources"][0]["url"], "https://t.me/example/1")
        self.assertEqual(
            datetime.fromisoformat(result["sources"][0]["observed_at"]),
            datetime.fromisoformat(CUTOFF),
        )
        self.assertIn("миллион тонн", generator.calls[0]["evidence"][0]["text"])
        self.assertEqual(trace["generator_input"]["payload"], generator.calls[0])
        self.assertEqual(len(trace["candidates"]), 1)

    def test_default_decay_reorders_archive_candidates_at_explicit_as_of(self):
        generator = RecordingGenerator()
        rag = RAG(self.index, generator=generator, candidates=2, context_size=2)
        with closing(open_index(self.index)) as db:
            ids = {hit["id"]: hit["chunk_id"] for hit in search(db, "Экспорт", top=10)}
        candidates = [ids["tg:1:3"], ids["tg:1:1"]]
        result, trace = rag.run(Ask(question="Экспорт", as_of=CUTOFF), candidate_ids=candidates)
        self.assertEqual(result["freshness"]["mode"], "archive")
        self.assertEqual(trace["ranked_chunk_ids"], candidates[::-1])
        result, trace = rag.run(
            Ask(question="Экспорт", as_of=CUTOFF, freshness=False),
            candidate_ids=candidates,
        )
        self.assertEqual(result["freshness"]["mode"], "archive")
        self.assertEqual(trace["ranked_chunk_ids"], candidates)

        result = rag.ask(
            Ask(
                question="Какие последние новости об экспорте?",
                as_of="2026-11-01T00:00:00Z",
                freshness=False,
            )
        )
        self.assertEqual(result["freshness"]["mode"], "latest")
        self.assertTrue(result["freshness"]["stale"])
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(len(generator.calls), 2)

    def test_event_period_asks_for_clarification_without_generation(self):
        generator = RecordingGenerator()
        result = RAG(self.index, generator=generator).ask(
            Ask.model_validate(
                {
                    "question": "Что произошло с экспортом?",
                    "as_of": CUTOFF,
                    "period": {
                        "from": "2026-09-01T00:00:00Z",
                        "to": "2026-10-01T00:00:00Z",
                        "kind": "event",
                    },
                }
            )
        )
        self.assertEqual(result["status"], "needs_clarification")
        self.assertEqual(generator.calls, [])

    def test_recent_observation_of_old_text_does_not_make_archive_fresh(self):
        generator = RecordingGenerator()
        result = RAG(self.index, generator=generator).ask(
            Ask(question="Какие последние новости об экспорте?", freshness="latest")
        )
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertTrue(result["freshness"]["stale"])
        self.assertEqual(generator.calls, [])

    def test_old_forward_does_not_displace_fresh_evidence_before_top_k(self):
        generator = RecordingGenerator()
        folder = Path(self.enterContext(TemporaryDirectory()))
        index, tg, trade = (folder / name for name in ("news.sqlite3", "tg.jsonl", "trade.jsonl"))
        now = datetime.now(UTC)
        timestamp = now.isoformat()
        fresh = telegram(
            1, "Поставки зерна увеличились.", published_at=timestamp, observed_at=timestamp
        )
        forwarded = telegram(
            2,
            "Поставки зерна 12,5%. Поставки зерна 12,5%.",
            published_at=timestamp,
            observed_at=timestamp,
        )
        forwarded["metadata"]["forwarded_from"] = {
            "published_at": (now - timedelta(days=90)).isoformat(),
        }
        tg.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in (fresh, forwarded)),
            encoding="utf-8",
        )
        trade.write_text("", encoding="utf-8")
        build_index(index, tg, trade)
        question = "Поставки зерна 12,5%"
        with closing(open_index(index)) as db:
            self.assertEqual(search(db, question, top=1)[0]["id"], "tg:1:2")
        rag = RAG(index, generator=generator, candidates=1, context_size=1)
        result = rag.ask(Ask(question=question, as_of=now, freshness="latest"))
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["sources"][0]["id"], "tg:1:1")

    def test_unlinked_posts_cannot_displace_citable_hits_or_enter_replay(self):
        index = Path(self.enterContext(TemporaryDirectory())) / "index.db"
        index.write_bytes(self.index.read_bytes())
        question = "Экспорт зерна 12,5%"
        with closing(sqlite3.connect(index)) as db, db:
            db.execute("UPDATE documents SET url=NULL WHERE id='tg:1:5'")
            db.execute("UPDATE documents SET url='  ' WHERE id='tg:1:3'")
            unlinked = db.execute(
                "SELECT chunk_id FROM chunks JOIN documents USING(version_id) WHERE id='tg:1:5'"
            ).fetchone()[0]
        generator = RecordingGenerator()
        rag = RAG(index, generator=generator, candidates=1, context_size=1)
        with TestClient(create_app(rag)) as app:
            for term in ("12,5%", "нефти"):
                result = app.post("/ask", json={"question": term, "as_of": CUTOFF}).json()
                self.assertEqual(result["status"], "insufficient_evidence")
                self.assertEqual(result["sources"], [])
        request = Ask(question=question, as_of=CUTOFF)
        with self.assertRaisesRegex(ValueError, "недопустимый"):
            rag.run(request, context_ids=[unlinked])
        self.assertFalse(generator.calls)
        result = rag.ask(request)
        self.assertEqual(result["sources"][0]["url"], "https://t.me/example/1")

    def test_out_of_context_citation_is_rejected(self):
        generator = RecordingGenerator(citation="c999999")
        rag = RAG(self.index, generator=generator)
        with self.assertRaises(RAGError) as error:
            rag.ask(Ask(question="Экспорт зерна", as_of=CUTOFF))
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(len(generator.calls), 1)

    def test_explicit_channel_is_checked_before_search_and_never_replaced(self):
        generator = RecordingGenerator()
        rag = RAG(self.index, generator=generator)
        with patch("news_rag.rag.search") as find:
            query = Ask(question="Зерно по данным @unk_nown?", as_of=CUTOFF)
            result = rag.ask(query)
            self.assertEqual(result["status"], "needs_clarification")
            self.assertIn("@unk_nown", result["answer"])
            stale = Ask(question="Свежие новости @EXAMPLE?", as_of="2026-11-01T00:00:00Z")
            self.assertEqual(rag.ask(stale)["status"], "insufficient_evidence")
            find.assert_not_called()
        self.assertFalse(generator.calls)
        with patch("news_rag.rag.search", wraps=search) as find:
            rag.ask(Ask(question="Экспорт по данным @EXAMPLE?", as_of=CUTOFF))
            self.assertEqual(find.call_args.kwargs["sources"], ["tg:1"])
            rag.ask(Ask(question="Экспорт, mail@invalid.net", as_of=CUTOFF))
            self.assertIsNone(find.call_args.kwargs["sources"])

    def test_http_metrics_distinguish_early_stop_and_failed_generation_without_raw_text(self):
        generator = RecordingGenerator()
        client = self.enterContext(TestClient(create_app(RAG(self.index, generator=generator))))
        payload = {"question": "Экспорт зерна, тестовый вопрос", "as_of": CUTOFF}
        with self.assertLogs("news_rag.rag", level="INFO") as logs:
            stopped = client.post("/ask", json={"question": "Данные @unknown?"})
            success = client.post("/ask", json=payload)
            generator.citation = "c999999"
            invalid = client.post("/ask", json=payload)
            with patch.object(generator, "complete", side_effect=LLMError(504, "Таймаут")):
                timeout = client.post("/ask", json=payload)
            generator.ready = False
            self.assertEqual(client.get("/health").status_code, 503)
            missing = client.post("/ask", json=payload)
        self.assertEqual(success.json()["request_id"], success.headers["X-Request-ID"])
        self.assertNotIn("тестовый вопрос", "".join(logs.output))
        events = [json.loads(row.getMessage().split(" ", 1)[1]) for row in logs.records]
        self.assertEqual(events[1]["telegram_lag_s"], {"tg:1": 0})
        self.assertNotIn("upstream-private", "".join(logs.output))
        self.assertEqual(events[1]["provider"], "example")
        self.assertEqual(events[1]["response_model"], "model-v1")
        self.assertEqual(events[2]["usage"], {"total_tokens": 10})
        self.assertEqual(events[3]["error_type"], "LLMError")
        self.assertGreaterEqual(events[3]["generation_ms"], 0)
        results = [stopped, success, invalid, timeout, missing]
        for reply, event, code, attempted in zip(
            results, events, [200, 200, 503, 504, 503], "01110", strict=True
        ):
            self.assertEqual(reply.status_code, code)
            self.assertEqual(reply.headers["X-Generation-Attempted"], attempted)
            self.assertEqual(reply.headers["X-Request-ID"], event["request_id"])
            self.assertGreaterEqual(event["latency_ms"], 0)
            if code != 200:
                self.assertEqual(event["status"], code)

    def test_cached_marks_are_isolated_by_cutoff_and_caller(self):
        rag = RAG(self.index, generator=RecordingGenerator())
        request = Ask(question="Экспорт", as_of=CUTOFF)
        first = rag.ask(request)
        first["freshness"]["sources"]["tg:1"]["observed_at"] = None
        metrics = {}
        second = rag.ask(request, metrics=metrics)
        self.assertTrue(metrics["marks_cache_hit"])
        self.assertIsNotNone(second["freshness"]["sources"]["tg:1"]["observed_at"])
        rag.ask(Ask(question="Экспорт", as_of="2026-09-18T00:00:00Z"), metrics=metrics)
        self.assertFalse(metrics["marks_cache_hit"])

    def test_http_reuses_reader_and_invalidates_on_atomic_replacement(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        index, new = folder / "live.db", folder / "new.db"
        index.write_bytes(self.index.read_bytes())
        new.write_bytes(index.read_bytes())
        with closing(sqlite3.connect(new)) as db, db:
            meta = snapshot(db)
            meta["id"] = "next"
            db.execute("UPDATE snapshot SET metadata = ?", (json.dumps(meta),))
        service = RAG(index, generator=RecordingGenerator())
        body = {"question": "Экспорт зерна", "as_of": CUTOFF}
        with patch("news_rag.rag.open_index", wraps=open_index) as connect:
            with TestClient(create_app(service)) as client:
                self.assertTrue(client.get("/health").json()["ready"])
                first = client.post("/ask", json=body).json()
                second = client.post("/ask", json=body).json()
                self.assertEqual(connect.call_count, 1)
                self.assertEqual(first["claims"], second["claims"])
                self.assertNotEqual(first["request_id"], second["request_id"])
                new.replace(index)
                self.assertEqual(client.post("/ask", json=body).json()["snapshot_id"], "next")
                self.assertEqual(connect.call_count, 2)
                index.unlink()
                self.assertEqual(client.get("/health").status_code, 503)
                self.assertEqual(client.post("/ask", json=body).status_code, 503)
            self.assertIsNone(service._reader)

    def test_concurrent_http_requests_keep_their_snapshot_during_switch(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        current, replacement, new = (folder / f for f in ("current", "replacement", "new.db"))
        current.symlink_to(self.index)
        new.write_bytes(self.index.read_bytes())
        with closing(sqlite3.connect(new)) as db, db:
            meta = snapshot(db)
            old_id, meta["id"] = meta["id"], "next"
            db.execute("UPDATE snapshot SET metadata = ?", (json.dumps(meta),))
            db.execute("DELETE FROM observations")
        started, resume = Event(), Event()

        class PausingGenerator(RecordingGenerator):
            def complete(self, system, payload, timeout):
                if payload["question"] == "Экспорт зерна":
                    started.set()
                    resume.wait(timeout=5)
                return super().complete(system, payload, timeout)

        client = self.enterContext(
            TestClient(create_app(RAG(current, generator=PausingGenerator())))
        )

        def request(question):
            return client.post("/ask", json={"question": question, "as_of": CUTOFF}).json()

        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(request, "Экспорт зерна")
            try:
                self.assertTrue(started.wait(timeout=5))
                replacement.symlink_to(new)
                replacement.replace(current)
                second = request("Экспорт нефти")
                self.assertFalse(first.done())
            finally:
                resume.set()
        self.assertEqual(first.result()["snapshot_id"], old_id)
        self.assertEqual(second["snapshot_id"], "next")
        self.assertIsNotNone(first.result()["freshness"]["sources"]["tg:1"]["observed_at"])
        self.assertIsNone(second["freshness"]["sources"]["tg:1"]["observed_at"])
        self.assertNotEqual(first.result()["request_id"], second["request_id"])

    def test_frozen_context_keeps_order_and_rejects_later_evidence(self):
        generator = RecordingGenerator()
        rag = RAG(self.index, generator=generator)
        with closing(open_index(self.index)) as db:
            ids = {hit["id"]: hit["chunk_id"] for hit in search(db, "Экспорт", top=10)}
        request = Ask(question="Экспорт", as_of=CUTOFF)
        ordered_ids = [ids["tg:1:3"], ids["tg:1:1"]]
        result, trace = rag.run(request, context_ids=ordered_ids)
        self.assertEqual(trace["ranked_chunk_ids"], ordered_ids)
        self.assertIn("Экспорт нефти", generator.calls[0]["evidence"][0]["text"])
        self.assertEqual(result["sources"][0]["id"], "tg:1:3")
        with self.assertRaises(ValueError):
            rag.run(request, context_ids=ordered_ids, snapshot_id="wrong-snapshot")
        with self.assertRaises(ValueError):
            rag.run(request, context_ids=[ids["tg:1:2"]])
        self.assertEqual(len(generator.calls), 1)

    def test_reranker_reorders_only_the_fixed_candidate_pool(self):
        generator = RecordingGenerator()
        rag = RAG(self.index, generator=generator, reranker=lambda question, hits: hits[::-1])
        with closing(open_index(self.index)) as db:
            ids = {hit["id"]: hit["chunk_id"] for hit in search(db, "Экспорт", top=10)}
        ordered = [ids["tg:1:1"], ids["tg:1:3"]]
        request = Ask(question="Экспорт", as_of=CUTOFF, freshness="off")
        result, trace = rag.run(request, candidate_ids=ordered)
        self.assertEqual(trace["ranked_chunk_ids"], ordered[::-1])
        self.assertEqual(result["sources"][0]["id"], "tg:1:3")

    def test_failed_reranking_stops_before_generation(self):
        generator = RecordingGenerator()
        rag = RAG(self.index, generator=generator, reranker=lambda _q, _hits: [])
        metrics = {}
        with self.assertRaises(RAGError) as error:
            rag.ask(Ask(question="Экспорт", as_of=CUTOFF), metrics=metrics)
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(metrics["error_type"], "ValueError")
        self.assertGreaterEqual(metrics["rerank_ms"], 0)
        self.assertFalse(generator.calls)

    def test_filter_timeout_stops_before_search(self):
        rag = RAG(self.index, timeout=1, generator=RecordingGenerator())
        with (
            patch("news_rag.rag.monotonic", side_effect=[0, 0, 2, 2]),
            patch("news_rag.rag.search") as find,
            self.assertRaises(RAGError) as error,
        ):
            rag.run(Ask(question="Экспорт", as_of=CUTOFF))
        self.assertEqual(error.exception.status_code, 504)
        find.assert_not_called()

    def test_citations_can_span_the_full_context_but_never_exceed_it(self):
        context = {f"c{i}": {"evidence_id": f"c{i}"} for i in range(12)}

        def check(ids):
            claim = {"text": "Прогноз отозван.", "evidence_ids": ids}
            raw = json.dumps({"status": "answered", "claims": [claim], "message": None})
            return validate_answer(raw, context)

        for count in (9, 12):
            self.assertEqual(len(check(list(context)[:count])["sources"]), count)
        for invalid in ([], [*context, "c0"], [*context, "c12"]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check(invalid)

    def test_bare_fx_quote_stops_before_archive_search_and_generation(self):
        generator = RecordingGenerator()
        rag = RAG(self.index, generator=generator)
        result, trace = rag.run(Ask(question="Какой курс доллара?"))
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["freshness"]["mode"], "latest")
        self.assertIn("текущих котировок", result["answer"])
        self.assertEqual(result["sources"], [])
        self.assertNotIn("candidates", trace)
        self.assertEqual(generator.calls, [])

        historical, _ = rag.run(Ask(question="Какой курс доллара был в сентябре?"))
        self.assertEqual(historical["freshness"]["mode"], "archive")
        archive, _ = rag.run(Ask(question="Какой курс доллара?", freshness="off"))
        self.assertEqual(archive["freshness"]["mode"], "archive")

    def test_insufficient_evidence_does_not_relay_uncited_rates(self):
        class RefusingGenerator:
            def complete(self, system, payload, timeout):
                return json.dumps(
                    {
                        "status": "insufficient_evidence",
                        "claims": [],
                        "message": "Последний курс составлял 86,38 рубля.",
                    }
                ), {}

        result = RAG(self.index, generator=RefusingGenerator()).ask(
            Ask(question="Экспорт зерна", as_of=CUTOFF)
        )
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertNotIn("86,38", result["answer"])
        self.assertEqual(result["claims"], [])
        self.assertEqual(result["sources"], [])
