import json
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from news_rag.rag import RAG, Ask, rerank_bge, rerank_qwen
from news_rag.retrieval import build_index, model_spec, open_index, source_coverage

CUTOFF = "2026-11-09T12:00:00Z"


def post(source, text, observed):
    return {
        "id": source + ":1",
        "source": source,
        "url": "https://t.me/example/1",
        "text": text,
        "published_at": min("2026-11-07T00:00:00Z", observed),
        "language": None,
        "metadata": {"observed_at": observed},
    }


class Generator:
    def __init__(self):
        self.calls = 0

    def complete(self, system, payload, timeout):
        self.calls += 1
        return json.dumps(
            {
                "status": "answered",
                "message": None,
                "claims": [
                    {
                        "text": "Экспорт никеля вырос.",
                        "evidence_ids": [payload["evidence"][0]["evidence_id"]],
                    }
                ],
            }
        ), {}


class FreshnessTests(unittest.TestCase):
    def build(self, records, updates=()):
        folder = Path(self.enterContext(TemporaryDirectory()))
        tg, trade, index = (folder / name for name in ("tg.jsonl", "trade.jsonl", "index.db"))
        tg.write_text("".join(json.dumps(row) + "\n" for row in records))
        trade.write_text("")
        reports = ()
        if updates:
            report = folder / "sources.json"
            report.write_text(json.dumps({"sources": updates}))
            reports = (report,)
        build_index(index, tg, trade, source_updates=reports)
        return index

    def test_unrelated_fresh_source_cannot_refresh_an_old_source(self):
        index = self.build(
            [
                post("tg:1", "Экспорт никеля вырос.", "2026-11-01T00:00:00Z"),
                post("tg:2", "Результаты футбольного чемпионата.", CUTOFF),
            ]
        )
        generator = Generator()
        response = RAG(index, generator=generator).ask(
            Ask(
                question="Последние новости: экспорт никеля?",
                as_of=CUTOFF,
            )
        )
        self.assertEqual(response["status"], "insufficient_evidence")
        self.assertEqual(generator.calls, 0)
        self.assertTrue(response["freshness"]["sources"]["tg:1"]["stale"])
        self.assertIn("tg:1", response["freshness"]["excluded_sources"])

    def test_source_filter_precedes_top_k(self):
        index = self.build(
            [
                post("tg:1", "Экспорт никеля. " * 10, "2026-11-01T00:00:00Z"),
                post("tg:2", "Экспорт никеля вырос.", CUTOFF),
            ]
        )
        response = RAG(index, generator=Generator(), candidates=1, context_size=1).ask(
            Ask(
                question="Последние новости: экспорт никеля?",
                as_of=CUTOFF,
            )
        )
        self.assertEqual(response["status"], "answered")
        self.assertEqual(response["sources"][0]["source"], "tg:2")

    def test_quiet_channel_report_refreshes_only_that_channel_and_respects_as_of(self):
        index = self.build(
            [
                post("tg:1", "Экспорт никеля вырос.", "2026-11-07T00:00:00Z"),
                post("tg:2", "Экспорт никеля вырос.", "2026-11-07T00:00:00Z"),
            ],
            [{"source": "tg:1", "corpus": "telegram", "observed_at": CUTOFF}],
        )
        with closing(open_index(index)) as db:
            before = source_coverage(db, "2026-11-08T12:00:00Z")
            after = source_coverage(db, CUTOFF)
        self.assertEqual(before["tg:1"]["observed_at"], before["tg:2"]["observed_at"])
        self.assertNotEqual(after["tg:1"]["observed_at"], after["tg:2"]["observed_at"])
        response = RAG(index, generator=Generator()).ask(
            Ask(
                question="Последние новости: экспорт никеля?",
                as_of=CUTOFF,
            )
        )
        self.assertEqual([row["source"] for row in response["sources"]], ["tg:1"])

    def test_default_lag_is_24_hours_and_can_be_configured(self):
        index = self.build([post("tg:1", "Экспорт никеля вырос.", "2026-11-08T11:00:00Z")])
        query = Ask(question="Последние новости: экспорт никеля?", as_of=CUTOFF)
        self.assertEqual(
            RAG(index, generator=Generator()).ask(query)["status"], "insufficient_evidence"
        )
        self.assertEqual(
            RAG(index, generator=Generator(), max_lag_hours=48).ask(query)["status"], "answered"
        )
        with self.assertRaises(ValueError):
            RAG(index, max_lag_hours=float("nan"))

    def test_current_question_without_keywords_uses_freshness(self):
        index = self.build([post("tg:1", "Экспорт никеля вырос.", "2026-11-01T00:00:00Z")])
        generator = Generator()
        response = RAG(index, generator=generator).ask(Ask(question="Экспорт никеля?"))
        self.assertEqual(response["status"], "insufficient_evidence")
        self.assertEqual(generator.calls, 0)

    def test_local_model_variants_remain_available(self):
        self.assertEqual(model_spec("bge-m3")["query_prefix"], "")
        self.assertEqual(model_spec("e5-small")["query_prefix"], "query: ")
        self.assertEqual(model_spec("e5-base")["passage_prefix"], "passage: ")
        hits = [{"text": "A"}, {"text": "B"}]
        encoder = Mock()
        encoder.predict.return_value = [0.1, 0.9]
        for reranker, name in [(rerank_bge, "bge-m3"), (rerank_qwen, "qwen3-0.6b")]:
            with (
                self.subTest(model=name),
                patch("news_rag.rag.cross_encoder", return_value=encoder) as load,
            ):
                self.assertEqual(reranker("query", hits), hits[::-1])
                load.assert_called_once_with(name)
