"""Synthetic fake-encoder safety tests: no Torch, network, or real evaluation queries."""

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from news_rag import rag as proposal
from news_rag.rag import RAG, Ask, RAGError
from news_rag.retrieval import build_index, open_index


class RerankSafetyTests(unittest.TestCase):
    def setUp(self):
        self.hits = [
            {"chunk_id": 9, "text": "a"},
            {"chunk_id": 3, "text": "b"},
            {"chunk_id": 7, "text": "c"},
            {"chunk_id": 1, "text": "d"},
        ]

    def apply_scores(self, scores, hits=None):
        encoder = SimpleNamespace(predict=Mock(return_value=scores))
        with patch.object(proposal, "cross_encoder", return_value=encoder):
            result = proposal.rerank("Синтетика?", self.hits if hits is None else hits, "fake")
        return result, encoder

    def test_valid_scores_preserve_stable_ties_and_original_objects(self):
        result, encoder = self.apply_scores([1.0, 2.0, 2.0, -0.0])
        self.assertEqual([hit["chunk_id"] for hit in result], [3, 7, 9, 1])
        self.assertEqual({id(hit) for hit in result}, {id(hit) for hit in self.hits})
        encoder.predict.assert_called_once_with(
            [("Синтетика?", hit["text"]) for hit in self.hits], show_progress_bar=False
        )

    def test_nan_inf_and_unconvertible_scores_raise_runtime_error(self):
        for invalid in [float("nan"), float("inf"), -float("inf"), "bad", None, 10**400]:
            with self.subTest(value=type(invalid).__name__), self.assertRaises(RuntimeError):
                self.apply_scores([0.0, invalid, 1.0, 2.0])

    def test_length_mismatch_raises_runtime_error(self):
        for scores in [[], [1.0], [1.0] * 5]:
            with self.subTest(length=len(scores)), self.assertRaises(RuntimeError):
                self.apply_scores(scores)

    def test_rag_translates_broken_reranker_to_503_without_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            telegram, trade, index = (
                folder / "telegram.jsonl",
                folder / "trade.jsonl",
                folder / "news.sqlite3",
            )
            document = {
                "id": "tg:1:1",
                "text": "Синтетический факт опубликован.",
                "source": "tg:1",
                "url": "https://t.me/example/1",
                "language": "ru",
                "published_at": "2026-09-19T10:00:00Z",
                "metadata": {"observed_at": "2026-09-20T10:00:00Z"},
            }
            telegram.write_text(json.dumps(document, ensure_ascii=False) + "\n")
            trade.write_text("")
            build_index(index, telegram, trade)
            with closing(open_index(index)) as db:
                chunk_id = db.execute("SELECT chunk_id FROM chunks LIMIT 1").fetchone()[0]
            generator = SimpleNamespace(complete=Mock(side_effect=AssertionError("No generation")))
            encoder = SimpleNamespace(predict=Mock(return_value=[float("nan")]))
            pipeline = RAG(
                index,
                mode="bm25",
                generator=generator,
                reranker=lambda q, h: proposal.rerank(q, h, "fake"),
            )
            with (
                patch.object(proposal, "cross_encoder", return_value=encoder),
                self.assertRaises(RAGError) as error,
            ):
                pipeline.run(
                    Ask(question="Синтетика?", as_of="2026-09-20T10:00:00Z", freshness="off"),
                    candidate_ids=[chunk_id],
                )
            self.assertEqual(error.exception.status_code, 503)
            generator.complete.assert_not_called()


if __name__ == "__main__":
    unittest.main()
