import json
import re
import sqlite3
import unittest
from contextlib import closing
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from news_rag.retrieval import (
    AVAILABILITY_POLICY,
    E5_MAX_TOKENS,
    E5_PASSAGE_PREFIX,
    WEB_CHUNK_CHARS,
    build_index,
    build_vectors,
    coverage,
    open_index,
    rrf,
    search,
    snapshot,
    vector_path,
)

PUBLISHED = "2026-09-17T07:00:00+00:00"
OBSERVED = "2026-11-08T11:00:00+00:00"


def telegram(message_id, text, channel):
    source = "tg:1" if channel == "interfaxonline" else "tg:2"
    return {
        "id": f"{source}:{message_id}",
        "text": text,
        "source": source,
        "url": f"https://t.me/{channel}/{message_id}",
        "published_at": PUBLISHED,
        "language": None,
        "metadata": {"channel_username": channel, "observed_at": OBSERVED},
    }


def trade(number, text, language="ru"):
    return {
        "id": f"web:{number}",
        "text": text,
        "source": "example.org",
        "url": f"https://example.org/{number}",
        "published_at": None,
        "language": language,
        "metadata": {"content_sha256": sha256(text.encode()).hexdigest(), "observed_at": OBSERVED},
    }


def write_jsonl(path, documents):
    path.write_text(
        "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in documents), encoding="utf-8"
    )


class TestTokenizer:
    def __init__(self, pattern):
        self.pattern = re.compile(pattern)

    def encode(self, text):
        offsets = [match.span() for match in self.pattern.finditer(text)]
        return SimpleNamespace(
            ids=range(len(offsets) + 2),
            offsets=[(0, 0), *offsets, (0, 0)],
            special_tokens_mask=[1, *([0] * len(offsets)), 1],
        )


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workdir = Path(cls.enterClassContext(TemporaryDirectory()))
        telegram_path, trade_path = workdir / "telegram.jsonl", workdir / "trade.jsonl"
        cls.index = workdir / "news.sqlite"
        cls.telegram_text = "  Экспорт зерна вырос на 12,5%.\n\n@interfaxonline  "
        cls.trade_text = (
            "  Экспорт зерна вырос на 20%.\n"
            + "Поставки в страну продолжались до середины отчётного периода. " * 100
            + "Порт Феникс принял 95 тысяч тонн ячменя.\n"
        )
        write_jsonl(
            telegram_path,
            [
                telegram(1, cls.telegram_text, "interfaxonline"),
                telegram(2, "Указан первоисточник:\n@interfaxonline", "prime1"),
            ],
        )
        write_jsonl(trade_path, [trade(1, cls.trade_text), trade(2, "Lentils export rose.", "en")])
        build_index(cls.index, telegram_path, trade_path)

    def test_telegram_tail_is_channel_specific_and_citation_offsets_are_preserved(self):
        with closing(open_index(self.index)) as db:
            hits = search(db, 'Экспорт зерна "12,5%" ) AND *', corpus="telegram")
            handles = search(db, "@interfaxonline", corpus="telegram")
        self.assertEqual([hit["id"] for hit in hits], ["tg:1:1"])
        hit = hits[0]
        self.assertEqual(hit["url"], "https://t.me/interfaxonline/1")
        self.assertEqual(hit["published_at"], PUBLISHED)
        self.assertEqual(hit["observed_at"], OBSERVED)
        self.assertEqual(hit["text"], "Экспорт зерна вырос на 12,5%.")
        self.assertEqual(self.telegram_text[hit["start"] : hit["end"]], hit["text"])
        self.assertEqual([handle["id"] for handle in handles], ["tg:2:2"])

    def test_trade_tail_is_searchable_and_publication_date_stays_unknown(self):
        with closing(open_index(self.index)) as db:
            first = search(db, "Экспорт зерна", corpus="trade")
            last = search(db, "Феникс ячменя", corpus="trade")
            self.assertEqual(search(db, "lentils"), [])
        self.assertEqual(first[0]["id"], "web:1")
        self.assertEqual(last[0]["id"], "web:1")
        self.assertNotEqual(first[0]["chunk_id"], last[0]["chunk_id"])
        self.assertIn("95 тысяч тонн ячменя", last[0]["text"])
        self.assertEqual(last[0]["url"], "https://example.org/1")
        self.assertIsNone(last[0]["published_at"])
        for hit in (first[0], last[0]):
            self.assertEqual(self.trade_text[hit["start"] : hit["end"]], hit["text"])

    def test_e5_chunking_preserves_short_documents_and_guards_dense_text(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        tg, web, index = (folder / name for name in ("tg", "web", "index"))
        tokenizers = (TestTokenizer(r"[^\W_]+|[^\w\s]"), TestTokenizer(r"\S"))
        prefix_tokens = len(tokenizers[1].encode(E5_PASSAGE_PREFIX).ids)
        short = "Доллар вырос на 5%. Не все валюты подорожали."
        usable = E5_MAX_TOKENS - prefix_tokens
        at_limit = "ж" * (usable - 1) + "."
        dense_text = f"  Итог: {at_limit} Новая ставка 12,5%.  "
        documents = [
            telegram(1, short, "interfaxonline"),
            telegram(2, dense_text, "interfaxonline"),
            telegram(3, at_limit, "interfaxonline"),
            trade(1, short),
            trade(2, dense_text),
            trade(3, at_limit),
        ]
        write_jsonl(tg, documents[:3])
        write_jsonl(web, documents[3:])
        info = build_index(index, tg, web, tokenizers=tokenizers)
        self.assertEqual(info["e5_max_tokens"], E5_MAX_TOKENS)
        with closing(open_index(index)) as db:
            for doc in documents:
                source = doc["text"]
                chunks = db.execute(
                    "SELECT start, end, text FROM chunks JOIN documents USING (version_id) "
                    "WHERE documents.id = ? ORDER BY chunk_id",
                    (doc["id"],),
                ).fetchall()
                self.assertEqual(len(chunks), 2 if source == dense_text else 1)
                self.assertEqual(
                    re.sub(r"\s", "", source),
                    "".join(re.sub(r"\s", "", chunk["text"]) for chunk in chunks),
                )
                for left, right, piece in chunks:
                    self.assertEqual(source[left:right], piece)
                    self.assertLessEqual(len(piece), WEB_CHUNK_CHARS)
                    for tokenizer in tokenizers:
                        self.assertLessEqual(
                            len(tokenizer.encode(E5_PASSAGE_PREFIX + piece).ids), E5_MAX_TOKENS
                        )

    def test_ambiguous_source_across_corpora_is_rejected(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        tg, web, index = (folder / name for name in ("tg", "web", "index"))
        write_jsonl(tg, [telegram(1, "Экспорт вырос", "prime1")])
        write_jsonl(web, [dict(trade(1, "Запасы снизились"), source="tg:2")])
        build_index(index, tg, web)
        with (
            closing(open_index(index)) as db,
            self.assertRaisesRegex(sqlite3.IntegrityError, "разных корпусах"),
        ):
            coverage(db, None)

    def test_dense_returns_early_when_only_service_text_matches_source(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        tg, web, index = (folder / name for name in ("tg", "web", "index"))
        write_jsonl(
            tg,
            [
                telegram(1, "Подписывайтесь на ПРАЙМ в Макс", "prime1"),
                telegram(2, "Экспорт вырос", "interfaxonline"),
            ],
        )
        write_jsonl(web, [])
        build_index(index, tg, web)
        with closing(open_index(index)) as db:
            self.assertEqual(
                search(db, "Экспорт", mode="hybrid", index=index, sources=["tg:2"]), []
            )

    def test_partial_telegram_update_cannot_advance_freshness_without_its_report(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        tg, web, delta, index = (folder / name for name in ("tg", "web", "delta.jsonl", "index"))
        write_jsonl(tg, [telegram(1, "Курс валют", "prime1")])
        write_jsonl(web, [])
        post = telegram(2, "Курс вырос", "prime1")
        post["metadata"]["observed_at"] = "2026-12-13T01:00:00Z"
        write_jsonl(delta, [post])
        report = delta.with_suffix(".sources.json")
        report.write_text('{"sources": []}')
        with self.assertRaisesRegex(ValueError, "--source-update"):
            build_index(index, tg, web, telegram_updates=(delta,))

        build_index(index, tg, web, telegram_updates=(delta,), source_updates=(report,))
        with closing(open_index(index)) as db:
            observed = coverage(db, None)["telegram"]["observed_at"]
            self.assertTrue(observed.startswith("2026-11-08"))

    def test_edits_deletion_and_frozen_index_follow_observation_time(self):
        workdir = Path(self.enterContext(TemporaryDirectory()))
        initial, updates, trade_file = (workdir / name for name in ("initial", "updates", "trade"))
        index, frozen = workdir / "index.db", workdir / "frozen.db"
        repeated_at = "2026-11-09T00:00:00Z"
        edited_at = "2026-11-09T00:00:00.000001Z"
        deleted_at = "2026-11-10T00:00:00Z"
        initial_doc = telegram(1, "Пошлина составила 12%.", "interfaxonline")
        repeated = dict(
            initial_doc, metadata=dict(initial_doc["metadata"], observed_at=repeated_at)
        )
        revised = dict(repeated, text="Пошлина составила 15%.")
        revised["metadata"] = dict(
            repeated["metadata"], observed_at=edited_at, edited_at=repeated_at
        )
        removed = dict(
            revised,
            metadata=dict(
                revised["metadata"],
                observed_at=deleted_at,
                edited_at="2026-11-11T00:00:00Z",
                deleted=True,
            ),
        )
        write_jsonl(initial, [initial_doc])
        write_jsonl(updates, [removed, revised, repeated])
        write_jsonl(trade_file, [])
        build_index(index, initial, trade_file, telegram_updates=(updates,))
        with closing(open_index(index)) as db:
            first = search(db, "пошлина", as_of=OBSERVED)[0]
            repeated_hit = search(db, "пошлина", as_of=repeated_at)[0]
            revised_hit = search(db, "пошлина", as_of=edited_at)[0]
            self.assertEqual(first["version_id"], repeated_hit["version_id"])
            self.assertNotEqual(first["version_id"], revised_hit["version_id"])
            self.assertIn("15%", revised_hit["text"])
            self.assertEqual(search(db, "пошлина", as_of=deleted_at), [])
            self.assertTrue(
                coverage(db, repeated_at)["telegram"]["observed_at"].startswith("2026-11-09")
            )

        build_index(frozen, initial, trade_file, as_of=repeated_at, telegram_updates=(updates,))
        with closing(open_index(frozen)) as db:
            self.assertEqual(snapshot(db)["chunks"], 1)
            self.assertEqual(
                search(db, "пошлина", as_of=repeated_at)[0]["version_id"], first["version_id"]
            )
            self.assertEqual(search(db, "15", as_of=repeated_at), [])
            with self.assertRaises(ValueError):
                search(db, "пошлина", as_of=OBSERVED)

        deleted = workdir / "deleted.db"
        build_index(deleted, initial, trade_file, as_of=deleted_at, telegram_updates=(updates,))
        with closing(open_index(deleted)) as db:
            self.assertEqual(search(db, "пошлина"), [])

    def test_first_edit_is_inclusive_even_for_old_v2_indexes(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        tg, web, index, frozen = (folder / name for name in ("tg", "web", "index", "frozen"))
        edited = "2026-07-07T16:18:11Z"
        before = "2026-07-07T19:18:10.999999+03:00"
        post = telegram(106955, "Медведица Хаарчаана", "fontankaspb")
        post["published_at"] = "2026-07-07T14:11:04Z"
        post["metadata"]["edited_at"] = edited
        write_jsonl(tg, [post])
        write_jsonl(web, [])
        info = build_index(index, tg, web)
        self.assertEqual(info["edited_at_guard"], 1)
        with closing(open_index(index)) as db:
            available = db.execute("SELECT available_at FROM documents").fetchone()[0]
            self.assertEqual(available, "2026-07-07T16:18:11.000000+00:00")
        self.assertEqual(build_index(frozen, tg, web, as_of=before)["chunks"], 0)

        # Original v2 snapshots stored publication even when later edits were known.
        with closing(sqlite3.connect(index)) as db, db:
            del info["edited_at_guard"]
            db.execute("UPDATE snapshot SET metadata = ?", (json.dumps(info),))
            db.execute("UPDATE documents SET available_at = published_at")
        with closing(open_index(index)) as db:
            for mode in ("bm25", "dense", "hybrid"):
                self.assertEqual(search(db, "Хаарчаана", mode=mode, index=index, as_of=before), [])
            self.assertIsNone(coverage(db, before)["telegram"]["published_at"])
            hit = search(db, "Хаарчаана", as_of=edited)[0]
            self.assertEqual(hit["id"], post["id"])
            self.assertEqual(hit["published_at"], "2026-07-07T14:11:04+00:00")
        with closing(sqlite3.connect(index)) as db, db:
            info["build_as_of"] = "2026-07-07T15:00:00.000000+00:00"
            db.execute("UPDATE snapshot SET metadata = ?", (json.dumps(info),))
        with closing(open_index(index)) as db:
            self.assertEqual(search(db, "Хаарчаана"), [])
            self.assertEqual(search(db, "Хаарчаана", as_of=OBSERVED), [])

    def test_frozen_coverage_never_uses_observations_after_build(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        tg, web, index = (folder / name for name in ("tg", "web", "index"))
        write_jsonl(tg, [telegram(1, "Экспорт вырос", "prime1")])
        write_jsonl(web, [])
        build_index(index, tg, web, as_of=PUBLISHED)
        with closing(open_index(index)) as db:
            for cutoff in (None, OBSERVED):
                marks = coverage(db, cutoff)["telegram"]
                self.assertIsNone(marks["observed_at"])
                self.assertIsNotNone(marks["published_at"])

    def test_old_frozen_index_cannot_prove_deletions_were_preserved(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        index = folder / "index"
        index.write_bytes(self.index.read_bytes())
        with closing(sqlite3.connect(index)) as db, db:
            db.row_factory = sqlite3.Row
            info = snapshot(db)
            del info["edited_at_guard"]
            corpus = info["corpora"]["telegram"]
            for updates, skipped in ((["delta"], 0), ([], 1)):
                corpus["updates"] = updates
                corpus["counts"]["after_cutoff_or_unknown"] = skipped
                info["build_as_of"] = None
                db.execute("UPDATE snapshot SET metadata=?", (json.dumps(info),))
                self.assertTrue(search(db, "Экспорт", as_of=OBSERVED))
                info["build_as_of"] = "2026-11-08T11:00:00.000000+00:00"
                db.execute("UPDATE snapshot SET metadata=?", (json.dumps(info),))
                with self.assertRaisesRegex(ValueError, "Пересоберите"):
                    search(db, "Экспорт")

    def test_first_archive_uses_publication_and_latest_trade_calendar_day(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        tg, web, index = (folder / name for name in ("tg", "web", "index"))
        post = telegram(1, "Пошлина для Telegram.", "interfaxonline")
        dated = trade(1, "Пошлина с календарной меткой.")
        dated["metadata"]["records"] = [{"dates": "2026-09-17"}]
        conflict = trade(2, "Пошлина с расхождением меток.")
        conflict["metadata"]["records"] = [
            {"dates": "2026-09-18"},
            {"dates": ""},
            {"dates": None},
            {"dates": "invalid"},
            {"dates": "2026-09-17"},
        ]
        known = trade(3, "Пошлина с подтверждённой датой публикации.")
        known["published_at"] = "2026-09-18T12:00:00Z"
        known["metadata"]["records"] = [{"dates": "2026-09-19"}]
        write_jsonl(tg, [post])
        write_jsonl(web, [dated, conflict, known])
        info = build_index(index, tg, web)
        self.assertEqual(AVAILABILITY_POLICY, "first-version-by-publication-v2")
        self.assertEqual(info["availability_policy"], AVAILABILITY_POLICY)
        with closing(open_index(index)) as db:
            self.assertEqual(
                [hit["id"] for hit in search(db, "пошлина", as_of=PUBLISHED)], [post["id"]]
            )
            self.assertIsNone(coverage(db, PUBLISHED)["telegram"]["observed_at"])
            before_end = "2026-09-17T23:59:59.999998+03:00"
            day_end = "2026-09-17T23:59:59.999999+03:00"
            self.assertEqual(search(db, "пошлина", as_of=before_end, corpus="trade"), [])
            hits = search(db, "пошлина", as_of=day_end, corpus="trade")
            self.assertEqual([hit["id"] for hit in hits], [dated["id"]])
            self.assertEqual(hits[0]["published_at"], "2026-09-17T20:59:59.999999+00:00")
            filtered = search(
                db,
                "пошлина",
                as_of="2026-09-18T23:59:59.999999+03:00",
                corpus="trade",
                publication_from="2026-09-18T00:00:00+03:00",
                publication_to="2026-09-19T00:00:00+03:00",
            )
            self.assertEqual({hit["id"] for hit in filtered}, {conflict["id"], known["id"]})
            by_id = {hit["id"]: hit for hit in filtered}
            self.assertEqual(
                by_id[conflict["id"]]["published_at"], "2026-09-18T20:59:59.999999+00:00"
            )
            self.assertEqual(
                by_id[known["id"]]["published_at"], known["published_at"].replace("Z", "+00:00")
            )

    def test_unknown_publication_uses_observation_and_no_time_stays_unavailable(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        tg, web, index = (folder / name for name in ("tg", "web", "index"))
        post = telegram(1, "Пошлина с публикацией без наблюдения.", "interfaxonline")
        post["metadata"].pop("observed_at")
        observed = trade(1, "Пошлина без даты публикации.")
        observed["metadata"]["records"] = [{"dates": "invalid"}, {"dates": None}]
        unknown = trade(2, "Пошлина без известных дат.")
        unknown["metadata"].pop("observed_at")
        write_jsonl(tg, [post])
        write_jsonl(web, [observed, unknown])
        build_index(index, tg, web)
        with closing(open_index(index)) as db:
            self.assertEqual(
                [hit["id"] for hit in search(db, "пошлина", as_of=PUBLISHED)], [post["id"]]
            )
            hits = search(db, "пошлина", as_of=OBSERVED)
            self.assertEqual({hit["id"] for hit in hits}, {post["id"], observed["id"]})
            self.assertNotIn(unknown["id"], {hit["id"] for hit in search(db, "пошлина")})

    def test_search_rejects_legacy_availability_policy(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        for policy in (None, "observed-version-v1"):
            with self.subTest(policy=policy):
                index = folder / ("missing.db" if policy is None else "legacy.db")
                index.write_bytes(self.index.read_bytes())
                with sqlite3.connect(index) as db:
                    info = snapshot(db)
                    info["availability_policy"] = policy
                    db.execute("UPDATE snapshot SET metadata = ?", (json.dumps(info),))
                with (
                    closing(open_index(index)) as db,
                    self.assertRaisesRegex(ValueError, "first-version-by-publication-v2"),
                ):
                    search(db, "пошлина", as_of=OBSERVED)

    def test_search_without_cutoff_rejects_unsupported_index_format(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        for index_format in (1, 3):
            with self.subTest(format=index_format):
                index = folder / f"format-{index_format}.db"
                index.write_bytes(self.index.read_bytes())
                with sqlite3.connect(index) as db:
                    info = snapshot(db)
                    info["format"] = index_format
                    db.execute("UPDATE snapshot SET metadata = ?", (json.dumps(info),))
                with (
                    closing(open_index(index)) as db,
                    self.assertRaisesRegex(ValueError, "first-version-by-publication-v2"),
                ):
                    search(db, "экспорт")

    def test_fusion_combines_ranks_independently_of_raw_score_scale(self):
        bm25 = {1: -3.0, 2: -1.0, 3: -0.5}
        dense = {4: 0.9, 2: 0.8, 5: 0.7}
        fused = rrf(bm25, dense)
        self.assertEqual(set(fused), {1, 2, 3, 4, 5})
        self.assertEqual(next(iter(fused)), 2)

    @unittest.skipUnless(find_spec("numpy"), "Install news-rag[semantic] for vector tests")
    def test_incremental_vectors_follow_text_across_chunk_id_changes(self):
        import numpy as np

        folder = Path(self.enterContext(TemporaryDirectory()))
        tg, web, old, new = (folder / name for name in ("tg", "web", "old", "new"))
        # Identical snippets can have different FP16 rounding in separate batches.
        write_jsonl(web, [trade(1, "Первый")])
        write_jsonl(tg, [telegram(1, "Первый", "prime1")])
        build_index(old, tg, web)
        write_jsonl(
            tg,
            [
                telegram(1, "Первый", "prime1"),
                telegram(2, "Второй", "prime1"),
                telegram(3, "Три", "prime1"),
            ],
        )
        build_index(new, tg, web)
        with (
            patch("news_rag.retrieval.load_encoder") as load,
            patch.dict("news_rag.retrieval.EMBEDDING_DIMENSIONS", {"bge-m3": 2}),
        ):
            model = load.return_value
            model.max_seq_length = 128
            model.get_embedding_dimension.return_value = 2
            model.tokenizer.side_effect = lambda texts, **kwargs: {"length": [2] * len(texts)}
            model.encode.side_effect = [np.eye(2), np.array([[0, -2], [-2, 0]])]
            model.device = "cpu"
            build_vectors(old, "bge-m3", 2, "cpu")
            self.assertEqual(model.encode.call_args.kwargs["processing_kwargs"], {})
            model.device = "mps:0"
            meta = build_vectors(new, "bge-m3", 2, "mps", previous=old)
            self.assertEqual(model.encode.call_args.args[0], ["Три", "Второй"])
            self.assertEqual(
                model.encode.call_args.kwargs["processing_kwargs"]["text"]["pad_to_multiple_of"], 32
            )
            self.assertEqual(meta["reused"], 2)
        matrix = np.load(vector_path(new, "bge-m3") / "vectors.npy")
        np.testing.assert_array_equal(matrix, [[1, 0], [-1, 0], [0, -1], [0, 1]])


if __name__ == "__main__":
    unittest.main()
