import argparse
import json
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from news_rag.retrieval import model_spec, open_index, snapshot, source_coverage, vector_path
from scripts import refresh_telegram


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.tg, self.trade = self.root / "tg.jsonl", self.root / "trade.jsonl"
        self.tg.write_text(
            json.dumps(
                {
                    "id": "tg:1:1",
                    "source": "tg:1",
                    "url": "https://t.me/example/1",
                    "text": "Экспорт вырос.",
                    "published_at": "2026-11-07T00:00:00Z",
                    "language": None,
                    "metadata": {"observed_at": "2026-11-08T00:00:00Z"},
                }
            )
            + "\n"
        )
        self.trade.write_text("")
        self.previous = self.root / "previous"
        self.previous.mkdir()
        self.current = self.root / "current"
        self.current.symlink_to(self.previous, target_is_directory=True)
        self.args = argparse.Namespace(
            channels=[-1001],
            overlap_days=7,
            session=self.root / "session",
            updates_dir=self.root / "updates",
            releases_dir=self.root / "releases",
            current=self.current,
            telegram=self.tg,
            trade=self.trade,
            embedder="bge-m3",
            batch_size=2,
            device="cpu",
        )

    def export(self, command, **kwargs):
        self.assertTrue(all(isinstance(value, str) for value in command))
        path = Path(command[command.index("--output") + 1])
        path.write_text("")
        path.with_suffix(".sources.json").write_text(
            json.dumps(
                {
                    "sources": [
                        {
                            "source": "tg:1",
                            "corpus": "telegram",
                            "observed_at": "2026-11-09T00:00:00Z",
                        }
                    ]
                }
            )
        )

    def vectors(self, index, embedder, batch_size, device):
        path = vector_path(index, embedder)
        path.mkdir()
        (path / "vectors.npy").touch()
        with closing(open_index(index)) as db:
            info = snapshot(db)
        (path / "metadata.json").write_text(
            json.dumps(
                dict(
                    model_spec(embedder),
                    index_id=info["id"],
                    chunks=info["chunks"],
                )
            )
        )

    def test_success_activates_index_and_vectors_with_empty_channel_watermark(self):
        with (
            patch.object(refresh_telegram.subprocess, "run", side_effect=self.export),
            patch.object(refresh_telegram, "load_chunk_tokenizers", return_value=()),
            patch.object(refresh_telegram, "build_vectors", side_effect=self.vectors),
        ):
            refresh_telegram.refresh(self.args)
        self.assertNotEqual(self.current.resolve(), self.previous.resolve())
        index = self.current.resolve() / "news.sqlite3"
        self.assertTrue((vector_path(index, "bge-m3") / "vectors.npy").is_file())
        with closing(open_index(index)) as db:
            marks = source_coverage(db, "2026-11-09T00:00:00Z")
        self.assertTrue(marks["tg:1"]["observed_at"].startswith("2026-11-09"))

    def test_failed_build_preserves_current_snapshot(self):
        with (
            patch.object(refresh_telegram.subprocess, "run", side_effect=self.export),
            patch.object(refresh_telegram, "load_chunk_tokenizers", return_value=()),
            patch.object(refresh_telegram, "build_vectors", side_effect=RuntimeError("failure")),
            self.assertRaises(RuntimeError),
        ):
            refresh_telegram.refresh(self.args)
        self.assertEqual(self.current.resolve(), self.previous.resolve())
        self.assertEqual(list(self.args.releases_dir.iterdir()), [])
