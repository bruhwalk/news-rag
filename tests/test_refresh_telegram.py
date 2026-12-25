import argparse
import json
import unittest
from contextlib import closing
from importlib.util import find_spec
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
            reuse_index=None,
            from_export=None,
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
        self.until = "2026-11-09T00:00:00Z"
        self.run_export = self.enterContext(
            patch.object(refresh_telegram.subprocess, "run", side_effect=self.export)
        )
        self.enterContext(patch.object(refresh_telegram, "load_chunk_tokenizers", return_value=()))
        self.build_vectors = self.enterContext(
            patch.object(refresh_telegram, "build_vectors", side_effect=self.vectors)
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
                            "observed_at": self.until,
                        }
                    ]
                }
            )
        )

    def vectors(self, index, embedder, batch_size, device, *, previous):
        import numpy as np

        path = vector_path(index, embedder)
        path.mkdir()
        with closing(open_index(index)) as db:
            info = snapshot(db)
        np.save(path / "vectors.npy", np.eye(info["chunks"], 1024, dtype=np.float32))
        (path / "metadata.json").write_text(
            json.dumps(
                dict(
                    model_spec(embedder),
                    index_id=info["id"],
                    chunks=info["chunks"],
                )
            )
        )
        return {"chunks": info["chunks"], "reused": 0}

    @unittest.skipUnless(find_spec("numpy"), "Install NumPy for vector tests")
    def test_success_activates_index_and_vectors_with_empty_channel_watermark(self):
        refresh_telegram.refresh(self.args)
        command = self.run_export.call_args.args[0]
        self.assertLessEqual(command[command.index("--since") + 1], "2026-11-06")
        self.assertNotEqual(self.current.resolve(), self.previous.resolve())
        index = self.current.resolve() / "news.sqlite3"
        self.assertTrue((vector_path(index, "bge-m3") / "vectors.npy").is_file())
        with closing(open_index(index)) as db:
            marks = source_coverage(db, "2026-11-09T00:00:00Z")
        self.assertTrue(marks["tg:1"]["observed_at"].startswith("2026-11-09"))

    @unittest.skipUnless(find_spec("numpy"), "Install NumPy for vector tests")
    def test_from_export_replays_without_network_or_duplicate_versions(self):
        self.args.updates_dir.mkdir()
        self.args.from_export = self.args.updates_dir / "feed.jsonl"
        self.export(["--output", str(self.args.from_export)])
        self.args.from_export.write_text(self.tg.read_text())
        refresh_telegram.refresh(self.args)
        refresh_telegram.refresh(self.args)
        self.run_export.assert_not_called()
        with closing(open_index(self.current / "news.sqlite3")) as db:
            self.assertEqual(snapshot(db)["corpora"]["telegram"]["counts"]["versions"], 1)

    def test_missing_report_or_foreign_channel_cannot_activate(self):
        self.args.updates_dir.mkdir()
        self.args.from_export = self.args.updates_dir / "feed.jsonl"
        self.args.from_export.touch()
        with self.assertRaises(FileNotFoundError):
            refresh_telegram.refresh(self.args)
        self.export(["--output", str(self.args.from_export)])
        self.args.from_export.write_text(self.tg.read_text().replace("tg:1", "tg:2"))
        with self.assertRaisesRegex(ValueError, "Неожиданный канал"):
            refresh_telegram.refresh(self.args)
        self.assertEqual(self.current.resolve(), self.previous.resolve())

    @unittest.skipUnless(find_spec("numpy"), "Install NumPy for vector tests")
    def test_bad_export_never_poisons_the_next_run(self):
        for error in ("missing_report", "unexpected_channel"):

            def bad_export(command, failure=error, **kwargs):
                path = Path(command[command.index("--output") + 1])
                if failure == "missing_report":
                    path.touch()
                else:
                    self.export(command)
                    path.write_text(self.tg.read_text().replace("tg:1", "tg:2"))

            with (
                self.subTest(error=error),
                patch.object(refresh_telegram.subprocess, "run", side_effect=bad_export),
                self.assertRaises((FileNotFoundError, ValueError)),
            ):
                refresh_telegram.refresh(self.args)
            self.assertEqual(list(self.args.updates_dir.glob("*.jsonl")), [])
            self.assertEqual(list(self.args.updates_dir.glob("*.sources.json")), [])
        # A failed legacy exporter may already have left orphan files.
        (self.args.updates_dir / "unfinished.jsonl").write_text("incomplete")
        (self.args.updates_dir / "aborted.sources.json").write_text("incomplete")
        refresh_telegram.refresh(self.args)
        self.assertNotEqual(self.current.resolve(), self.previous.resolve())

    @unittest.skipUnless(find_spec("numpy"), "Install NumPy for vector tests")
    def test_loss_of_previously_activated_report_blocks_replacement(self):
        refresh_telegram.refresh(self.args)
        active = self.current.resolve()
        report = next(self.args.updates_dir.glob("*.sources.json"))
        report.rename(report.with_suffix(".saved"))
        self.until = "2026-11-10T00:00:00Z"
        with self.assertRaisesRegex(ValueError, "Потеря истории"):
            refresh_telegram.refresh(self.args)
        self.assertEqual(self.current.resolve(), active)

    @unittest.skipUnless(find_spec("numpy"), "Install NumPy for vector tests")
    def test_archive_until_is_not_replaced_by_later_text_observation(self):
        self.args.updates_dir.mkdir()
        self.args.from_export = self.args.updates_dir / "feed.jsonl"
        self.export(["--output", str(self.args.from_export)])
        self.args.from_export.write_text(
            self.tg.read_text().replace("2026-11-08", "2026-12-13").replace("tg:1:1", "tg:1:2")
        )
        refresh_telegram.refresh(self.args)
        with closing(open_index(self.current / "news.sqlite3")) as db:
            marks = source_coverage(db, "2026-12-14T00:00:00Z")
            version = db.execute("SELECT observed_at FROM documents WHERE id='tg:1:2'").fetchone()
        self.assertTrue(version[0].startswith("2026-12-13"))
        self.assertTrue(marks["tg:1"]["observed_at"].startswith("2026-11-09"))

    def test_failed_build_preserves_current_snapshot(self):
        self.build_vectors.side_effect = RuntimeError("failure")
        with self.assertRaises(RuntimeError):
            refresh_telegram.refresh(self.args)
        self.assertEqual(self.current.resolve(), self.previous.resolve())
        self.assertEqual(list(self.args.releases_dir.iterdir()), [])
