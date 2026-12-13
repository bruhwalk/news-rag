import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from news_rag import retrieval

try:
    import numpy as np
except ImportError:
    np = None


def clear_caches():
    retrieval.cached_vector_metadata.cache_clear()
    retrieval.cached_vectors.cache_clear()


@unittest.skipIf(np is None, "Install NumPy for vector tests")
class VectorFixture(unittest.TestCase):
    def setUp(self):
        clear_caches()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(clear_caches)
        self.index = Path(folder.name) / "news.sqlite3"
        self.info = {"id": "snapshot-a", "chunks": 4}
        self.path = retrieval.vector_path(self.index, "bge-m3")
        self.path.mkdir()
        self.matrix = self.path / "vectors.npy"
        self.enterContext(patch.dict(retrieval.EMBEDDING_DIMENSIONS, {"bge-m3": 2}))
        np.save(self.matrix, np.eye(4, 2, dtype=np.float32))
        self.metadata = self.path / "metadata.json"
        self.meta = dict(retrieval.model_spec("bge-m3"), index_id="snapshot-a", chunks=4)
        self.metadata.write_text(json.dumps(self.meta), encoding="utf-8")


class VectorMetadataTests(VectorFixture):
    def test_cached_metadata_still_checks_each_requested_snapshot(self):
        self.assertEqual(retrieval.check_vectors(self.index, self.info, "bge-m3"), self.path)
        for info in (dict(self.info, id="snapshot-b"), dict(self.info, chunks=5)):
            with self.subTest(info=info), self.assertRaises(ValueError):
                retrieval.check_vectors(self.index, info, "bge-m3")

    def test_atomic_metadata_replacement_invalidates_same_size_and_mtime(self):
        retrieval.check_vectors(self.index, self.info, "bge-m3")
        previous = self.metadata.stat()
        replacement = self.metadata.with_suffix(".replacement")
        invalid = dict(self.meta, revision="x" * len(self.meta["revision"]))
        replacement.write_text(json.dumps(invalid), encoding="utf-8")
        self.assertEqual(replacement.stat().st_size, previous.st_size)
        os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        replacement.replace(self.metadata)
        with self.assertRaises(ValueError):
            retrieval.check_vectors(self.index, self.info, "bge-m3")

    def test_cached_metadata_does_not_hide_deleted_artifacts(self):
        retrieval.check_vectors(self.index, self.info, "bge-m3")
        self.metadata.unlink()
        with self.assertRaises(FileNotFoundError):
            retrieval.check_vectors(self.index, self.info, "bge-m3")
        self.metadata.write_text(json.dumps(self.meta), encoding="utf-8")
        retrieval.check_vectors(self.index, self.info, "bge-m3")
        self.matrix.unlink()
        with self.assertRaises(FileNotFoundError):
            retrieval.check_vectors(self.index, self.info, "bge-m3")


class FakeEncoder:
    def get_embedding_dimension(self):
        return 2

    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0]], dtype=np.float32)


class VectorMappingTests(VectorFixture):
    def setUp(self):
        super().setUp()
        self.values = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        np.save(self.matrix, self.values, allow_pickle=False)
        self.enterContext(patch.object(retrieval, "load_encoder", return_value=FakeEncoder()))

    def search(self, eligible=(1, 2, 3, 4), first=1, last=4):
        return retrieval.dense(
            self.index, self.info, "query", 3, eligible, first, last, "bge-m3", "cpu"
        )

    def test_readonly_mapping_is_reused_with_stable_ties_and_sparse_ranges(self):
        with patch.object(np.lib.format, "open_memmap", wraps=np.lib.format.open_memmap) as load:
            self.assertEqual(list(self.search()), [1, 2, 3])
            subset = self.search(eligible=(2, 3, 4), first=2)
            self.assertEqual(list(subset), [2, 3, 4])
            self.assertEqual(list(subset.values()), [1.0, 0.0, -1.0])
            self.assertEqual(load.call_count, 1)
        mapped = retrieval.cached_vectors(
            self.matrix,
            retrieval.file_signature(self.matrix),
            self.info["id"],
            self.meta["model"],
            self.meta["revision"],
        )
        self.assertFalse(mapped.flags.writeable)
        with self.assertRaises(ValueError):
            mapped[0, 0] = 0
        np.testing.assert_array_equal(np.load(self.matrix, allow_pickle=False), self.values)

    def test_atomic_matrix_replacement_invalidates_same_path_shape_and_mtime(self):
        self.assertEqual(next(iter(self.search())), 1)
        previous = self.matrix.stat()
        replacement = self.path / "new.npy"
        changed = np.array([[0, 1], [1, 0], [-1, 0], [0, -1]], dtype=np.float32)
        np.save(replacement, changed, allow_pickle=False)
        self.assertEqual(replacement.stat().st_size, previous.st_size)
        os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        replacement.replace(self.matrix)
        self.assertEqual(next(iter(self.search())), 2)

    def test_replaced_matrix_shape_is_checked_even_after_cache_hit(self):
        self.search()
        replacement = self.path / "bad.npy"
        np.save(replacement, np.zeros((4, 3), dtype=np.float32), allow_pickle=False)
        replacement.replace(self.matrix)
        with self.assertRaisesRegex(ValueError, "размер матрицы"):
            self.search()


if __name__ == "__main__":
    unittest.main()
