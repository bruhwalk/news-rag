import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

from news_rag.retrieval import EMBEDDERS, cached_encoder


class ModelLoadingTests(unittest.TestCase):
    def setUp(self):
        cached_encoder.cache_clear()
        self.addCleanup(cached_encoder.cache_clear)
        self.factory = Mock()
        module = ModuleType("sentence_transformers")
        module.SentenceTransformer = self.factory
        self.enterContext(patch.dict(sys.modules, {"sentence_transformers": module}))

    def load(self, name="bge-m3", revision=None):
        model, pinned_revision, *_ = EMBEDDERS[name]
        return cached_encoder(model, revision or pinned_revision, "cpu")

    def test_pinned_bge_uses_weights_only_with_remote_code_disabled(self):
        self.load()
        options = self.factory.call_args.kwargs
        self.assertEqual(options["revision"], EMBEDDERS["bge-m3"][1])
        self.assertFalse(options["trust_remote_code"])
        self.assertEqual(options["model_kwargs"], {"use_safetensors": False, "weights_only": True})

    def test_other_models_and_unpinned_bge_keep_safetensors(self):
        for name, revision in [("e5-small", None), ("e5-base", None), ("bge-m3", "unapproved")]:
            with self.subTest(name=name, revision=revision):
                self.load(name, revision)
                self.assertEqual(
                    self.factory.call_args.kwargs["model_kwargs"], {"use_safetensors": True}
                )
                self.assertFalse(self.factory.call_args.kwargs["trust_remote_code"])

    def test_cache_miss_does_not_weaken_deserialization(self):
        model = object()
        self.factory.side_effect = [OSError("not cached"), model]
        self.assertIs(self.load(), model)
        self.assertEqual(self.factory.call_count, 2)
        for call in self.factory.call_args_list:
            self.assertEqual(
                call.kwargs["model_kwargs"], {"use_safetensors": False, "weights_only": True}
            )
            self.assertFalse(call.kwargs["trust_remote_code"])
        self.assertTrue(self.factory.call_args_list[0].kwargs["local_files_only"])

    def test_unsafe_or_unsupported_checkpoint_error_is_not_retried(self):
        self.factory.side_effect = ValueError("unsupported weights-only deserialization")
        with self.assertRaisesRegex(ValueError, "weights-only"):
            self.load()
        self.factory.assert_called_once()
