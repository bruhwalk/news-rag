"""Synthetic loader guards for the detected Qwen MPS SDPA failure; never load Torch/models."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from news_rag import rag


class CrossEncoderConfigurationTests(unittest.TestCase):
    def setUp(self):
        rag.cross_encoder.cache_clear()
        self.addCleanup(rag.cross_encoder.cache_clear)
        self.constructor = Mock(return_value=object())
        self.enterContext(
            patch.dict(
                "sys.modules",
                {"sentence_transformers": SimpleNamespace(CrossEncoder=self.constructor)},
            )
        )

    def test_qwen_uses_pinned_float32_eager_without_remote_code(self):
        rag.cross_encoder("qwen3-0.6b")
        model, revision = rag.RERANKERS["qwen3-0.6b"]
        self.constructor.assert_called_once_with(
            model,
            local_files_only=True,
            revision=revision,
            trust_remote_code=False,
            model_kwargs={
                "use_safetensors": True,
                "dtype": "float32",
                "attn_implementation": "eager",
            },
        )

    def test_bge_keeps_its_original_native_loader_options(self):
        rag.cross_encoder("bge-m3")
        model, revision = rag.RERANKERS["bge-m3"]
        self.constructor.assert_called_once_with(
            model,
            local_files_only=True,
            revision=revision,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )

    def test_oserror_fallback_keeps_the_same_pinned_stable_qwen_configuration(self):
        expected = object()
        self.constructor.side_effect = [OSError("synthetic cache miss"), expected]
        self.assertIs(rag.cross_encoder("qwen3-0.6b"), expected)
        self.assertEqual(self.constructor.call_count, 2)
        local, fallback = self.constructor.call_args_list
        self.assertTrue(local.kwargs["local_files_only"])
        self.assertNotIn("local_files_only", fallback.kwargs)
        self.assertEqual(local.args, fallback.args)
        self.assertEqual(
            {key: value for key, value in local.kwargs.items() if key != "local_files_only"},
            fallback.kwargs,
        )
        self.assertEqual(
            fallback.kwargs["model_kwargs"],
            {"use_safetensors": True, "dtype": "float32", "attn_implementation": "eager"},
        )


if __name__ == "__main__":
    unittest.main()
