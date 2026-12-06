"""Synthetic guards; no Torch, model weights, search or real benchmark scoring."""

import copy
import unittest
from collections import UserDict
from types import SimpleNamespace

import compare_rerankers_dev as compare


class Scores:
    def __init__(self, scores):
        self.scores = scores
        self.pairs = None

    def predict(self, pairs, **kwargs):
        self.pairs = pairs
        return self.scores


def hit(index):
    text = "42" if index == 8 else f"n{index}"
    return {
        "chunk_id": index,
        "version_id": f"v{index}",
        "id": str(index),
        "start": 0,
        "end": len(text),
        "text": text,
        "score": 1 / (60 + index + 1),
    }


class RerankerComparisonTests(unittest.TestCase):
    def test_chat_template_batchencoding_and_single_conversation_ids(self):
        wrapped = UserDict({"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]})
        self.assertEqual(compare.token_ids(wrapped), [1, 2, 3])
        self.assertEqual(compare.token_ids({"input_ids": [[1, 2, 3]]}), [1, 2, 3])
        self.assertEqual(compare.token_ids([1, 2, 3]), [1, 2, 3])
        with self.assertRaises(ValueError):
            compare.token_ids({"input_ids": [[1], [2]]})

    def test_token_preflight_detects_truncation_and_native_template_mismatch(self):
        class Array:
            def __init__(self, value):
                self.value = value

            def tolist(self):
                return self.value

        first = SimpleNamespace(
            auto_model=object(), tokenizer=lambda *args, **kwargs: {"input_ids": [1, 2, 3]}
        )
        model = SimpleNamespace(
            children=lambda: iter([first]),
            max_length=4,
            prompts={},
            default_prompt_name=None,
            preprocess=lambda pairs, prompt: {
                "input_ids": Array([[1, 2, 3]]),
                "attention_mask": Array([[1, 1, 1]]),
            },
        )
        prepared = [({"qid": "synthetic", "question": "q"}, {}, [hit(0)])]
        self.assertEqual(compare.token_preflight(prepared, model, "bge-m3")["truncated_pairs"], [])
        model.max_length = 2
        self.assertEqual(
            len(compare.token_preflight(prepared, model, "bge-m3")["truncated_pairs"]), 1
        )
        model.max_length = 4
        model.preprocess = lambda pairs, prompt: {
            "input_ids": Array([[9, 2, 3]]),
            "attention_mask": Array([[1, 1, 1]]),
        }
        self.assertEqual(
            len(compare.token_preflight(prepared, model, "bge-m3")["native_template_mismatches"]), 1
        )

    def test_stable_ties_and_no_mutation_or_gold_in_model_input(self):
        hits = [hit(0), hit(1)]
        original = copy.deepcopy(hits)
        model = Scores([0.5, 0.5])
        ordered = compare.score_candidates("Question", hits, model)
        self.assertEqual([h["chunk_id"] for h in ordered], [0, 1])
        self.assertEqual(hits, original)
        self.assertEqual(model.pairs, [("Question", h["text"]) for h in hits])

    def test_invalid_scores_fail_closed_and_empty_pool_does_not_call_model(self):
        for values in [[float("nan")], []]:
            with self.assertRaises(ValueError):
                compare.score_candidates("q", [hit(0)], Scores(values))
        self.assertEqual(compare.score_candidates("q", [], None), [])

    def test_reordering_preserves_top20_evidence_but_can_change_context(self):
        hits = [hit(i) for i in range(20)]
        row = {
            "expected_action": "answer",
            "evidence": [{"ref_id": "e1", "version_id": "v8", "start": 0, "end": 2, "quote": "42"}],
            "facts": [{"id": "f1", "evidence_sets": [["e1"]]}],
        }
        before = compare.base.diagnostic(
            row, hits, list(compare.rag.select_context(hits, 8, 17000).values())
        )
        ranked = compare.score_candidates(
            "q", hits, Scores([1 if i == 8 else 0 for i in range(20)])
        )
        after = compare.base.diagnostic(
            row, ranked, list(compare.rag.select_context(ranked, 8, 17000).values())
        )
        self.assertEqual(before["coverage"]["20"], after["coverage"]["20"])
        self.assertEqual(before["coverage"]["context"]["fact_ids"], [])
        self.assertEqual(after["coverage"]["context"]["fact_ids"], ["f1"])

    def test_qwen_adapter_requires_causal_head_template_and_yes_no_scoring(self):
        tokenizer = SimpleNamespace(
            chat_template="query document instruction yes no",
            convert_tokens_to_ids=lambda token: {"yes": 1, "no": 2}[token],
        )
        transformer = SimpleNamespace(
            tokenizer=tokenizer,
            transformer_task="text-generation",
            auto_model=type(
                "Qwen3ForCausalLM", (), {"config": SimpleNamespace(_attn_implementation="eager")}
            )(),
        )
        logit = type("LogitScore", (), {"true_token_id": 1, "false_token_id": 2})()
        model = SimpleNamespace(
            children=lambda: iter([transformer, logit]),
            device="cpu",
            parameters=lambda: iter([SimpleNamespace(dtype="torch.float32")]),
            default_prompt_name="query",
            prompts={"query": compare.INSTRUCTION},
            max_length=32768,
        )
        self.assertEqual(
            compare.model_details(model, "qwen3-0.6b")["score_adapter"]["type"],
            "yes-minus-no logits",
        )
        transformer.auto_model = type("Qwen3ForSequenceClassification", (), {})()
        with self.assertRaises(ValueError):
            compare.model_details(model, "qwen3-0.6b")


if __name__ == "__main__":
    unittest.main()
