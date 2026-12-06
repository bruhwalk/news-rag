"""Offline checks for frozen splits, temporal evidence and multi-chunk proofs."""

import copy
import unittest

import prepare_benchmark as prep


def pair(qid="nr-001", split="dev"):
    question = {"qid": qid, "question": f"Question {qid}", "as_of": prep.NEW_AS_OF, "split": split}
    gold = {
        "qid": qid,
        "event": qid,
        "split_group": qid,
        "kind": "fact",
        "topic": "trade",
        "expected_action": "answer",
        "facts": [{"id": "f1", "text": "42 tonnes", "evidence_sets": [["e1"]]}],
        "evidence": [
            {
                "ref_id": "e1",
                "id": qid,
                "url": "https://example.org/" + qid,
                "version_id": qid,
                "start": 0,
                "end": 9,
                "quote": "42 tonnes",
                "available_at": prep.NEW_AS_OF,
                "corpus": "telegram",
            }
        ],
    }
    return question, gold


class PreparationTests(unittest.TestCase):
    def test_exact_quote_coverage_allows_only_whitespace_gaps(self):
        ref = {"start": 0, "end": 10, "quote": "42\n tonnes"}
        chunks = [
            {"chunk_id": 1, "start": 0, "end": 2, "text": "42"},
            {"chunk_id": 2, "start": 4, "end": 10, "text": "tonnes"},
        ]
        self.assertEqual(prep.cover_quote(ref, chunks), [1, 2])
        for bad in [chunks[:1], [{**chunks[1], "text": "xxxxxx"}]]:
            with self.assertRaises(ValueError):
                prep.cover_quote(ref, bad)
        whole = {"chunk_id": 3, "start": 0, "end": 10, "text": ref["quote"]}
        self.assertEqual(prep.cover_quote(ref, [*chunks, whole]), [3])

    def test_corrections_refuse_unknown_ids_fields_and_id_mutations(self):
        question, gold = pair()
        for correction in [
            {"questions": {"nr-999": {"question": "x"}}},
            {"gold": {"nr-001": {"arbitrary": 1}}},
            {"questions": {"nr-001": {"qid": "nr-002"}}},
        ]:
            with self.assertRaises(ValueError):
                prep.apply_corrections({"nr-001": question}, {"nr-001": gold}, correction)
        updated = {"nr-001": copy.deepcopy(gold)}
        prep.apply_corrections(
            {"nr-001": question}, updated, {"gold": {"nr-001": {"expected_action": "invalid"}}}
        )
        with self.assertRaises(ValueError):
            prep.validate_record(question, updated["nr-001"])

    def test_gold_refuses_future_evidence_naive_time_and_distractor_proof(self):
        question, gold = pair()
        prep.validate_record(question, gold)
        for mutated in ["2026-11-09T01:00:01+03:00", "2026-11-08T00:00:00"]:
            gold["evidence"][0]["available_at"] = mutated
            with self.assertRaises(ValueError):
                prep.validate_record(question, gold)
        question, gold = pair()
        gold["distractors"] = [{**gold["evidence"][0], "ref_id": "d1"}]
        gold["facts"][0]["evidence_sets"] = [["d1"]]
        with self.assertRaises(ValueError):
            prep.validate_record(question, gold)

    def test_test_is_disjoint_from_reserve_and_auxiliary(self):
        pairs = [pair("nr-001", "dev"), pair("nr-002", "test"), pair("nr-003", "reserve")]
        questions = {q["qid"]: q for q, _ in pairs}
        gold = {g["qid"]: g for _, g in pairs}
        self.assertEqual(prep.leakage_report(questions, gold, {}, {}), [])
        auxiliary = {"external:1": {("event", "nr-002")}}
        with self.assertRaises(ValueError):
            prep.leakage_report(questions, gold, auxiliary, {})
        gold["nr-003"]["evidence"][0]["id"] = "nr-002"
        with self.assertRaises(ValueError):
            prep.leakage_report(questions, gold, {}, {})

    def test_quarantine_requires_explicit_correction(self):
        q1, g1 = pair()
        q2, g2 = pair("nr-068", "reserve")
        group = "china-us-trade-2026-jan-may-updates"
        g1["split_group"] = g2["split_group"] = group
        g2["notes"] = "Conservative release-family quarantine"
        questions, gold = {q["qid"]: q for q in [q1, q2]}, {g["qid"]: g for g in [g1, g2]}
        with self.assertRaises(ValueError):
            prep.leakage_report(questions, gold, {}, {})
        correction = {
            "questions": {"nr-068": {"split": "reserve"}},
            "gold": {"nr-068": {"split_group": group}},
        }
        self.assertEqual(len(prep.leakage_report(questions, gold, {}, correction)), 1)


if __name__ == "__main__":
    unittest.main()
