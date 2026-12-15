"""Protect frozen splits and temporal gold while migrating the dev date policy."""

import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import prepare_benchmark as prep
import revalidate_dev_dates as rev

INFO = {
    "format": 2,
    "availability_policy": rev.POLICY,
    "build_as_of": None,
    "corpora": ["telegram"],
}


def fixture(available="2026-01-01T00:00:00.000000+00:00"):
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE documents (
        version_id TEXT, id TEXT, url TEXT, corpus TEXT, published_at TEXT,
        observed_at TEXT, available_at TEXT, searchable INTEGER,
        deleted INTEGER, edited_at TEXT)""")
    db.execute(
        "CREATE TABLE chunks (version_id TEXT,chunk_id INTEGER,start INTEGER,end INTEGER,text TEXT)"
    )
    db.execute(
        "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,NULL)",
        (
            "v1",
            "doc1",
            "https://example.org/1",
            "telegram",
            "2026-01-01T00:00:00.000000+00:00",
            "2026-11-01T00:00:00.000000+00:00",
            available,
            1,
            0,
        ),
    )
    db.execute("INSERT INTO chunks VALUES ('v1',1,0,9,'42 tonnes')")
    question = {
        "qid": "nr-001",
        "question": "How many tonnes?",
        "split": "dev",
        "as_of": "2026-12-01T00:00:00+00:00",
    }
    ref = {
        "ref_id": "e1",
        "id": "doc1",
        "url": "https://example.org/1",
        "corpus": "telegram",
        "version_id": "v1",
        "chunk_id": 1,
        "chunk_ids": [1],
        "start": 0,
        "end": 9,
        "quote": "42 tonnes",
        "published_at": "2026-01-01T00:00:00.000000+00:00",
        "observed_at": "2026-11-01T00:00:00.000000+00:00",
        "available_at": "2026-11-01T00:00:00.000000+00:00",
    }
    gold = {
        "qid": "nr-001",
        "expected_action": "answer",
        "event": "tonnes-event",
        "split_group": "tonnes-group",
        "kind": "numeric",
        "topic": "trade",
        "facts": [{"id": "f1", "text": "42 tonnes", "evidence_sets": [["e1"]]}],
        "evidence": [ref],
    }
    return db, question, gold


class DateRevalidationTests(unittest.TestCase):
    def test_protected_lines_keep_spaces_crlf_and_blank_lines(self):
        rows = [
            {"qid": "nr-001", "split": "dev"},
            {"qid": "nr-002", "split": "test"},
            {"qid": "nr-003", "split": "reserve"},
        ]
        blob = b"\r\n" + b"\r\n".join(json.dumps(row).encode() + b"  " for row in rows) + b"\r\n"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "questions.jsonl"
            path.write_bytes(blob)
            before, lines, by_id = rev.raw_rows(path)
            result = rev.replace_dev_lines(lines, {"nr-001": {**rows[0], "changed": True}})
            path.write_bytes(result)
            after, _, after_by_id = rev.raw_rows(path)
        self.assertEqual(by_id["nr-002"], after_by_id["nr-002"])
        self.assertEqual(by_id["nr-003"], after_by_id["nr-003"])
        self.assertTrue(result.startswith(b"\r\n"))
        self.assertNotEqual(by_id["nr-001"], after_by_id["nr-001"])
        self.assertEqual(
            rev.protected_hashes(before, by_id, by_id),
            rev.protected_hashes(after, after_by_id, after_by_id),
        )

    def test_protected_metadata_is_validated_without_rewriting(self):
        db, q, g = fixture()
        original = copy.deepcopy(g)
        documents, chunks = prep.reference_versions(db, {q["qid"]: g})
        refs, excluded = rev.remap_and_check(db, INFO, q, g, documents, chunks, protected=True)
        self.assertEqual(g, original)
        self.assertEqual(excluded, [])
        self.assertEqual(refs[0]["available_at"], "2026-01-01T00:00:00.000000+00:00")
        self.assertTrue(refs[0]["sql_visible"])
        db.close()

    def test_protected_ref_cannot_become_later_or_change_chunk_ids(self):
        db, q, g = fixture()
        documents, chunks = prep.reference_versions(db, {q["qid"]: g})
        g["evidence"][0]["available_at"] = "2025-01-01T00:00:00+00:00"
        with self.assertRaisesRegex(ValueError, "became available later"):
            rev.remap_and_check(db, INFO, q, g, documents, chunks, protected=True)
        g["evidence"][0]["available_at"] = "2026-11-01T00:00:00+00:00"
        g["evidence"][0]["chunk_ids"] = [99]
        with self.assertRaisesRegex(ValueError, "chunk coordinates changed"):
            rev.remap_and_check(db, INFO, q, g, documents, chunks, protected=True)
        db.close()

    def test_required_historical_fact_must_be_sql_visible_no_automatic_downgrade(self):
        db, q, g = fixture()
        q["as_of"] = "2025-12-31T23:59:59+00:00"
        documents, chunks = prep.reference_versions(db, {q["qid"]: g})
        with self.assertRaisesRegex(ValueError, "Required dev evidence is not SQL-visible"):
            rev.remap_and_check(db, INFO, q, g, documents, chunks)
        self.assertEqual(g["expected_action"], "answer")
        db.close()

    def test_negative_requires_nonempty_past_and_unavailable_release(self):
        db, q, g = fixture()
        q["as_of"] = "2025-12-31T23:59:59+00:00"
        documents, chunks = prep.reference_versions(db, {q["qid"]: g})
        with self.assertRaisesRegex(ValueError, "empty corpus"):
            rev.future_release_check(db, INFO, q, g, documents, chunks)
        db.execute(
            "INSERT INTO documents VALUES ('past','past','https://example.org/past','telegram','2025-01-01T00:00:00+00:00','2026-11-01T00:00:00+00:00','2025-01-01T00:00:00+00:00',1,0,NULL)"
        )
        rows = rev.future_release_check(db, INFO, q, g, documents, chunks)
        self.assertFalse(rows[0]["sql_visible"])
        q["as_of"] = "2026-01-02T00:00:00+00:00"
        with self.assertRaisesRegex(ValueError, "Future release is available"):
            rev.future_release_check(db, INFO, q, g, documents, chunks)
        db.close()

    def test_first_text_cannot_supply_a_fact_before_its_known_edit(self):
        db, q, _ = fixture()
        self.addCleanup(db.close)
        db.execute("UPDATE documents SET edited_at='2026-09-10T12:00:00.000000+00:00'")
        q["as_of"] = "2026-09-10T11:59:59+00:00"
        self.assertEqual(rev.allowed(db, INFO, q, version_id="v1"), 0)
        q["as_of"] = "2026-09-10T12:00:00+00:00"
        self.assertEqual(rev.allowed(db, INFO, q, version_id="v1"), 1)

    def test_sql_guard_uses_latest_available_version(self):
        db, q, g = fixture()
        db.execute(
            "INSERT INTO documents VALUES ('v2','doc1','https://example.org/1','telegram','2026-01-01T00:00:00+00:00','2026-11-02T00:00:00+00:00','2026-11-02T00:00:00+00:00',1,0,NULL)"
        )
        q["as_of"] = "2026-11-01T12:00:00+00:00"
        self.assertEqual(rev.allowed(db, INFO, q, version_id="v1"), 1)
        q["as_of"] = "2026-11-03T00:00:00+00:00"
        self.assertEqual(rev.allowed(db, INFO, q, version_id="v1"), 0)
        self.assertEqual(rev.allowed(db, INFO, q, version_id="v2"), 1)
        db.close()

    def test_exact_quote_mismatch_fails_even_when_dates_allow_it(self):
        db, q, g = fixture()
        db.execute("UPDATE chunks SET text='43 tonnes'")
        documents, chunks = prep.reference_versions(db, {q["qid"]: g})
        with self.assertRaisesRegex(ValueError, "Quote does not match"):
            rev.remap_and_check(db, INFO, q, g, documents, chunks)
        db.close()

    def test_missing_or_ambiguous_reviewed_source_quote_is_rejected(self):
        ref = {"version_id": "v", "id": "doc"}
        chunks = {"v": [{"start": 0, "text": "one source quote"}]}
        self.assertEqual(rev.source_span(ref, "source", chunks)["start"], 4)
        with self.assertRaisesRegex(ValueError, "absent or ambiguous"):
            rev.source_span(ref, "invented", chunks)
        chunks["v"].append({"start": 50, "text": "another source quote"})
        with self.assertRaisesRegex(ValueError, "absent or ambiguous"):
            rev.source_span(ref, "source", chunks)

    def test_existing_output_fails_before_reading_any_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            with self.assertRaises(FileExistsError):
                rev.revalidate(path / "missing", path / "missing", path / "missing", path)


if __name__ == "__main__":
    unittest.main()
