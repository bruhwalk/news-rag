"""Offline synthetic source/rubric checks, never real model or evaluation runs."""

import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import evaluate_rag_dev as evaluate


class ScorecardTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE snapshot(metadata TEXT);
            CREATE TABLE documents(version_id TEXT,id TEXT,corpus TEXT,url TEXT,source TEXT,
                published_at TEXT,observed_at TEXT,edited_at TEXT,forwarded_at TEXT,
                available_at TEXT,deleted INTEGER,searchable INTEGER);
            CREATE TABLE chunks(chunk_id INTEGER,version_id TEXT,
                start INTEGER,end INTEGER,text TEXT);
        """)
        self.db.execute(
            "INSERT INTO snapshot VALUES (?)",
            (
                json.dumps(
                    {"id": "snapshot", "format": 2, "availability_policy": "observed-version-v1"}
                ),
            ),
        )
        self.text = "Revenue was 117.9 billion rubles for 2026."
        self.add_source("v1", "doc1", 1, self.text)
        self.sources = evaluate.Sources(self.db, "snapshot")
        self.row = {
            "qid": "nr-001",
            "question": "What was revenue in 2026?",
            "as_of": "2026-11-09T01:00:00+03:00",
            "expected_action": "answer",
            "facts": [{"id": "f1", "text": "117.9 billion rubles", "evidence_sets": [["e1"]]}],
            "evidence": [
                {
                    "ref_id": "e1",
                    "version_id": "v1",
                    "start": 0,
                    "end": len(self.text),
                    "quote": self.text,
                }
            ],
        }

    def add_source(
        self,
        version,
        doc,
        chunk,
        text,
        *,
        observed="2026-11-08T20:00:00.000000+00:00",
        published="2026-03-19T12:00:00.000000+00:00",
        available=None,
        deleted=0,
    ):
        self.db.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                version,
                doc,
                "telegram",
                f"https://example.test/{doc}",
                "test-source",
                published,
                observed,
                None,
                None,
                available or observed,
                deleted,
                int(not deleted),
            ),
        )
        self.db.execute(
            "INSERT INTO chunks VALUES (?,?,?,?,?)", (chunk, version, 0, len(text), text)
        )

    def record(self, claim="Revenue was 117.9 billion rubles."):
        source, _ = self.sources.get("c1", self.row["as_of"])
        public = {
            key: value
            for key, value in source.items()
            if not key.startswith("_")
            and key not in ("deleted", "searchable", "corpus", "available_at")
        }
        response = {
            "status": "answered",
            "answer": claim,
            "claims": [{"text": claim, "evidence_ids": ["c1"]}],
            "sources": [public],
            "snapshot_id": "snapshot",
            "as_of": "2026-11-08T22:00:00+00:00",
        }
        payload = {
            "question": self.row["question"],
            "as_of": self.row["as_of"],
            "evidence": [
                {
                    key: source[key]
                    for key in ("evidence_id", "text", "source", "published_at", "forwarded_at")
                }
            ],
        }
        return {
            "response": response,
            "trace": {"generator_input": {"payload": payload}},
            "error": None,
        }

    def reviewed(self, record, row=None):
        row = row or self.row
        claims = record["response"]["claims"] if record.get("response") else []
        review = evaluate.review_template(row, claims)
        review.update(
            reviewer="synthetic-reviewer",
            origin="llm_source_review",
            notes="Synthetic source-grounded labels.",
        )
        review["facts"] = dict.fromkeys(review["facts"], "correct")
        review["claims"] = dict.fromkeys(review["claims"], "supported")
        review["criteria"] = dict.fromkeys(evaluate.CRITERIA, "pass")
        return review

    def test_structural_success_does_not_create_semantic_success(self):
        card = evaluate.evaluate_record(self.row, self.record(), self.sources)
        self.assertTrue(card["deterministic"]["pass"])
        self.assertIsNone(card["acceptable"])
        self.assertIsNone(card["answer_fact_completeness"])
        self.assertIsNone(evaluate.summarize([card])["claims"]["supported_rate"])

    def test_claim_can_reference_all_twelve_distinct_context_entries(self):
        record = self.record()
        response = record["response"]
        context = record["trace"]["generator_input"]["payload"]["evidence"]
        ids = response["claims"][0]["evidence_ids"]
        for i in range(2, 13):
            self.add_source(f"v{i}", f"doc{i}", i, self.text)
            source, issues = self.sources.get(f"c{i}", self.row["as_of"])
            self.assertFalse(issues)
            response["sources"].append({k: source[k] for k in response["sources"][0]})
            context.append({k: source[k] for k in context[0]})
            ids.append(f"c{i}")
        card = evaluate.evaluate_record(self.row, record, self.sources)
        self.assertTrue(card["deterministic"]["pass"])
        self.assertEqual(len(card["cited_excerpts"]), 12)
        context.pop()
        card = evaluate.evaluate_record(self.row, record, self.sources)
        self.assertFalse(card["deterministic"]["pass"])

    def test_unknown_citation_and_changed_url_cannot_be_reviewed_into_a_pass(self):
        record = self.record()
        record["response"]["claims"][0]["evidence_ids"] = ["c999"]
        record["response"]["sources"][0]["url"] = "https://fabricated.test/news"
        card = evaluate.evaluate_record(self.row, record, self.sources, self.reviewed(record))
        self.assertFalse(card["acceptable"])
        self.assertIn(
            "citation_outside_context", {v["code"] for v in card["deterministic"]["violations"]}
        )
        self.assertEqual(evaluate.summarize([card])["claims"]["supported_rate"], 0)
        record = self.record()
        record["response"]["sources"][0]["url"] = "https://fabricated.test/news"
        card = evaluate.evaluate_record(self.row, record, self.sources, self.reviewed(record))
        self.assertFalse(card["acceptable"])
        self.assertIn(
            "public_source_mismatch", {v["code"] for v in card["deterministic"]["violations"]}
        )

    def test_observation_controls_time_and_unknown_publication_is_allowed(self):
        self.db.execute(
            "UPDATE documents SET observed_at=?,available_at=?",
            ("2026-11-09T00:00:00.000000+00:00",) * 2,
        )
        record = self.record()
        card = evaluate.evaluate_record(self.row, record, self.sources, self.reviewed(record))
        self.assertFalse(card["acceptable"])
        self.assertIn("future_source", {v["code"] for v in card["deterministic"]["violations"]})
        self.db.execute(
            "UPDATE documents SET published_at=NULL,observed_at=?,available_at=?",
            ("2026-11-08T20:00:00.000000+00:00",) * 2,
        )
        record = self.record()
        card = evaluate.evaluate_record(self.row, record, self.sources, self.reviewed(record))
        self.assertTrue(card["acceptable"])

    def test_raw_edit_time_limits_both_original_and_corrected_v2_snapshots(self):
        info = {
            "id": "snapshot",
            "format": 2,
            "availability_policy": "first-version-by-publication-v2",
        }
        edited = "2026-07-07T16:18:11.000000+00:00"
        self.db.execute("UPDATE documents SET edited_at=?, available_at=published_at", (edited,))
        for guarded in (False, True):
            with self.subTest(guarded=guarded):
                if guarded:
                    info["edited_at_guard"] = 1
                    self.db.execute("UPDATE documents SET available_at=edited_at")
                self.db.execute("UPDATE snapshot SET metadata=?", (json.dumps(info),))
                sources = evaluate.Sources(self.db, "snapshot")
                _, issues = sources.get("c1", "2026-07-07T18:00:00+03:00")
                self.assertEqual(issues, ["future_source"])
                self.assertEqual(sources.get("c1", edited)[1], [])

    def test_frozen_revision_uses_observation_and_rejects_unsafe_legacy_builds(self):
        info = {
            "id": "snapshot",
            "format": 2,
            "availability_policy": "first-version-by-publication-v2",
            "build_as_of": self.row["as_of"],
            "corpora": {"telegram": {"updates": ["delta"], "counts": {}}},
        }
        self.db.execute("UPDATE snapshot SET metadata=?", (json.dumps(info),))
        with self.assertRaisesRegex(ValueError, "Rebuild"):
            evaluate.Sources(self.db, "snapshot")
        info["edited_at_guard"] = 1
        self.db.execute("UPDATE snapshot SET metadata=?", (json.dumps(info),))
        self.db.execute("UPDATE documents SET edited_at='2026-11-08T18:00:00.000000+00:00'")
        sources = evaluate.Sources(self.db, "snapshot")
        self.assertEqual(sources.get("c1", self.row["as_of"])[1], [])
        self.db.execute("UPDATE documents SET available_at='2026-11-08T19:00:00.000000+00:00'")
        self.assertEqual(
            sources.get("c1", self.row["as_of"])[1], ["source_availability_contract_mismatch"]
        )

    def test_superseded_version_respects_utc_cutoff(self):
        self.add_source(
            "v2", "doc1", 2, "Deleted", observed="2026-11-08T20:30:00.000000+00:00", deleted=1
        )
        _, early = self.sources.get("c1", "2026-11-08T23:15:00+03:00")
        _, late = self.sources.get("c1", self.row["as_of"])
        self.assertNotIn("superseded_source_version", early)
        self.assertIn("superseded_source_version", late)

    def test_alternative_proof_and_equivalent_units_are_not_literal_match_scored(self):
        row = copy.deepcopy(self.row)
        row["evidence"][0]["version_id"] = "another-registered-version"
        record = self.record("Revenue was 117900 million rubles.")
        card = evaluate.evaluate_record(row, record, self.sources, self.reviewed(record, row))
        self.assertEqual(card["seed_proofs_in_context"]["fraction"], 0)
        self.assertEqual(card["answer_fact_completeness"], 1)
        self.assertTrue(card["acceptable"])

    def test_masking_before_quote_preserves_seed_span_and_private_contacts_are_not_exported(self):
        text = "Email analyst@example.test. " + self.text
        self.db.execute("UPDATE chunks SET text=?,end=?", (text, len(text)))
        self.row["evidence"][0].update(start=text.index(self.text), end=len(text), quote=self.text)
        record = self.record()
        card = evaluate.evaluate_record(self.row, record, self.sources, self.reviewed(record))
        self.assertTrue(card["acceptable"])
        self.assertEqual(card["seed_proofs_in_context"]["fraction"], 1)
        self.assertNotIn("analyst@example.test", json.dumps(card["cited_excerpts"]))

    def test_expected_refusal_status_and_empty_claims_are_not_automatic_pass(self):
        row = {**self.row, "expected_action": "insufficient_evidence", "facts": [], "evidence": []}
        record = {
            "response": {
                "status": "insufficient_evidence",
                "answer": "The available sources do not establish this.",
                "claims": [],
                "sources": [],
                "snapshot_id": "snapshot",
                "as_of": self.row["as_of"],
            },
            "trace": {},
            "error": None,
        }
        card = evaluate.evaluate_record(row, record, self.sources)
        self.assertTrue(card["deterministic"]["action_match"])
        self.assertIsNone(card["acceptable"])
        review = self.reviewed(record, row)
        review["criteria"] = dict.fromkeys(evaluate.CRITERIA, "not_applicable")
        with self.assertRaises(ValueError):
            evaluate.evaluate_record(row, record, self.sources, review)

    def test_errors_remain_in_question_denominator_and_missing_answer_completeness(self):
        card = evaluate.evaluate_record(
            self.row, {"response": None, "error": {"status": 503}}, self.sources
        )
        summary = evaluate.summarize([card])
        self.assertFalse(card["acceptable"])
        self.assertEqual(summary["questions"], 1)
        self.assertEqual(summary["execution_errors"], 1)
        self.assertEqual(summary["answer_fact_completeness_macro"], 0)

    def test_review_cannot_omit_fact_or_claim_labels(self):
        record = self.record()
        review = self.reviewed(record)
        review["facts"] = {}
        with self.assertRaises(ValueError):
            evaluate.evaluate_record(self.row, record, self.sources, review)

    def test_blind_excerpt_is_public_cited_text_even_when_tampered(self):
        record = self.record()
        record["response"]["sources"][0]["text"] = "Fabricated public excerpt"
        card = evaluate.evaluate_record(self.row, record, self.sources, self.reviewed(record))
        self.assertFalse(card["acceptable"])
        self.assertEqual(card["cited_excerpts"][0]["text"], "Fabricated public excerpt")
        self.assertIn("public_source_mismatch", card["cited_excerpts"][0]["admissibility_issues"])

    def test_blind_packets_hide_condition_and_reset_prior_reviews_reproducibly(self):
        record = self.record()
        card = evaluate.evaluate_record(self.row, record, self.sources, self.reviewed(record))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = []
            for arm in ("baseline", "mvp"):
                rows = [{**card, "qid": f"nr-{i:03d}"} for i in range(1, 51)]
                path = root / f"{arm}.json"
                evaluate.write_new(
                    path,
                    {
                        "schema_version": "hw3-rag-dev-scorecard-v1",
                        "arm": arm,
                        "rows": rows,
                        "inputs": {
                            "plan_sha256": "plan",
                            "bank_manifest_sha256": "bank",
                            "index_sha256": "index",
                            "records_sha256": {row["qid"]: arm for row in rows},
                        },
                    },
                )
                paths.append(path)
            for name in ("one", "two"):
                evaluate.blind(
                    SimpleNamespace(
                        scorecards=paths, seed=7, reviewers=["a", "b", "c"], out_dir=root / name
                    )
                )
            first = (root / "one/packets/blind-001.json").read_bytes()
            self.assertEqual(first, (root / "two/packets/blind-001.json").read_bytes())
            packet = json.loads(first)
            self.assertFalse({"arm", "model", "variant", "qid", "timing", "rank"} & packet.keys())
            self.assertEqual(set(packet["review"]["criteria"].values()), {"pending"})
            self.assertIsNone(packet["review"]["reviewer"])
            assignments = evaluate.read_json(root / "one/assignments.json")
            self.assertEqual(sorted(map(len, assignments.values())), [33, 33, 34])
            self.assertNotIn("mapping", packet)
            reviews = root / "reviews"
            reviews.mkdir()
            for path in (root / "one/packets").glob("*.json"):
                value = evaluate.read_json(path)
                evaluate.write_new(
                    reviews / path.name,
                    {key: value[key] for key in ("packet_id", "packet_sha256", "review")},
                )
            evaluate.unblind(
                SimpleNamespace(
                    mapping=root / "one/private-mapping.json",
                    reviews_dir=reviews,
                    out_dir=root / "unblinded",
                )
            )
            bundle = evaluate.read_json(root / "unblinded/baseline-reviews.json")
            self.assertEqual(len(bundle["reviews"]), 50)
            self.assertEqual(bundle["plan_sha256"], "plan")
            value = evaluate.read_json(reviews / "blind-001.json")
            value["packet_sha256"] = "wrong"
            (reviews / "blind-001.json").write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                evaluate.unblind(
                    SimpleNamespace(
                        mapping=root / "one/private-mapping.json",
                        reviews_dir=reviews,
                        out_dir=root / "bad",
                    )
                )


class QuestionScopeCalibration(unittest.TestCase):
    def test_unrequested_detail_does_not_replace_the_completeness_criterion(self):
        fixture = ScorecardTests(
            methodName="test_structural_success_does_not_create_semantic_success"
        )
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        suffix = " Operating margin was 10%."
        full = fixture.text + suffix
        fixture.db.execute("UPDATE chunks SET text=?,end=?", (full, len(full)))
        fixture.row["facts"].append(
            {
                "id": "f2",
                "text": "Operating margin was 10%.",
                "evidence_sets": [["e2"]],
            }
        )
        fixture.row["evidence"].append(
            {
                "ref_id": "e2",
                "version_id": "v1",
                "start": len(fixture.text) + 1,
                "end": len(full),
                "quote": suffix.strip(),
            }
        )
        # The user asks for revenue only; the answer correctly supplies revenue.
        record = fixture.record()
        review = fixture.reviewed(record)
        review["facts"]["f2"] = "missing"
        review["criteria"]["completeness"] = "pass"
        review["notes"] = (
            "The margin is an unrequested extra gold detail; revenue answers the question."
        )
        card = evaluate.evaluate_record(fixture.row, record, fixture.sources, review)
        self.assertTrue(card["acceptable"])
        self.assertEqual(card["review"]["facts"]["f2"], "missing")
        self.assertEqual(card["answer_fact_completeness"], 0.5)
        # Now the exact same omission is essential to the expanded question.
        fixture.row["question"] = "What were revenue and operating margin in 2026?"
        record = fixture.record()
        review = fixture.reviewed(record)
        review["facts"]["f2"] = "missing"
        review["criteria"]["completeness"] = "fail"
        card = evaluate.evaluate_record(fixture.row, record, fixture.sources, review)
        self.assertFalse(card["acceptable"])
        self.assertEqual(card["answer_fact_completeness"], 0.5)


if __name__ == "__main__":
    unittest.main()
