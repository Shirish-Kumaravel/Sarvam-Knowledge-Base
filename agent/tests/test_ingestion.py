"""Verify document identity, list-based batches, file parsing, and atomic writes.

The tests use the public ingestion API and actual database reads. This checks the
saved data model rather than a second implementation of its storage functions.
"""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from agent import create_instance


class IngestionTests(unittest.TestCase):
    """Keep source identity and ingestion history separate and reproducible."""

    def setUp(self):
        """Create one isolated instance for each ingestion scenario."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.agent = create_instance(instances_dir=self.root / "instances")
        self.addCleanup(self.agent.close)
        self.database = self.agent.path / "source.sqlite3"

    def batch_rows(self):
        """Read the one stored copy of batch membership directly from SQLite."""
        with closing(sqlite3.connect(self.database)) as db:
            return [{"batch_id": batch_id, "ingested_at": timestamp, "document_ids": json.loads(ids)}
                    for batch_id, timestamp, ids in db.execute("SELECT * FROM batches ORDER BY rowid")]

    def test_hashes_exact_body_and_metadata_while_discarding_supplier_fields(self):
        """Keep source content and nested metadata, but never save supplier-only fields."""
        sentinel = "UPSTREAM-ID-AND-EXTRA-METADATA-MUST-NOT-BE-SAVED"
        records = [{"body": "Résumé\r\n  你好  ",
                    "metadata": {"url": "https://example.invalid/é", "author": None,
                                 "published_at": "2023-11-27T08:45:59+00:00",
                                 "details": {"topics": ["one", "two"], "active": True}},
                    "docid": sentinel, "source_docids": [sentinel], "answer": sentinel,
                    "url": sentinel},
                   {"body": "ab", "metadata": {"url": "c"}},
                   {"body": "a", "metadata": {"url": "bc"}}]
        result = self.agent.ingest(records)
        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute("SELECT docid, body, metadata, document_sha256 FROM documents ORDER BY rowid").fetchall()
            database_dump = "\n".join(db.iterdump())
        self.assertEqual([row[0] for row in rows], ["doc-000001", "doc-000002", "doc-000003"])
        for raw, saved, (docid, body, metadata_json, digest) in zip(records, result["documents"], rows):
            metadata = json.loads(metadata_json)
            self.assertEqual((body, metadata), (raw["body"], raw["metadata"]))
            serialized = json.dumps({"body": body, "metadata": metadata}, sort_keys=True,
                                    ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            self.assertEqual(digest, hashlib.sha256(serialized.encode("utf-8")).hexdigest())
            self.assertEqual(set(saved), {"docid", "metadata", "document_sha256", "batches"})
            self.assertEqual(saved["metadata"], metadata)
        self.assertNotEqual(rows[1][3], rows[2][3])
        self.assertNotIn(sentinel, database_dump)
        self.assertNotIn(sentinel, json.dumps(result))
        self.assertNotIn(sentinel, (self.agent.path / "logs/events.jsonl").read_text())

    def test_nested_metadata_key_order_does_not_change_document_identity(self):
        """Object order is irrelevant, including objects nested inside metadata arrays."""
        first = self.agent.ingest([{
            "body": "The unchanged source",
            "metadata": {"title": "Title", "details": {"z": 2, "a": 1},
                         "items": [{"left": True, "right": None}]},
        }])
        fingerprint = self.agent.corpus_fingerprint
        reordered = self.agent.ingest([{
            "metadata": {"items": [{"right": None, "left": True}],
                         "details": {"a": 1, "z": 2}, "title": "Title"},
            "body": "The unchanged source",
        }])
        self.assertEqual((reordered["added"], reordered["reingested"]), (0, 1))
        self.assertEqual(reordered["documents"][0]["docid"], first["documents"][0]["docid"])
        self.assertEqual(reordered["documents"][0]["document_sha256"],
                         first["documents"][0]["document_sha256"])
        self.assertEqual(self.agent.corpus_fingerprint, fingerprint)
        self.assertEqual(len(reordered["documents"][0]["batches"]), 2)

    def test_changed_body_or_metadata_values_preserve_separate_source_versions(self):
        """Dates, URLs, optional fields, array order, and value types all affect identity."""
        metadata = {"title": "Announcement", "source": "News outlet", "author": None,
                    "published_at": "2023-11-27T08:45:59+00:00",
                    "url": "https://example.invalid/original", "topics": ["A", "B"], "edition": 1}
        variants = [
            {"body": "Original body", "metadata": metadata},
            {"body": "Changed body", "metadata": metadata},
            {"body": "Original body", "metadata": dict(metadata, published_at="2023-11-28T08:45:59+00:00")},
            {"body": "Original body", "metadata": dict(metadata, url="https://example.invalid/updated")},
            {"body": "Original body", "metadata": dict(metadata, topics=["B", "A"])},
            {"body": "Original body", "metadata": dict(metadata, edition="1")},
            {"body": "Original body", "metadata": {key: value for key, value in metadata.items() if key != "author"}},
        ]
        result = self.agent.ingest(variants)
        self.assertEqual((result["added"], result["reingested"]), (len(variants), 0))
        self.assertEqual(len({record["docid"] for record in result["documents"]}), len(variants))
        self.assertEqual(len({record["document_sha256"] for record in result["documents"]}), len(variants))
        with closing(sqlite3.connect(self.database)) as db:
            saved = db.execute("SELECT body, metadata FROM documents ORDER BY rowid").fetchall()
        self.assertEqual([{"body": body, "metadata": json.loads(value)} for body, value in saved], variants)

    def test_non_json_metadata_is_rejected_without_coercion_or_partial_ingestion(self):
        """Reject values JSON cannot faithfully preserve before saving any batch records."""
        invalid_metadata = [
            None, [], "not an object", 123,
            {"nested": {"value": float("nan")}}, {"value": float("inf")},
            {"value": -float("inf")}, {"value": ("tuple",)},
            {"value": {"set-item"}}, {"value": datetime.now(timezone.utc)},
            {1: "integer key"}, {"nested": [{1: "nested integer key"}]},
        ]
        for metadata in invalid_metadata:
            with self.subTest(metadata=repr(metadata)), self.assertRaises(ValueError):
                self.agent.ingest([{"body": "Must not be saved"}, {"body": "Other", "metadata": metadata}])
            self.assertEqual(self.agent.document_count, 0)
            self.assertEqual(self.batch_rows(), [])

    def test_repeated_inputs_reuse_documents_but_create_a_new_batch(self):
        """Counts follow input records; membership lists contain each internal ID once."""
        record = {"body": "One source", "metadata": {"url": "source-address"}}
        first = self.agent.ingest([record])
        fingerprint = self.agent.corpus_fingerprint
        second = self.agent.ingest([dict(record, docid="another-supplier-id"), record])
        self.assertEqual((second["added"], second["reingested"], second["document_count"]), (0, 2, 1))
        self.assertEqual(second["batch"]["batch_id"], "batch-000002")
        self.assertEqual(second["batch"]["document_ids"], ["doc-000001"])
        self.assertEqual([item["docid"] for item in second["documents"]], ["doc-000001", "doc-000001"])
        self.assertEqual(self.agent.corpus_fingerprint, fingerprint)
        self.assertEqual(self.batch_rows(), [first["batch"], second["batch"]])
        self.assertEqual(len(second["documents"][0]["batches"]), 2)
        self.assertEqual(second["documents"][0]["document_sha256"],
                         first["documents"][0]["document_sha256"])

    def test_duplicate_within_first_batch_gets_one_document_and_unique_membership(self):
        """A document repeated in its first call is stored once, in first-seen order."""
        result = self.agent.ingest([{"body": "A"}, {"body": "B"}, {"body": "A"}])
        self.assertEqual((result["added"], result["reingested"], result["document_count"]), (2, 1, 2))
        self.assertEqual(result["batch"]["document_ids"], ["doc-000001", "doc-000002"])
        self.assertEqual([item["docid"] for item in result["documents"]],
                         ["doc-000001", "doc-000002", "doc-000001"])

    def test_modified_file_and_same_text_elsewhere_create_new_documents(self):
        """Changing either text or source preserves the previous version and creates another."""
        source = self.root / "notes.txt"
        source.write_text("Budget is 100.", encoding="utf-8")
        first = self.agent.ingest_file(source)["documents"][0]
        source.write_text("Budget is 200.", encoding="utf-8")
        changed = self.agent.ingest_file(source)["documents"][0]
        another_source = self.root / "copy.txt"
        another_source.write_bytes(source.read_bytes())
        copied = self.agent.ingest_file(another_source)["documents"][0]
        self.assertEqual([first["docid"], changed["docid"], copied["docid"]],
                         ["doc-000001", "doc-000002", "doc-000003"])
        self.assertEqual(first["metadata"]["url"], changed["metadata"]["url"])
        self.assertNotEqual(changed["metadata"]["url"], copied["metadata"]["url"])
        self.assertEqual(len({item["document_sha256"] for item in [first, changed, copied]}), 3)
        with closing(sqlite3.connect(self.database)) as db:
            self.assertEqual([row[0] for row in db.execute("SELECT body FROM documents ORDER BY rowid")],
                             ["Budget is 100.", "Budget is 200.", "Budget is 200."])

    def test_single_multi_and_empty_calls_each_have_one_timestamped_batch(self):
        """Batch creation does not depend on how many documents the call supplies."""
        single = self.agent.ingest([{"body": "A"}])
        multi = self.agent.ingest([{"body": "A"}, {"body": "B"}])
        fingerprint = self.agent.corpus_fingerprint
        empty = self.agent.ingest([])
        self.assertEqual(self.batch_rows(), [single["batch"], multi["batch"], empty["batch"]])
        self.assertEqual(empty["batch"]["document_ids"], [])
        self.assertEqual(empty["documents"], [])
        self.assertEqual((empty["added"], empty["reingested"]), (0, 0))
        self.assertEqual(self.agent.corpus_fingerprint, fingerprint)
        for batch in self.batch_rows():
            timestamp = datetime.fromisoformat(batch["ingested_at"])
            self.assertEqual(timestamp.utcoffset(), timezone.utc.utcoffset(None))

    def test_document_batch_history_is_derived_from_membership_lists(self):
        """A returned document history reflects the batch records, not another stored array."""
        first = self.agent.ingest([{"body": "A"}])
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE batches SET ingested_at=? WHERE batch_id=?",
                       ("2026-01-01T00:00:00+00:00", "batch-000001"))
        result = self.agent.ingest([{"body": "A"}])
        self.assertEqual(result["documents"][0]["document_sha256"],
                         first["documents"][0]["document_sha256"])
        self.assertEqual(result["documents"][0]["batches"],
                         [{"batch_id": "batch-000001", "ingested_at": "2026-01-01T00:00:00+00:00"},
                          {key: result["batch"][key] for key in ("batch_id", "ingested_at")}])

    def test_invalid_trailing_records_or_failed_iterators_leave_no_partial_ingestion(self):
        """Validate the complete input before even the first new document is saved."""
        self.agent.ingest([{"body": "Existing source"}])
        fingerprint = self.agent.corpus_fingerprint
        batches = self.batch_rows()
        for invalid in ({}, {"body": 123}, {"body": "Valid", "metadata": None},
                        {"text": "Old text is not a body alias", "url": "old-source"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.agent.ingest([{"body": "Must not be saved"}, invalid])

        def broken_input():
            """Represent a caller whose document stream fails after its first record."""
            yield {"body": "Also must not be saved"}
            raise RuntimeError("Input stream stopped")

        with self.assertRaises(RuntimeError):
            self.agent.ingest(broken_input())
        self.assertEqual(self.agent.document_count, 1)
        self.assertEqual(self.agent.corpus_fingerprint, fingerprint)
        self.assertEqual(self.batch_rows(), batches)

    def test_database_failure_rolls_back_documents_and_batch_together(self):
        """A real SQLite write failure must undo earlier writes in that same batch."""
        self.agent.ingest([{"body": "Already committed"}])
        fingerprint = self.agent.corpus_fingerprint
        batches = self.batch_rows()
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("""CREATE TRIGGER reject_test_document BEFORE INSERT ON documents
                          WHEN NEW.body = 'Reject this test record'
                          BEGIN SELECT RAISE(ABORT, 'simulated database failure'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.agent.ingest([{"body": "New but must roll back"}, {"body": "Reject this test record"}])
        self.assertEqual(self.agent.document_count, 1)
        self.assertEqual(self.agent.corpus_fingerprint, fingerprint)
        self.assertEqual(self.batch_rows(), batches)

    def test_log_failure_does_not_report_committed_ingestion_as_failed(self):
        """A saved batch remains successful even if its activity-log write fails."""
        with patch("agent.instances.records.Path.open", side_effect=PermissionError):
            with self.assertWarnsRegex(RuntimeWarning, "Could not log instance event 'ingest'"):
                result = self.agent.ingest([{"body": "Successfully saved source"}])
        self.assertEqual(result["batch"]["batch_id"], "batch-000001")
        self.assertEqual(self.agent.document_count, 1)
        self.assertEqual(self.batch_rows(), [result["batch"]])

    def test_log_failure_preserves_the_original_ingestion_error(self):
        """A broken event log cannot hide the validation error or create source records."""
        with patch("agent.instances.records.Path.open", side_effect=PermissionError):
            with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(ValueError, "body as a string"):
                self.agent.ingest([{"body": 123}])
        self.assertEqual(self.agent.document_count, 0)
        self.assertEqual(self.batch_rows(), [])

    def test_jsonl_and_invalid_files_follow_the_same_source_rules(self):
        """Read supported record collections; reject unsupported, malformed, or unreadable inputs."""
        collection = self.root / "sources.jsonl"
        collection.write_text('\n{"body":"One","metadata":{"url":"source","author":null},"docid":"supplier"}\n\n{"body":""}\n', encoding="utf-8")
        result = self.agent.ingest_file(collection)
        self.assertEqual(result["added"], 2)
        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute("SELECT body, metadata FROM documents ORDER BY rowid").fetchall()
            self.assertEqual([(body, json.loads(metadata)) for body, metadata in rows],
                             [("One", {"url": "source", "author": None}), ("", {})])
        batches = self.batch_rows()
        fingerprint = self.agent.corpus_fingerprint
        bad_jsonl = self.root / "bad.jsonl"
        bad_jsonl.write_text('{"body":"Must not be saved"}\nnot-json\n', encoding="utf-8")
        unsupported = self.root / "notes.pdf"
        unsupported.write_bytes(b"not-a-pdf")
        bad_encoding = self.root / "bad.txt"
        bad_encoding.write_bytes(b"\xff")
        for source in (bad_jsonl, unsupported, bad_encoding, self.root / "missing.txt"):
            with self.subTest(source=source.name), self.assertRaises((ValueError, UnicodeError, OSError)):
                self.agent.ingest_file(source)
        self.assertEqual(self.batch_rows(), batches)
        self.assertEqual(self.agent.corpus_fingerprint, fingerprint)


if __name__ == "__main__":
    unittest.main()
