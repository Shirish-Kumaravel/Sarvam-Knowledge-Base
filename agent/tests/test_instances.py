"""Check that each agent instance owns an independent, durable source collection.

These tests use temporary folders and inspect the actual SQLite database. They do
not need provider credentials, network access, or a retrieval implementation.
"""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from agent import create_instance, list_instances, open_instance


class InstanceTests(unittest.TestCase):
    """Exercise the public instance lifecycle rather than storage internals."""

    def setUp(self):
        """Keep every test's instances and source files outside the real data folder."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.instances = self.root / "instances"

    def test_new_instance_has_only_source_tables_and_creation_metadata(self):
        """An empty instance must not quietly create search indexes or model state."""
        agent = create_instance(instances_dir=self.instances)
        self.addCleanup(agent.close)
        self.assertEqual(agent.document_count, 0)
        self.assertEqual(agent.path, self.instances.resolve() / agent.instance_id)
        metadata = json.loads((agent.path / "instance.json").read_text())
        self.assertEqual(metadata["instance_id"], agent.instance_id)
        created = datetime.fromisoformat(metadata["created_at_utc"])
        self.assertEqual(created.utcoffset(), timezone.utc.utcoffset(None))

        with closing(sqlite3.connect(agent.path / "source.sqlite3")) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertEqual(tables, {"documents", "batches"})
            self.assertEqual({row[1] for row in db.execute("PRAGMA table_info(documents)")},
                             {"docid", "metadata", "body", "document_sha256"})
            self.assertEqual({row[1] for row in db.execute("PRAGMA table_info(batches)")},
                             {"batch_id", "ingested_at", "document_ids"})

        events = [json.loads(line) for line in (agent.path / "logs/events.jsonl").read_text().splitlines()]
        self.assertTrue(any(event["event"] == "created" for event in events))

    def test_reopen_preserves_exact_source_after_original_file_is_deleted(self):
        """The source database owns a full copy; reopening never rereads the old file."""
        agent = create_instance(instances_dir=self.instances)
        source = self.root / "notes.md"
        body = "City | Year\r\nPort Vale | 2021\r\nMira Sen grew up there.\r\n"
        source.write_bytes(body.encode("utf-8"))
        result = agent.ingest_file(source)
        fingerprint = agent.corpus_fingerprint
        instance_id = agent.instance_id
        agent.close()
        agent.close()  # Closing twice must not delete data or fail.
        source.unlink()

        reopened = open_instance(instance_id, instances_dir=self.instances)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.document_count, 1)
        self.assertEqual(reopened.corpus_fingerprint, fingerprint)
        with closing(sqlite3.connect(reopened.path / "source.sqlite3")) as db:
            docid, saved_body, metadata_json, digest = db.execute(
                "SELECT docid, body, metadata, document_sha256 FROM documents").fetchone()
        metadata = {"url": source.resolve().as_uri()}
        self.assertEqual((docid, saved_body, json.loads(metadata_json)), ("doc-000001", body, metadata))
        expected = json.dumps({"body": body, "metadata": metadata}, sort_keys=True,
                              ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.assertEqual(digest, hashlib.sha256(expected).hexdigest())
        self.assertEqual(result["batch"]["document_ids"], [docid])

    def test_instances_have_independent_documents_batches_and_internal_ids(self):
        """The same generated document ID may exist safely in two separate instances."""
        first = create_instance(instances_dir=self.instances)
        second = create_instance(instances_dir=self.instances)
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        first_result = first.ingest([{"body": "First collection"}])
        second_result = second.ingest([{"body": "Second collection"}])
        self.assertNotEqual(first.instance_id, second.instance_id)
        self.assertEqual(first_result["batch"]["document_ids"], ["doc-000001"])
        self.assertEqual(second_result["batch"]["document_ids"], ["doc-000001"])
        self.assertEqual(first_result["batch"]["batch_id"], "batch-000001")
        self.assertEqual(second_result["batch"]["batch_id"], "batch-000001")
        first.ingest([{"body": "Only in the first collection"}])
        self.assertEqual((first.document_count, second.document_count), (2, 1))
        self.assertNotEqual(first.corpus_fingerprint, second.corpus_fingerprint)

    def test_listing_returns_current_saved_instance_summaries(self):
        """The instance picker gets identity and source counts without needing a model."""
        self.assertEqual(list_instances(instances_dir=self.instances), [])
        agent = create_instance(instances_dir=self.instances)
        self.addCleanup(agent.close)
        agent.ingest([{"body": "A saved source"}])
        summaries = list_instances(instances_dir=self.instances)
        self.assertEqual(len(summaries), 1)
        summary = summaries[0]
        self.assertEqual(summary["instance_id"], agent.instance_id)
        self.assertEqual(summary["document_count"], 1)
        self.assertEqual(summary["corpus_fingerprint"], agent.corpus_fingerprint)
        self.assertEqual(Path(summary["path"]), agent.path)
        self.assertIn("created_at_utc", summary)

    def test_matches_corpus_ignores_order_duplicates_and_ingestion_history(self):
        """Equivalent collections match even when their generated ID mappings differ."""
        documents = [
            {"body": "First source.\r\n", "metadata": {"url": "first", "author": None}},
            {"body": "Second source.", "metadata": {"url": "second", "tags": ["news"]}},
        ]
        first = create_instance(instances_dir=self.instances)
        second = create_instance(instances_dir=self.instances)
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        first.ingest(documents)
        second.ingest(reversed(documents))
        second.ingest(documents)
        self.assertNotEqual(first.corpus_fingerprint, second.corpus_fingerprint)
        self.assertTrue(first.matches_corpus(reversed(documents)))
        self.assertTrue(second.matches_corpus(documents + documents))
        # A caller's supplier IDs remain irrelevant, just as during ingestion.
        reordered = [{"body": documents[0]["body"], "id": "supplier-id",
                      "metadata": {"author": None, "url": "first"}}, documents[1]]
        self.assertTrue(second.matches_corpus(iter(reordered)))

    def test_matches_corpus_rejects_missing_extra_and_changed_source_records(self):
        """Matching document counts alone cannot establish the expected collection."""
        documents = [{"body": "Exact source.", "metadata": {"url": "first"}},
                     {"body": "Another source.", "metadata": {"url": "second"}}]
        agent = create_instance(instances_dir=self.instances)
        self.addCleanup(agent.close)
        agent.ingest(documents)
        variants = [
            documents[:1],
            documents + [{"body": "Unrelated extra source."}],
            [{**documents[0], "body": "Changed source."}, documents[1]],
            [{**documents[0], "metadata": {"url": "different"}}, documents[1]],
            [],
        ]
        for expected in variants:
            with self.subTest(expected=expected):
                self.assertFalse(agent.matches_corpus(expected))

    def test_matches_corpus_is_read_only_for_matches_mismatches_and_invalid_input(self):
        """Checks neither insert ingestion batches nor write success/error events."""
        documents = [{"body": "Original source.", "metadata": {"url": "first"}}]
        agent = create_instance(instances_dir=self.instances)
        self.addCleanup(agent.close)
        agent.ingest(documents)
        before = {path.relative_to(agent.path): path.read_bytes()
                  for path in agent.path.rglob("*") if path.is_file()}
        self.assertTrue(agent.matches_corpus(documents))
        self.assertFalse(agent.matches_corpus([]))
        for invalid in (None, "not records", {"body": "not a record list"},
                        [{"body": 123}], [{"body": "text", "metadata": {"bad": float("nan")}}]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                agent.matches_corpus(invalid)
        after = {path.relative_to(agent.path): path.read_bytes()
                 for path in agent.path.rglob("*") if path.is_file()}
        self.assertEqual(after, before)

    def test_matches_corpus_handles_empty_collections_and_requires_an_open_handle(self):
        """Empty is a valid collection, but closed handles cannot inspect sources."""
        agent = create_instance(instances_dir=self.instances)
        self.assertTrue(agent.matches_corpus([]))
        self.assertFalse(agent.matches_corpus([{"body": "A document"}]))
        agent.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            agent.matches_corpus([])

    def test_legacy_instance_is_rejected_and_omitted_without_changing_saved_files(self):
        """Old text/url stores stay untouched and cannot masquerade as the new schema."""
        legacy = self.instances / "legacy-instance"
        (legacy / "logs").mkdir(parents=True)
        (legacy / "instance.json").write_text(json.dumps({
            "instance_id": legacy.name, "created_at_utc": "2026-01-01T00:00:00+00:00",
        }), encoding="utf-8")
        (legacy / "logs/events.jsonl").write_text('{"event":"original-legacy-event"}\n', encoding="utf-8")
        with closing(sqlite3.connect(legacy / "source.sqlite3")) as db, db:
            db.execute("""CREATE TABLE documents (
                docid TEXT PRIMARY KEY, text TEXT NOT NULL, url TEXT NOT NULL,
                document_sha256 TEXT NOT NULL UNIQUE)""")
            db.execute("""CREATE TABLE batches (
                batch_id TEXT PRIMARY KEY, ingested_at TEXT NOT NULL, document_ids TEXT NOT NULL)""")
            db.execute("INSERT INTO documents VALUES (?, ?, ?, ?)",
                       ("doc-000001", "Unchanged legacy source", "https://legacy.invalid", "legacy-digest"))
            db.execute("INSERT INTO batches VALUES (?, ?, ?)",
                       ("batch-000001", "2026-01-01T00:00:00+00:00", '["doc-000001"]'))
        before = {path.relative_to(legacy): path.read_bytes() for path in legacy.rglob("*") if path.is_file()}

        with self.assertRaises(ValueError) as error:
            open_instance(legacy.name, instances_dir=self.instances)
        for description in ("older", "body", "metadata"):
            self.assertIn(description, str(error.exception).lower())
        self.assertEqual(list_instances(instances_dir=self.instances), [])
        after = {path.relative_to(legacy): path.read_bytes() for path in legacy.rglob("*") if path.is_file()}
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
