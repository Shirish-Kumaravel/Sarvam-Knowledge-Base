"""Exercise the real BM25 index and exact source offsets without provider calls."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from agent import create_instance
from agent.answering.retrieval.bm25 import SETTINGS, prepare, retrieve
from agent.instances.storage import document_hash


class BM25Tests(unittest.TestCase):
    """The baseline must preserve sources and search the complete prepared corpus."""

    def setUp(self):
        """Create one isolated source collection and clean it up after each test."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(self.temporary.name) / "instances")
        self.addCleanup(self.agent.close)

    def index_rows(self):
        """Read prepared passage boundaries directly, independent of query ranking."""
        path = self.agent.path / "retrieval" / "bm25" / "index.sqlite3"
        with closing(sqlite3.connect(path)) as database:
            return database.execute("SELECT text, start_char, end_char FROM passages ORDER BY rowid").fetchall()

    def test_preparation_covers_complete_unicode_body_without_changing_sources(self):
        """Long articles keep later evidence, exact line endings, and every character."""
        body = "\r\n " + " ".join(f"w{i}" for i in range(570)) + "\r\nதமிழ் café 🚀 finish\r\n"
        metadata = {"url": "https://example.invalid/a", "source": None, "location": {"nested": [1]}}
        self.agent.ingest([{"body": body, "metadata": metadata}])
        fingerprint = self.agent.corpus_fingerprint
        prepared = prepare(self.agent.path)
        self.assertFalse(prepared["reused"])
        self.assertEqual(prepared["document_count"], 1)
        rows = self.index_rows()
        self.assertEqual(len(rows), 3)
        covered = set()
        for text, start, end in rows:
            self.assertEqual(text, body[start:end])
            covered.update(range(start, end))
        self.assertEqual(covered, set(range(len(body))))
        self.assertEqual(self.agent.corpus_fingerprint, fingerprint)
        passage = retrieve("தமிழ் finish", self.agent.path)[0]
        location = passage["metadata"]["location"]
        self.assertEqual(passage["metadata"]["source"], metadata)
        self.assertEqual(passage["text"], body[location["start_char"]:location["end_char"]])
        self.assertEqual(location["document_sha256"], document_hash(body, metadata))

    def test_ranking_uses_body_and_stemming_without_metadata_boosts(self):
        """Specific body matches outrank generic text; title-only matches do not enter search."""
        self.agent.ingest([
            {"body": "A common report about travel.", "metadata": {"title": "Robotics laboratories", "url": "title"}},
            {"body": "The robotics laboratories study ocean robots.", "metadata": {"url": "body"}},
            {"body": "A robot is displayed.", "metadata": {"url": "partial"}},
        ])
        hits = retrieve("robotics laboratories", self.agent.path)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "body")
        self.assertNotIn("title", [hit["metadata"]["source"]["url"] for hit in hits])
        self.assertEqual(retrieve("laboratory", self.agent.path)[0]["metadata"]["source"]["url"], "body")

    def test_query_punctuation_and_operators_are_literal_and_late_words_are_kept(self):
        """Untrusted FTS syntax cannot break searching or hide a clue after word 64."""
        self.agent.ingest([{"body": "The rare clue is moonstone.", "metadata": {"url": "late"}}])
        query = '" OR NEAR( ) text: * - + ? ' + " ".join(f"missing{i}" for i in range(80)) + " moonstone"
        self.assertEqual(len(retrieve(query, self.agent.path)), 1)
        self.assertEqual(retrieve("--- ??? 😀", self.agent.path), [])

    def test_index_reused_for_reingestion_and_rebuilt_for_new_content(self):
        """Batch history alone does not invalidate representations, but source changes do."""
        original = {"body": "A silver comet.", "metadata": {"url": "a"}}
        self.agent.ingest([original])
        first = prepare(self.agent.path)
        index_path = self.agent.path / "retrieval" / "bm25" / "index.sqlite3"
        original_bytes = index_path.read_bytes()
        self.agent.ingest([original])
        again = prepare(self.agent.path)
        self.assertTrue(again["reused"])
        self.assertEqual(index_path.read_bytes(), original_bytes)
        self.agent.ingest([{"body": "A golden meteorite.", "metadata": {"url": "b"}}])
        rebuilt = prepare(self.agent.path)
        self.assertFalse(rebuilt["reused"])
        self.assertNotEqual(first["corpus_fingerprint"], rebuilt["corpus_fingerprint"])
        self.assertEqual(rebuilt["document_count"], 2)
        self.assertEqual(retrieve("meteorite", self.agent.path)[0]["metadata"]["source"]["url"], "b")

    def test_representation_settings_mismatch_forces_rebuild(self):
        """An old search representation is not silently reused under a new configuration."""
        self.agent.ingest([{"body": "The clue.", "metadata": {}}])
        prepare(self.agent.path)
        index_path = self.agent.path / "retrieval" / "bm25" / "index.sqlite3"
        with closing(sqlite3.connect(index_path)) as database:
            record = json.loads(database.execute("SELECT record FROM index_info").fetchone()[0])
            record["settings"]["representation_version"] = -1
            with database:
                database.execute("UPDATE index_info SET record = ?", (json.dumps(record),))
        self.assertFalse(prepare(self.agent.path)["reused"])

    def test_top_k_and_equal_score_order_are_deterministic(self):
        """No source-diversity cap or reranker changes the declared top-eight baseline."""
        self.agent.ingest([{"body": "Exactly the same silver words.", "metadata": {"number": i}}
                           for i in range(12)])
        hits = retrieve("silver", self.agent.path)
        self.assertEqual(len(hits), SETTINGS["top_k"])
        self.assertEqual([hit["metadata"]["source"]["number"] for hit in hits], list(range(8)))

    def test_empty_collection_blank_body_and_unmatched_queries(self):
        """Empty or unmatched evidence produces an empty passage list, never invented text."""
        self.assertEqual(prepare(self.agent.path)["passage_count"], 0)
        self.assertEqual(retrieve("anything", self.agent.path), [])
        self.agent.ingest([{"body": "", "metadata": {}}, {"body": " \r\n\t", "metadata": {}}])
        self.assertEqual(prepare(self.agent.path)["document_count"], 2)
        self.assertEqual(prepare(self.agent.path)["passage_count"], 0)
        self.assertEqual(retrieve("anything", self.agent.path), [])
        with self.assertRaises(ValueError):
            retrieve(None, self.agent.path)


if __name__ == "__main__":
    unittest.main()
