"""Verify the isolated 128-word representation and unchanged capped selection."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from agent import create_instance
from agent.answering.retrieval import bm25, bm25_capped_128
from agent.instances.storage import document_hash


class CappedBM25128Tests(unittest.TestCase):
    """Check full source coverage, separate indexes, reuse and the sixteen/six policy."""

    def setUp(self):
        """Build temporary sources so no real baseline or benchmark data is touched."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.index = self.agent.path / "retrieval/bm25_capped_128/index.sqlite3"

    def test_prepare_covers_exact_body_with_128_word_windows_and_32_word_overlap(self):
        """Every original character remains searchable with correct Unicode source locations."""
        body = "\r\n " + " ".join([f"w{i}" for i in range(299)] + ["தமிழ்"]) + "\r\n"
        metadata = {"title": "café", "custom": {"values": [None, 7]}}
        self.agent.ingest([{"body": body, "metadata": metadata}])
        source = self.agent.path / "source.sqlite3"
        source_before = source.read_bytes()
        prepared = bm25_capped_128.prepare(self.agent.path)
        self.assertFalse(prepared["reused"])
        self.assertEqual(prepared["method"], "bm25_capped_128")
        self.assertEqual((prepared["settings"]["passage_words"],
                          prepared["settings"]["overlap_words"],
                          prepared["settings"]["top_k"],
                          prepared["settings"]["max_passages_per_article"]), (128, 32, 16, 6))
        with closing(sqlite3.connect(self.index)) as database:
            rows = database.execute("SELECT text,start_char,end_char FROM passages ORDER BY rowid").fetchall()
        self.assertEqual([len(text.split()) for text, _, _ in rows], [128, 128, 108])
        covered = set()
        for text, start, end in rows:
            self.assertEqual(text, body[start:end])
            covered.update(range(start, end))
        for previous, current in zip(rows, rows[1:]):
            self.assertEqual(previous[0].split()[-32:], current[0].split()[:32])
        self.assertEqual(covered, set(range(len(body))))
        hit = bm25_capped_128.retrieve("தமிழ்", self.agent.path)[0]
        location = hit["metadata"]["location"]
        self.assertEqual(hit["text"], body[location["start_char"]:location["end_char"]])
        self.assertEqual(hit["metadata"]["source"], metadata)
        self.assertEqual(location["document_sha256"], document_hash(body, metadata))
        self.assertEqual(source.read_bytes(), source_before)

    def test_prepare_and_retrieve_leave_the_256_word_baseline_index_unchanged(self):
        """A compatible 128-word index is reused without replacing the baseline index."""
        self.agent.ingest([{"body": "comet " * 300, "metadata": {}}])
        baseline = bm25.prepare(self.agent.path)
        baseline_index = self.agent.path / "retrieval/bm25/index.sqlite3"
        baseline_before = (baseline_index.read_bytes(), baseline_index.stat().st_mtime_ns)
        prepared = bm25_capped_128.prepare(self.agent.path)
        self.assertEqual((baseline["passage_count"], prepared["passage_count"]), (2, 3))
        before = (self.index.read_bytes(), self.index.stat().st_mtime_ns)
        self.assertTrue(bm25_capped_128.prepare(self.agent.path)["reused"])
        bm25_capped_128.retrieve("comet", self.agent.path)
        self.assertEqual((self.index.read_bytes(), self.index.stat().st_mtime_ns), before)
        self.assertEqual((baseline_index.read_bytes(), baseline_index.stat().st_mtime_ns), baseline_before)
        self.assertEqual(bm25.SETTINGS["passage_words"], 256)

    def test_top_sixteen_and_cap_six_scan_later_articles_from_same_publisher(self):
        """A crowded first article cannot hide all later matches behind a candidate cutoff."""
        documents = [{"body": "comet " * (128 + 96 * 19),
                      "metadata": {"url": "crowded", "source": "Same publisher"}}]
        documents.extend({"body": "comet " + "stone " * 127,
                          "metadata": {"url": f"other-{number}", "source": "Same publisher"}}
                         for number in range(12))
        self.agent.ingest(documents)
        hits = bm25_capped_128.retrieve("comet", self.agent.path)
        urls = [hit["metadata"]["source"]["url"] for hit in hits]
        self.assertEqual(urls, ["crowded"] * 6 + [f"other-{number}" for number in range(10)])
        self.assertEqual((len(hits), max(Counter(urls).values())), (16, 6))

    def test_source_changes_or_incompatible_index_metadata_rebuild_only_this_index(self):
        """Source identity and declared representation settings control safe index reuse."""
        self.agent.ingest([{"body": "A silver comet.", "metadata": {}}])
        first = bm25_capped_128.prepare(self.agent.path)
        self.agent.ingest([{"body": "A silver comet.", "metadata": {}}])
        self.assertTrue(bm25_capped_128.prepare(self.agent.path)["reused"])
        self.agent.ingest([{"body": "A golden meteorite.", "metadata": {}}])
        changed = bm25_capped_128.prepare(self.agent.path)
        self.assertFalse(changed["reused"])
        self.assertNotEqual(first["corpus_fingerprint"], changed["corpus_fingerprint"])
        with closing(sqlite3.connect(self.index)) as database:
            record = json.loads(database.execute("SELECT record FROM index_info").fetchone()[0])
            record["settings"]["passage_words"] = 999
            with database:
                database.execute("UPDATE index_info SET record = ?", (json.dumps(record),))
        self.assertFalse(bm25_capped_128.prepare(self.agent.path)["reused"])
        self.assertFalse((self.agent.path / "retrieval/bm25").exists())

    def test_empty_invalid_unmatched_and_insufficient_diversity(self):
        """Empty evidence is preserved and the article cap is never relaxed to fill slots."""
        self.assertEqual(bm25_capped_128.prepare(self.agent.path)["passage_count"], 0)
        self.assertEqual(bm25_capped_128.retrieve("anything", self.agent.path), [])
        self.assertEqual(bm25_capped_128.retrieve("--- ??? 😀", self.agent.path), [])
        self.agent.ingest([{"body": "comet " * 1952, "metadata": {}}])
        self.assertEqual(len(bm25_capped_128.retrieve("comet", self.agent.path)), 6)
        self.assertEqual(bm25_capped_128.retrieve("unmatched", self.agent.path), [])
        with self.assertRaises(ValueError):
            bm25_capped_128.retrieve(None, self.agent.path)


if __name__ == "__main__":
    unittest.main()
