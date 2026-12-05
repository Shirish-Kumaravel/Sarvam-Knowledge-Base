"""Verify the sixteen-result policy without changing the baseline representation."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from agent import create_instance
from agent.answering.retrieval import bm25, bm25_capped
from agent.instances.storage import document_hash


class CappedBM25Tests(unittest.TestCase):
    """Check article caps, complete ranking scans, source locations and baseline reuse."""

    def setUp(self):
        """Keep all generated source and index files in an isolated temporary instance."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)

    def ingest_crowded_ranking(self):
        """Make twenty strong hits from one article precede twelve weaker articles."""
        # Exactly twenty full 256-word windows all score above one-match windows.
        documents = [{"body": "comet " * (256 + 224 * 19),
                      "metadata": {"url": "crowded", "source": "Same publisher"}}]
        documents.extend({"body": "comet " + "stone " * 255,
                          "metadata": {"url": f"other-{number}", "source": "Same publisher"}}
                         for number in range(12))
        self.agent.ingest(documents)

    def test_six_per_article_and_sixteen_total_scan_beyond_first_sixteen(self):
        """Skipping crowded hits still reaches later articles, even from the same publisher."""
        self.ingest_crowded_ranking()
        self.assertTrue(all(hit["metadata"]["source"]["url"] == "crowded"
                            for hit in bm25.retrieve("comet", self.agent.path)))
        hits = bm25_capped.retrieve("comet", self.agent.path)
        urls = [hit["metadata"]["source"]["url"] for hit in hits]
        self.assertEqual(urls, ["crowded"] * 6 + [f"other-{number}" for number in range(10)])
        self.assertEqual(len(hits), 16)
        self.assertLessEqual(max(Counter(urls).values()), 6)
        self.assertEqual(hits, bm25_capped.retrieve("comet", self.agent.path))

    def test_preparation_reuses_baseline_bytes_and_reports_actual_selection(self):
        """New selection settings never relabel or rewrite the original saved index."""
        self.ingest_crowded_ranking()
        bm25.prepare(self.agent.path)
        paths = [self.agent.path / "source.sqlite3",
                 self.agent.path / "retrieval/bm25/index.sqlite3"]
        before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths]
        prepared = bm25_capped.prepare(self.agent.path)
        bm25_capped.retrieve("comet", self.agent.path)
        self.assertTrue(prepared["reused"])
        self.assertEqual(prepared["method"], "bm25_capped")
        self.assertEqual((prepared["settings"]["top_k"],
                          prepared["settings"]["max_passages_per_article"]), (16, 6))
        self.assertEqual((prepared["settings"]["passage_words"],
                          prepared["settings"]["overlap_words"]), (256, 32))
        self.assertEqual([(path.read_bytes(), path.stat().st_mtime_ns) for path in paths], before)
        with closing(sqlite3.connect(paths[1])) as database:
            record = json.loads(database.execute("SELECT record FROM index_info").fetchone()[0])
        self.assertEqual(record["method"], "bm25")
        self.assertEqual(record["settings"], bm25.SETTINGS)
        self.assertEqual(record["settings"]["top_k"], 8)
        prepared["settings"]["indexed_fields"].append("caller-change")
        self.assertEqual(bm25.SETTINGS["indexed_fields"], ["body"])
        self.assertEqual(bm25_capped.SETTINGS["indexed_fields"], ["body"])

    def test_locations_and_cap_remain_exact_with_only_one_matching_article(self):
        """Insufficient article diversity produces fewer results, not a relaxed cap."""
        body = "\r\n" + "comet café " * 1500 + "தமிழ் finish\r\n"
        metadata = {"source": {"nested": [None, "value"]}}
        self.agent.ingest([{"body": body, "metadata": metadata}])
        hits = bm25_capped.retrieve("comet", self.agent.path)
        self.assertEqual(len(hits), 6)
        for hit in hits:
            location = hit["metadata"]["location"]
            self.assertEqual(hit["text"], body[location["start_char"]:location["end_char"]])
            self.assertEqual(hit["metadata"]["source"], metadata)
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))

    def test_articles_without_urls_are_not_collapsed_into_one_source(self):
        """The cap uses stored document identity rather than an optional metadata field."""
        self.agent.ingest([{"body": "A silver comet.", "metadata": {"number": number}}
                           for number in range(12)])
        hits = bm25_capped.retrieve("comet", self.agent.path)
        self.assertEqual([hit["metadata"]["source"]["number"] for hit in hits], list(range(12)))

    def test_empty_queries_invalid_input_and_unmatched_sources(self):
        """Question validation and literal punctuation retain the baseline contract."""
        self.assertEqual(bm25_capped.retrieve("comet", self.agent.path), [])
        self.assertEqual(bm25_capped.retrieve("--- ??? 😀", self.agent.path), [])
        self.agent.ingest([{"body": "The rare moonstone clue.", "metadata": {}}])
        query = '" OR NEAR( ) text: * ' + " ".join(f"missing{i}" for i in range(80)) + " moonstone"
        self.assertEqual(len(bm25_capped.retrieve(query, self.agent.path)), 1)
        self.assertEqual(bm25_capped.retrieve("unmatched", self.agent.path), [])
        with self.assertRaises(ValueError):
            bm25_capped.retrieve(None, self.agent.path)


if __name__ == "__main__":
    unittest.main()
