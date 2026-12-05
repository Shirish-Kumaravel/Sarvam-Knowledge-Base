"""Check rank fusion and reuse of real temporary indexes without loading Qwen.

The tiny fake encoder makes vector results predictable. Actual SQLite passage
indexes, source locations and the hybrid selector remain under test; no model
API or benchmark data is used.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agent import create_instance
from agent.answering.retrieval import bm25_capped_128, dense_qwen, hybrid_rrf
from agent.instances.storage import document_hash
from agent.tests.test_dense_qwen import FakeEncoder


class RankFusionTests(unittest.TestCase):
    """Exercise voting, deterministic ties and the final context allowance."""

    def test_agreement_between_rankings_can_beat_a_single_first_place(self):
        """Two rank-two votes outrank either result with only one rank-one vote."""
        first, shared, other = ("a", 0, 10), ("b", 0, 10), ("c", 0, 10)
        self.assertEqual(
            hybrid_rrf.fuse_rankings([first, shared], [other, shared]),
            [shared, first, other],
        )

    def test_duplicate_within_one_ranking_is_not_an_extra_vote(self):
        """A repeated row cannot overpower agreement from independent methods."""
        first, shared, other = ("a", 0, 10), ("b", 0, 10), ("c", 0, 10)
        fused = hybrid_rrf.fuse_rankings([first, first, shared], [other, shared])
        self.assertEqual(fused, [shared, first, other])
        self.assertEqual(len(fused), len(set(fused)))

    def test_equal_scores_use_best_component_rank_then_source_coordinates(self):
        """Tied passages do not depend on input dictionary or list enumeration order."""
        first, shared, other = ("z", 0, 10), ("a", 0, 10), ("y", 0, 10)
        expected = [shared, other, first]
        self.assertEqual(hybrid_rrf.fuse_rankings([first, shared], [other, shared]), expected)
        self.assertEqual(hybrid_rrf.fuse_rankings([other, shared], [first, shared]), expected)

    def test_best_component_rank_breaks_equal_fusion_scores_before_location_order(self):
        """One first-place vote beats two second-place votes when their RRF totals tie."""
        first, shared, other = ("z", 0, 10), ("0", 0, 10), ("y", 0, 10)
        # With k=0, 1/1 equals 1/2 + 1/2 exactly; the real default remains k=60.
        self.assertEqual(
            hybrid_rrf.fuse_rankings([first, shared], [other, shared], rrf_k=0),
            [other, first, shared],
        )

    def test_empty_method_retains_other_ranking_and_both_empty_stay_empty(self):
        """No word matches must still allow semantic-only candidates to participate."""
        rows = [("c", 0, 10), ("a", 10, 20), ("b", 0, 10)]
        self.assertEqual(hybrid_rrf.fuse_rankings([], rows), rows)
        self.assertEqual(hybrid_rrf.fuse_rankings(rows, []), rows)
        self.assertEqual(hybrid_rrf.fuse_rankings([], []), [])

    def test_final_article_cap_scans_past_a_crowded_article(self):
        """Cap six applies after fusion, leaving room for later eligible articles."""
        crowded = [("crowded", 10 * number, 10 * number + 5) for number in range(20)]
        others = [(f"other-{number:02}", 0, 5) for number in range(12)]
        fused = hybrid_rrf.fuse_rankings(crowded + others, crowded + others)
        self.assertEqual(fused, crowded[:6] + others[:10])
        self.assertEqual((len(fused), max(Counter(row[0] for row in fused).values())), (16, 6))

    def test_same_article_different_locations_remain_distinct_passages(self):
        """Deduplication matches an exact passage, rather than discarding sibling regions."""
        rows = [("article", 0, 10), ("article", 8, 18), ("article", 50, 60)]
        self.assertEqual(hybrid_rrf.fuse_rankings(rows, rows), rows)


class HybridIndexTests(unittest.TestCase):
    """Reuse prepared source/index fixtures while replacing only costly encoding."""

    def setUp(self):
        """Create independent storage and a deterministic four-dimensional encoder."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        encoder_patch = patch.object(dense_qwen, "_get_encoder", return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)

    def _prepare_sources(self, documents):
        """Prepare both control indexes once, before checking hybrid-only reuse."""
        self.agent.ingest(documents)
        bm25_capped_128.prepare(self.agent.path)
        dense_qwen.prepare(self.agent.path)

    def _snapshot(self):
        """Detect replacement or modification of original source and search files."""
        return {str(path.relative_to(self.agent.path)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in self.agent.path.rglob("*") if path.is_file()}

    def test_reuses_indexes_without_reencoding_rebuilding_or_mutation(self):
        """Preparation and searching read existing files and encode just the question."""
        body = "\r\n " + " ".join(["comet"] * 299 + ["தமிழ்"]) + "\r\n"
        metadata = {"title": "café", "source": "News", "nested": {"values": [None, 7]}}
        self._prepare_sources([{"body": body, "metadata": metadata}])
        previous = self._snapshot()
        calls = deepcopy(self.encoder.passage_calls)
        with patch.object(bm25_capped_128, "prepare", side_effect=AssertionError("Unexpected BM25 build")), \
                patch.object(dense_qwen, "prepare", side_effect=AssertionError("Unexpected dense build")), \
                patch.object(dense_qwen, "_prepare_index", side_effect=AssertionError("Unexpected vector build")):
            prepared = hybrid_rrf.prepare(self.agent.path)
            hits = hybrid_rrf.retrieve("comet", self.agent.path)

        self.assertEqual(prepared["method"], "hybrid_rrf")
        self.assertTrue(prepared["reused"])
        self.assertEqual(prepared["passage_count"], 3)
        self.assertEqual(tuple(prepared["settings"][key] for key in
                               ("passage_words", "overlap_words", "top_k",
                                "max_passages_per_article", "candidate_pool_per_method", "rrf_k")),
                         (128, 32, 16, 6, 100, 60))
        self.assertEqual(self.encoder.passage_calls, calls)
        self.assertEqual(self.encoder.query_calls, ["comet"])
        self.assertEqual(self._snapshot(), previous)
        self.assertFalse((self.agent.path / "retrieval/hybrid_rrf").exists())
        self.assertEqual(len(hits), 3)
        covered = set()
        for hit in hits:
            location = hit["metadata"]["location"]
            start, end = location["start_char"], location["end_char"]
            self.assertEqual(hit["text"], body[start:end])
            self.assertEqual(hit["metadata"]["source"], metadata)
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))
            covered.update(range(start, end))
        self.assertEqual(covered, set(range(len(body))))

    def test_no_bm25_matches_still_returns_dense_meaning_matches(self):
        """The word-search branch cannot filter out dense-only synonym evidence."""
        self._prepare_sources([
            {"body": "stone " * 128, "metadata": {"url": "unrelated"}},
            {"body": "acquired " * 128, "metadata": {"url": "meaning-match"}},
        ])
        hits = hybrid_rrf.retrieve("bought", self.agent.path)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "meaning-match")
        self.assertNotIn("bought", hits[0]["text"])

    def test_candidate_pool_is_taken_before_the_final_article_cap(self):
        """A crowded high-scoring article must not limit candidates to its first six."""
        documents = [{"body": "comet " * (128 + 96 * 19),
                      "metadata": {"url": "crowded", "source": "Same publisher"}}]
        documents.extend({"body": "comet " + "stone " * 127,
                          "metadata": {"url": f"other-{number}", "source": "Same publisher"}}
                         for number in range(12))
        self._prepare_sources(documents)
        hybrid_rrf.prepare(self.agent.path)
        for ranking in (hybrid_rrf._rank_bm25("comet " * 128, self.agent.path),
                        hybrid_rrf._rank_dense("comet " * 128, self.agent.path)):
            self.assertEqual(len(ranking), 32)
            self.assertEqual(max(Counter(row[0] for row in ranking).values()), 20)
        hits = hybrid_rrf.retrieve("comet " * 128, self.agent.path)
        urls = [hit["metadata"]["source"]["url"] for hit in hits]
        self.assertEqual(len(hits), 16)
        self.assertEqual(max(Counter(urls).values()), 6)
        self.assertEqual(hybrid_rrf.retrieve("comet " * 128, self.agent.path), hits)

    def test_missing_indexes_fail_without_creating_any_representation(self):
        """Hybrid's reuse contract must never silently start an embedding build."""
        self.agent.ingest([{"body": "A silver comet.", "metadata": {}}])
        previous = self._snapshot()
        with self.assertRaises((ValueError, FileNotFoundError)):
            hybrid_rrf.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), previous)
        self.assertEqual(self.encoder.passage_calls, [])

    def test_changed_source_or_encoder_rejects_stale_indexes_without_rebuilding(self):
        """An incompatible corpus or encoder is an explicit error, not permission to rebuild."""
        self._prepare_sources([{"body": "A silver comet.", "metadata": {}}])
        self.encoder.identity = {**self.encoder.identity, "revision": "different"}
        previous = self._snapshot()
        with self.assertRaises(ValueError):
            hybrid_rrf.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), previous)
        self.encoder.identity = {**self.encoder.identity, "revision": "test-v1"}
        self.agent.ingest([{"body": "A golden stone.", "metadata": {}}])
        previous = self._snapshot()
        with self.assertRaises(ValueError):
            hybrid_rrf.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), previous)

    def test_misaligned_passage_coordinates_are_rejected(self):
        """Fusion must not treat unequal passage boundaries as the same indexed unit."""
        self._prepare_sources([{"body": "comet " * 300, "metadata": {}}])
        with closing(sqlite3.connect(self.agent.path / "retrieval/bm25_capped_128/index.sqlite3")) as database:
            with database:
                database.execute("UPDATE passages SET start_char=start_char+1 WHERE rowid=1")
        previous = self._snapshot()
        with self.assertRaises(ValueError):
            hybrid_rrf.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), previous)

    def test_invalid_question_vector_cannot_reach_fusion(self):
        """Malformed or nonfinite semantic scores must not contaminate the combined ranking."""
        self._prepare_sources([{"body": "A silver comet.", "metadata": {}}])
        for vector in (np.zeros(4), np.asarray([np.nan, 0, 0, 1]), np.ones(3)):
            with self.subTest(vector=vector):
                with patch.object(self.encoder, "encode_query", return_value=vector):
                    with self.assertRaises(ValueError):
                        hybrid_rrf.retrieve("comet", self.agent.path)

    def test_blank_or_invalid_question_does_not_load_indexes(self):
        """Input validation precedes preparation, model loading and database access."""
        with patch.object(hybrid_rrf, "prepare", side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(hybrid_rrf.retrieve(" \n ", self.agent.path), [])
            for question in (None, 7, ["comet"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    hybrid_rrf.retrieve(question, self.agent.path)


if __name__ == "__main__":
    unittest.main()
