"""Check fixed 2:1 fusion with deterministic ranks and temporary source indexes.

Only the costly Qwen encoder is replaced. Source storage, passage coordinates,
component indexes and the weighted retrieval API use their real implementations.
No benchmark data or model API is accessed.
"""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent import create_instance
from agent.answering.retrieval import (
    bm25_capped_128, dense_qwen, hybrid_rrf, hybrid_rrf_weighted,
)
from agent.instances.storage import document_hash
from agent.tests.test_dense_qwen import FakeEncoder


class WeightedRankFusionTests(unittest.TestCase):
    """Verify that weighting changes influence without changing passage limits."""

    def test_bm25_first_place_beats_lower_shared_agreement_under_two_to_one(self):
        """The approved weighting reverses the documented equal-weight example."""
        first, shared = ("first", 0, 5), ("shared", 0, 5)
        bm25 = [first] + [(f"word-{i}", 0, 5) for i in range(48)] + [shared]
        dense = [(f"dense-{i}", 0, 5) for i in range(49)] + [shared]
        weighted = hybrid_rrf_weighted.fuse_rankings(bm25, dense, top_k=200)
        equal = hybrid_rrf.fuse_rankings(bm25, dense, top_k=200)
        self.assertLess(weighted.index(first), weighted.index(shared))
        self.assertLess(equal.index(shared), equal.index(first))

    def test_weighting_changes_the_observed_q34_rank_pair_without_new_vectors(self):
        """BM25 9/dense 80 overtakes BM25 29/dense 19 with fixed 2:1 influence."""
        useful, ordinary = ("useful", 0, 5), ("ordinary", 0, 5)
        bm25 = [(f"word-{i}", 0, 5) for i in range(29)]
        dense = [(f"dense-{i}", 0, 5) for i in range(80)]
        bm25[8], bm25[28] = useful, ordinary
        dense[79], dense[18] = useful, ordinary
        weighted = hybrid_rrf_weighted.fuse_rankings(bm25, dense, top_k=200)
        equal = hybrid_rrf.fuse_rankings(bm25, dense, top_k=200)
        self.assertLess(weighted.index(useful), weighted.index(ordinary))
        self.assertLess(equal.index(ordinary), equal.index(useful))

    def test_duplicate_rows_do_not_multiply_a_methods_weight(self):
        """One repeated BM25 row still contributes only its first-rank weighted vote."""
        first, shared, other = ("first", 0, 5), ("shared", 0, 5), ("other", 0, 5)
        rows = hybrid_rrf_weighted.fuse_rankings([first, first, shared], [other, shared])
        self.assertEqual(rows[0], shared)
        self.assertEqual(len(rows), len(set(rows)))

    def test_dense_only_and_bm25_only_lists_remain_eligible(self):
        """Weighting changes influence rather than requiring both methods to match."""
        rows = [("c", 0, 5), ("a", 10, 15), ("b", 0, 5)]
        self.assertEqual(hybrid_rrf_weighted.fuse_rankings([], rows), rows)
        self.assertEqual(hybrid_rrf_weighted.fuse_rankings(rows, []), rows)
        self.assertEqual(hybrid_rrf_weighted.fuse_rankings([], []), [])

    def test_tied_scores_use_best_component_rank_before_coordinates(self):
        """With k=0, BM25 rank two ties dense rank one; the latter has the best rank."""
        leading, word_second, dense_first = ("leading", 0, 5), ("a", 0, 5), ("z", 0, 5)
        self.assertEqual(
            hybrid_rrf_weighted.fuse_rankings([leading, word_second], [dense_first], rrf_k=0),
            [leading, dense_first, word_second],
        )

    def test_final_cap_and_passage_identity_are_unchanged(self):
        """Cap six skips crowded sibling regions while retaining sixteen distinct passages."""
        crowded = [("crowded", i * 10, i * 10 + 5) for i in range(20)]
        other = [(f"other-{i:02}", 0, 5) for i in range(12)]
        actual = hybrid_rrf_weighted.fuse_rankings(crowded + other, crowded + other)
        self.assertEqual(actual, crowded[:6] + other[:10])
        self.assertEqual((len(actual), max(Counter(row[0] for row in actual).values())), (16, 6))


class WeightedHybridIndexTests(unittest.TestCase):
    """Check the separate method against real, reusable temporary component indexes."""

    def setUp(self):
        """Use an isolated instance and an inexpensive four-dimensional fake encoder."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        encoder_patch = patch.object(dense_qwen, "_get_encoder", return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)

    def _prepare_sources(self, documents):
        """Build control indexes once before exercising weighted-only reuse."""
        self.agent.ingest(documents)
        bm25_capped_128.prepare(self.agent.path)
        dense_qwen.prepare(self.agent.path)

    def _snapshot(self):
        """Capture source/index content and modification times for preservation checks."""
        return {str(path.relative_to(self.agent.path)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in self.agent.path.rglob("*") if path.is_file()}

    def test_reuses_indexes_and_preserves_metadata_without_mutating_equal_method(self):
        """The only declared experimental difference is BM25's 2:1 contribution."""
        body = "\r\n " + " ".join(["comet"] * 299 + ["தமிழ்"]) + "\r\n"
        metadata = {"title": "café", "source": "News", "nested": {"values": [None, 7]}}
        self._prepare_sources([{"body": body, "metadata": metadata}])
        before = self._snapshot()
        equal_settings = deepcopy(hybrid_rrf.SETTINGS)
        passage_calls = deepcopy(self.encoder.passage_calls)
        with patch.object(bm25_capped_128, "prepare", side_effect=AssertionError("Unexpected BM25 build")), \
                patch.object(dense_qwen, "prepare", side_effect=AssertionError("Unexpected dense build")), \
                patch.object(dense_qwen, "_prepare_index", side_effect=AssertionError("Unexpected vector build")):
            prepared = hybrid_rrf_weighted.prepare(self.agent.path)
            hits = hybrid_rrf_weighted.retrieve("comet", self.agent.path)

        self.assertEqual(prepared["method"], "hybrid_rrf_weighted")
        self.assertTrue(prepared["reused"])
        self.assertEqual(prepared["settings"]["weights"], {"bm25": 2.0, "dense": 1.0})
        self.assertEqual({key: value for key, value in prepared["settings"].items() if key != "weights"},
                         equal_settings)
        self.assertEqual(hybrid_rrf.SETTINGS, equal_settings)
        self.assertEqual(self._snapshot(), before)
        self.assertFalse((self.agent.path / "retrieval/hybrid_rrf_weighted").exists())
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(self.encoder.query_calls, ["comet"])
        self.assertEqual(len(hits), 3)
        for hit in hits:
            location = hit["metadata"]["location"]
            self.assertEqual(hit["text"], body[location["start_char"]:location["end_char"]])
            self.assertEqual(hit["metadata"]["source"], metadata)
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))

        # Returned provenance is a snapshot: editing it cannot change either method.
        prepared["settings"]["weights"]["bm25"] = 99
        self.assertEqual(hybrid_rrf_weighted.SETTINGS["weights"]["bm25"], 2.0)
        self.assertEqual(hybrid_rrf.SETTINGS, equal_settings)

    def test_no_word_match_still_returns_dense_synonym_match(self):
        """A lower-weight dense result still participates when word search finds nothing."""
        self._prepare_sources([
            {"body": "stone " * 128, "metadata": {"url": "unrelated"}},
            {"body": "acquired " * 128, "metadata": {"url": "meaning-match"}},
        ])
        hits = hybrid_rrf_weighted.retrieve("bought", self.agent.path)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "meaning-match")

    def test_missing_or_stale_indexes_fail_without_building(self):
        """A separate weighted method cannot silently ingest or regenerate embeddings."""
        self.agent.ingest([{"body": "comet", "metadata": {}}])
        before = self._snapshot()
        with self.assertRaises((ValueError, FileNotFoundError)):
            hybrid_rrf_weighted.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        bm25_capped_128.prepare(self.agent.path)
        dense_qwen.prepare(self.agent.path)
        self.agent.ingest([{"body": "stone", "metadata": {}}])
        before = self._snapshot()
        with self.assertRaises(ValueError):
            hybrid_rrf_weighted.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)

    def test_blank_and_invalid_inputs_do_not_touch_storage(self):
        """Question validation still precedes indexes and local model access."""
        with patch.object(hybrid_rrf_weighted, "prepare", side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(hybrid_rrf_weighted.retrieve(" \n ", self.agent.path), [])
            for value in (None, 7, ["comet"]):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    hybrid_rrf_weighted.retrieve(value, self.agent.path)


if __name__ == "__main__":
    unittest.main()
