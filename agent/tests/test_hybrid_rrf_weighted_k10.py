"""Check the constant-10 experiment without real embeddings or model API calls.

The component indexes and source records are real temporary files. Only the
costly encoder is replaced, keeping the experiment's reuse and passage contract
testable without touching saved benchmark instances.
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
    hybrid_rrf_weighted_k10,
)
from agent.instances.storage import document_hash
from agent.tests.test_dense_qwen import FakeEncoder


class ConstantTenPolicyTests(unittest.TestCase):
    """Check the one intended policy change and its motivating rank example."""

    def test_only_the_constant_differs_from_the_saved_weighted_method(self):
        """Weights, candidate depth and final passage allowance remain controlled."""
        expected = deepcopy(hybrid_rrf_weighted.SETTINGS)
        expected["rrf_k"] = 10
        self.assertEqual(hybrid_rrf_weighted_k10.SETTINGS, expected)
        self.assertEqual(hybrid_rrf_weighted.SETTINGS["rrf_k"], 60)
        self.assertEqual(hybrid_rrf_weighted_k10.SETTINGS["weights"],
                         {"bm25": 2.0, "dense": 1.0})

    def test_lower_constant_reverses_the_observed_q32_rank_pair(self):
        """BM25 rank four can beat agreement at BM25 31/dense eight with k=10."""
        needed, ordinary = ("needed", 0, 5), ("ordinary", 0, 5)
        bm25 = [(f"word-{i}", 0, 5) for i in range(31)]
        dense = [(f"dense-{i}", 0, 5) for i in range(8)]
        bm25[3], bm25[30], dense[7] = needed, ordinary, ordinary
        previous = hybrid_rrf_weighted.fuse_rankings(bm25, dense, top_k=100)
        changed = hybrid_rrf_weighted.fuse_rankings(
            bm25, dense, top_k=100, rrf_k=hybrid_rrf_weighted_k10.SETTINGS["rrf_k"])
        self.assertLess(previous.index(ordinary), previous.index(needed))
        self.assertLess(changed.index(needed), changed.index(ordinary))


class ConstantTenIndexTests(unittest.TestCase):
    """Exercise the separate retrieval API against reusable local test indexes."""

    def setUp(self):
        """Replace only local encoding, isolating every file from real project data."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        encoder_patch = patch.object(dense_qwen, "_get_encoder", return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)

    def _prepare_sources(self, documents):
        """Build the two control indexes once before testing reuse-only behavior."""
        self.agent.ingest(documents)
        bm25_capped_128.prepare(self.agent.path)
        dense_qwen.prepare(self.agent.path)

    def _snapshot(self):
        """Record source/index bytes and modification times to detect mutations."""
        return {str(path.relative_to(self.agent.path)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in self.agent.path.rglob("*") if path.is_file()}

    def test_actual_retrieval_passes_constant_ten_and_preserves_sources_and_settings(self):
        """The live API uses k=10 while keeping the old policies and index files intact."""
        body = "\r\n " + " ".join(["comet"] * 299 + ["தமிழ்"]) + "\r\n"
        metadata = {"title": "café", "source": "News", "nested": {"values": [None, 7]}}
        self._prepare_sources([{"body": body, "metadata": metadata}])
        before = self._snapshot()
        equal_settings = deepcopy(hybrid_rrf.SETTINGS)
        weighted_settings = deepcopy(hybrid_rrf_weighted.SETTINGS)
        passage_calls = deepcopy(self.encoder.passage_calls)
        with patch.object(bm25_capped_128, "prepare", side_effect=AssertionError("Unexpected index build")), \
                patch.object(dense_qwen, "prepare", side_effect=AssertionError("Unexpected vector build")), \
                patch.object(dense_qwen, "_prepare_index", side_effect=AssertionError("Unexpected vector build")), \
                patch.object(hybrid_rrf_weighted, "fuse_rankings",
                             wraps=hybrid_rrf_weighted.fuse_rankings) as fusion, \
                patch("llm_provider.call_llm", side_effect=AssertionError("Unexpected model API call")):
            prepared = hybrid_rrf_weighted_k10.prepare(self.agent.path)
            hits = hybrid_rrf_weighted_k10.retrieve("comet", self.agent.path)

        self.assertEqual(prepared["method"], "hybrid_rrf_weighted_k10")
        self.assertTrue(prepared["reused"])
        self.assertEqual(prepared["settings"], hybrid_rrf_weighted_k10.SETTINGS)
        fusion.assert_called_once()
        self.assertEqual(fusion.call_args.kwargs,
                         {"top_k": 16, "max_passages_per_article": 6, "rrf_k": 10})
        self.assertEqual(hybrid_rrf.SETTINGS, equal_settings)
        self.assertEqual(hybrid_rrf_weighted.SETTINGS, weighted_settings)
        self.assertEqual(self._snapshot(), before)
        self.assertFalse((self.agent.path / "retrieval/hybrid_rrf_weighted_k10").exists())
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(self.encoder.query_calls, ["comet"])
        self.assertEqual(len(hits), 3)
        for hit in hits:
            location = hit["metadata"]["location"]
            self.assertEqual(hit["text"], body[location["start_char"]:location["end_char"]])
            self.assertEqual(hit["metadata"]["source"], metadata)
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))

        # Returned provenance must not alias either method's nested settings.
        prepared["settings"]["weights"]["bm25"] = 99
        self.assertEqual(hybrid_rrf_weighted_k10.SETTINGS["weights"]["bm25"], 2.0)
        self.assertEqual(hybrid_rrf_weighted.SETTINGS, weighted_settings)

    def test_final_sixteen_and_six_per_article_limits_still_apply(self):
        """Changing rank decay cannot silently increase the answering context allowance."""
        documents = [{"body": "comet " * (128 + 96 * 19), "metadata": {"url": "crowded"}}]
        documents.extend({"body": "comet " + "stone " * 127,
                          "metadata": {"url": f"other-{i}"}} for i in range(12))
        self._prepare_sources(documents)
        hits = hybrid_rrf_weighted_k10.retrieve("comet", self.agent.path)
        counts = Counter(hit["metadata"]["location"]["document_sha256"] for hit in hits)
        self.assertEqual(len(hits), 16)
        self.assertEqual(max(counts.values()), 6)
        self.assertEqual(len({(hit["metadata"]["location"]["document_sha256"],
                               hit["metadata"]["location"]["start_char"],
                               hit["metadata"]["location"]["end_char"]) for hit in hits}), 16)

    def test_dense_only_match_remains_available(self):
        """A smaller constant does not require word search to find a passage too."""
        self._prepare_sources([
            {"body": "stone " * 128, "metadata": {"url": "unrelated"}},
            {"body": "acquired " * 128, "metadata": {"url": "meaning-match"}},
        ])
        hits = hybrid_rrf_weighted_k10.retrieve("bought", self.agent.path)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "meaning-match")

    def test_missing_and_stale_indexes_are_not_rebuilt(self):
        """The experiment still refuses absent or out-of-date source representations."""
        self.agent.ingest([{"body": "comet", "metadata": {}}])
        before = self._snapshot()
        with self.assertRaises((ValueError, FileNotFoundError)):
            hybrid_rrf_weighted_k10.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        bm25_capped_128.prepare(self.agent.path)
        dense_qwen.prepare(self.agent.path)
        self.agent.ingest([{"body": "stone", "metadata": {}}])
        before = self._snapshot()
        with self.assertRaises(ValueError):
            hybrid_rrf_weighted_k10.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)

    def test_blank_and_invalid_questions_stop_before_preparation(self):
        """Input validation must not load indexes or a local model unnecessarily."""
        with patch.object(hybrid_rrf_weighted_k10, "prepare",
                          side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(hybrid_rrf_weighted_k10.retrieve(" \n ", self.agent.path), [])
            for question in (None, 7, ["comet"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    hybrid_rrf_weighted_k10.retrieve(question, self.agent.path)


if __name__ == "__main__":
    unittest.main()
