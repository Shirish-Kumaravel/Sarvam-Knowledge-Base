"""Check reuse-only BM25/mLateOn fusion without loading either real model.

Sources and both index formats are real temporary files. Only neural encoding
is replaced, allowing the tests to verify the raw candidate depth, fusion,
source locations and refusal to rebuild an incompatible representation.
"""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agent import create_instance
from agent.answering.retrieval import (
    bm25_capped_128, dense_qwen, hybrid_bm25_mlateon as method,
    hybrid_rrf, late_interaction_mlateon,
)
from agent.instances.storage import document_hash
from agent.tests.test_late_interaction_mlateon import FakeEncoder


class FusionPolicyTests(unittest.TestCase):
    """Exercise the agreed rank-combination rules directly, without any file access."""

    def test_controlled_settings_and_twice_the_word_search_contribution(self):
        """Rank-one BM25 keeps more influence than a semantic-only rank-one hit."""
        self.assertEqual(method.SETTINGS["weights"], {"bm25": 2.0, "mlateon": 1.0})
        self.assertEqual(tuple(method.SETTINGS[key] for key in
                               ("passage_words", "overlap_words", "candidate_pool_per_method",
                                "rrf_k", "top_k", "max_passages_per_article")),
                         (128, 32, 100, 10, 16, 6))
        word = [(f"word-{i:02}", 0, 5) for i in range(20)]
        # A shared hit at word rank 20 / semantic rank 1 scores 2/30 + 1/11.
        # It belongs below word rank 2 (2/12), above word rank 3 (2/13).
        ranked = method.fuse_rankings(word, [word[-1]], top_k=30)
        self.assertEqual(ranked[:4], [word[0], word[1], word[-1], word[2]])

    def test_duplicates_count_once_and_score_ties_use_best_component_rank(self):
        """Duplicate component rows cannot vote repeatedly; ties remain deterministic."""
        a, b, c = ("a", 0, 5), ("b", 0, 5), ("c", 0, 5)
        self.assertEqual(method.fuse_rankings([a, a, b], [b, c, c]), [b, a, c])
        word = [(f"word-{i:02}", 0, 5) for i in range(12)]
        semantic = ("z-semantic", 0, 5)
        ranked = method.fuse_rankings(word, [semantic], top_k=30)
        # 1/(10+1) equals 2/(10+12); the semantic hit's best rank is 1.
        self.assertLess(ranked.index(semantic), ranked.index(word[-1]))
        self.assertEqual(method.fuse_rankings(word, [semantic], top_k=30), ranked)

    def test_article_cap_is_applied_after_combining_candidate_rankings(self):
        """A crowded article cannot prevent later eligible articles filling sixteen slots."""
        crowded = [("crowded", i * 10, i * 10 + 5) for i in range(20)]
        others = [(f"other-{i:02}", 0, 5) for i in range(12)]
        selected = method.fuse_rankings(crowded + others, [], top_k=16,
                                       max_passages_per_article=6)
        self.assertEqual(selected, crowded[:6] + others[:10])
        self.assertEqual(max(Counter(row[0] for row in selected).values()), 6)


class ReusedIndexTests(unittest.TestCase):
    """Run the public method against source and representation files isolated per test."""

    def setUp(self):
        """Create one source instance and replace only mLateOn's neural boundary."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        encoder_patch = patch.object(late_interaction_mlateon, "_get_encoder",
                                     return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)
        for cached in (late_interaction_mlateon._load_index, method._check_alignment):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def _prepare_components(self, documents):
        """Create fixture indexes once, before testing the new method's reuse-only path."""
        self.agent.ingest(documents)
        bm25_capped_128.prepare(self.agent.path)
        late_interaction_mlateon.prepare(self.agent.path)

    def _snapshot(self):
        """Detect new files, rewritten bytes or timestamps anywhere in the test instance."""
        return {str(path.relative_to(self.agent.path)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in self.agent.path.rglob("*") if path.is_file()}

    def _rewrite_mlate_index(self, change):
        """Change a specific fixture field so compatibility failures can be tested."""
        path = self.agent.path / "retrieval/late_interaction_mlateon/index.npz"
        with np.load(path, allow_pickle=False) as stored:
            values = {name: stored[name] for name in stored.files}
        change(values)
        with path.open("wb") as stream:
            np.savez(stream, **values)
        late_interaction_mlateon._load_index.cache_clear()
        method._check_alignment.cache_clear()

    def test_real_retrieval_reuses_indexes_and_preserves_exact_sources(self):
        """Only a new question is encoded; neither source data nor component indexes change."""
        body = "\r\n " + " ".join(["comet"] * 299 + ["தமிழ்"]) + "\r\n"
        metadata = {"title": "café", "source": "News", "nested": {"values": [None, 7]}}
        self._prepare_components([{"body": body, "metadata": metadata}])
        before = self._snapshot()
        calls = deepcopy(self.encoder.passage_calls)
        original_settings = deepcopy(method.SETTINGS)
        with patch.object(bm25_capped_128, "prepare", side_effect=AssertionError("Unexpected word-index build")), \
                patch.object(late_interaction_mlateon, "prepare", side_effect=AssertionError("Unexpected vector build")), \
                patch.object(dense_qwen, "_get_encoder", side_effect=AssertionError("Unexpected Qwen model")), \
                patch.object(hybrid_rrf, "prepare", side_effect=AssertionError("Unexpected old hybrid preparation")), \
                patch("llm_provider.call_llm", side_effect=AssertionError("Unexpected API call")):
            prepared = method.prepare(self.agent.path)
            hits = method.retrieve("comet", self.agent.path)
        self.assertEqual(prepared["method"], "hybrid_bm25_mlateon")
        self.assertTrue(prepared["reused"])
        self.assertEqual(prepared["settings"], original_settings)
        self.assertEqual(self.encoder.passage_calls, calls)
        self.assertEqual(self.encoder.query_calls, ["comet"])
        self.assertEqual(self.encoder.score_calls, [3])
        self.assertEqual(self._snapshot(), before)
        self.assertFalse((self.agent.path / "retrieval/hybrid_bm25_mlateon").exists())
        self.assertEqual(len(hits), 3)
        for hit in hits:
            location = hit["metadata"]["location"]
            self.assertEqual(hit["text"], body[location["start_char"]:location["end_char"]])
            self.assertEqual(hit["metadata"]["source"], metadata)
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))
        prepared["settings"]["weights"]["bm25"] = 99
        self.assertEqual(method.SETTINGS, original_settings)

    def test_semantic_only_hits_remain_available_when_word_search_has_no_match(self):
        """The semantic branch can recover an acquired/bought match without a word hit."""
        self._prepare_components([{"body": "stone " * 128, "metadata": {"url": "unrelated"}},
                                  {"body": "acquired " * 128, "metadata": {"url": "meaning-match"}}])
        self.assertEqual(method._rank_bm25("bought", self.agent.path), [])
        hits = method.retrieve("bought", self.agent.path)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "meaning-match")
        self.assertFalse((self.agent.path / "retrieval/dense_qwen").exists())

    def test_each_branch_returns_one_hundred_raw_candidates_before_article_caps(self):
        """A long article may fill a raw shortlist; an early cap must not alter its ranks."""
        self._prepare_components([
            {"body": "comet " * (128 + 96 * 119), "metadata": {"url": "crowded"}},
            {"body": "stone " * 128, "metadata": {"url": "other"}},
        ])
        prepared = method.prepare(self.agent.path)
        self.assertEqual(prepared["passage_count"], 121)
        word = method._rank_bm25("comet", self.agent.path)
        semantic = method._rank_mlateon("comet", self.agent.path)
        for rows in (word, semantic):
            self.assertEqual(len(rows), 100)
            self.assertEqual(len({row[0] for row in rows}), 1)
            self.assertEqual(len(set(rows)), 100)
        self.assertEqual(self.encoder.score_calls, [121])

    def test_final_retrieval_keeps_sixteen_unique_passages_and_cap_six(self):
        """The shared output allowance remains fixed after the wider raw searches."""
        docs = [{"body": "comet " * (128 + 96 * 19), "metadata": {"url": "crowded"}}]
        docs += [{"body": "comet " * 128, "metadata": {"url": f"other-{i}"}} for i in range(12)]
        self._prepare_components(docs)
        hits = method.retrieve("comet", self.agent.path)
        locations = [hit["metadata"]["location"] for hit in hits]
        self.assertEqual(len(hits), 16)
        self.assertEqual(max(Counter(row["document_sha256"] for row in locations).values()), 6)
        self.assertEqual(len({(row["document_sha256"], row["start_char"], row["end_char"])
                              for row in locations}), 16)

    def test_missing_stale_or_changed_encoder_indexes_are_never_rebuilt(self):
        """Preparation refuses absent representations, new content and changed model identity."""
        self.agent.ingest([{"body": "comet", "metadata": {}}])
        before = self._snapshot()
        with self.assertRaises((ValueError, FileNotFoundError)):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        bm25_capped_128.prepare(self.agent.path)
        before = self._snapshot()
        with self.assertRaises((ValueError, FileNotFoundError)):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        late_interaction_mlateon.prepare(self.agent.path)
        self.encoder.identity = {**self.encoder.identity, "revision": "changed"}
        before = self._snapshot()
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        self.encoder.identity["revision"] = "test-v1"
        self.agent.ingest([{"body": "stone", "metadata": {}}])
        before = self._snapshot()
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)

    def test_differently_aligned_passages_are_rejected(self):
        """Equal row counts alone cannot make mismatched source windows safe to fuse."""
        self._prepare_components([{"body": "comet " * 300, "metadata": {}}])
        method.prepare(self.agent.path)

        def shift_first_start(values):
            """Keep a valid range but break its agreement with the word-search row."""
            values["starts"][0] += 1

        self._rewrite_mlate_index(shift_first_start)
        before = self._snapshot()
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)

    def test_empty_indexes_and_invalid_or_blank_questions_need_no_encoding(self):
        """Blank/invalid questions stop before preparation; an empty corpus returns no hits."""
        with patch.object(method, "prepare", side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(method.retrieve(" \n ", self.agent.path), [])
            for question in (None, 7, ["comet"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    method.retrieve(question, self.agent.path)
        self._prepare_components([])
        self.assertEqual(method.prepare(self.agent.path)["passage_count"], 0)
        self.assertEqual(method.retrieve("anything", self.agent.path), [])
        self.assertEqual(self.encoder.query_calls, [])

    def test_misaligned_or_nonfinite_semantic_scores_cannot_be_fused(self):
        """Invalid neural output fails instead of contributing arbitrary rank positions."""
        self._prepare_components([{"body": "comet", "metadata": {}}])
        method.prepare(self.agent.path)
        for scores in (np.asarray([np.nan]), np.asarray([]), np.asarray([[1.0]])):
            with self.subTest(shape=scores.shape):
                with patch.object(self.encoder, "score", return_value=scores):
                    with self.assertRaises(ValueError):
                        method._rank_mlateon("comet", self.agent.path)


if __name__ == "__main__":
    unittest.main()
