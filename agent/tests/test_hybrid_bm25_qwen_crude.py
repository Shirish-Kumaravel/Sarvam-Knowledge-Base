"""Check the simple BM25/Qwen reference without loading models or using APIs.

Real temporary source records, FTS5 rows and vector files verify common 256-word
windows and reuse. A tiny deterministic encoder makes semantic-only matches
observable while preserving the existing 128-word index and final default.
"""

from contextlib import closing
from copy import deepcopy
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agent import create_instance
from agent.answering import workflow
from agent.answering.retrieval import bm25, dense_qwen, hybrid_bm25_qwen_crude as method
from agent.instances.storage import document_hash
from agent.tests.test_dense_qwen import FakeEncoder


class CrudeHybridTests(unittest.TestCase):
    """Keep each source/index snapshot isolated and forbid all real learned-model access."""

    def setUp(self):
        """Create real source storage with only the existing Qwen encoder boundary replaced."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        encoder = patch.object(dense_qwen, "_get_encoder", return_value=self.encoder)
        encoder.start()
        self.addCleanup(encoder.stop)
        for target in ("llm_provider.call_llm", "agent.answering.retrieval.late_interaction_mlateon._get_encoder"):
            blocked = patch(target, side_effect=AssertionError("No provider, planner or mLateOn model is allowed"))
            blocked.start()
            self.addCleanup(blocked.stop)
        dense_qwen._load_index.cache_clear()
        self.addCleanup(dense_qwen._load_index.cache_clear)

    def _snapshot(self, directory):
        """Detect rewriting, timestamp changes or new files in a source/index directory."""
        return {str(p.relative_to(directory)): (p.read_bytes(), p.stat().st_mtime_ns)
                for p in Path(directory).rglob("*") if p.is_file()}

    def test_settings_declare_256_word_equal_weight_top_eight_without_article_cap(self):
        """The simple reference remains distinct from the optimized 128-word representations."""
        expected = deepcopy(dense_qwen.SETTINGS)
        expected.update(passage_words=256, overlap_words=32, top_k=8, max_passages_per_article=None)
        self.assertEqual(method.DENSE_SETTINGS, expected)
        self.assertEqual(method.DENSE_METHOD, "dense_qwen_256")
        self.assertIsNot(method.DENSE_SETTINGS, dense_qwen.SETTINGS)
        for key, value in {"candidate_pool_per_method": 100, "rrf_k": 60, "top_k": 8,
                           "max_passages_per_article": None, "passage_words": 256,
                           "overlap_words": 32}.items():
            self.assertEqual(method.SETTINGS[key], value)
        self.assertEqual(dense_qwen.SETTINGS["passage_words"], 128)

    def test_equal_fusion_is_symmetric_and_never_applies_a_six_per_article_cap(self):
        """Both ranking lists contribute equally, with the raw union kept eligible."""
        a, b = ("a", 0, 5), ("b", 0, 5)
        words = [a, b, ("word-only-3", 0, 5), ("word-only-4", 0, 5)]
        semantic = [("dense-only-1", 0, 5), b, ("dense-only-3", 0, 5), a]
        # B's balanced ranks 2/2 beat A's ranks 1/4 with equal RRF weights.
        # Giving BM25 twice the weight would reverse this pair at constant 60.
        ranked = method.fuse_rankings(words, semantic)
        self.assertEqual(ranked[:2], [b, a])
        self.assertEqual(method.fuse_rankings(semantic, words)[:2], [b, a])
        crowded = [("one-article", i * 10, i * 10 + 5) for i in range(12)]
        self.assertEqual(method.fuse_rankings(crowded, crowded), crowded[:8])

    def test_ranges_align_and_cover_exact_unicode_source_without_touching_old_dense_index(self):
        """Preparation builds only the new vector representation and preserves every source character."""
        body = "\r\n " + " ".join([f"word{i}" for i in range(599)] + ["தமிழ்"]) + " \r\n"
        metadata = {"url": "original", "title": "Café", "nested": {"x": [None, 7]}}
        self.agent.ingest([{"body": body, "metadata": metadata}])
        source = self.agent.path / "source.sqlite3"
        source_before = source.read_bytes()
        dense_qwen.prepare(self.agent.path)
        old_dir = self.agent.path / "retrieval/dense_qwen"
        old_before = self._snapshot(old_dir)
        encoded_before = len(self.encoder.passage_calls)
        selected_default = workflow.retrieve
        original_settings = deepcopy(dense_qwen.SETTINGS)

        prepared = method.prepare(self.agent.path)
        self.assertFalse(prepared["reused"])
        self.assertEqual(prepared["passage_count"], 3)
        word_path, vector_path = method._index_paths(self.agent.path)
        self.assertEqual(word_path, self.agent.path / "retrieval/bm25/index.sqlite3")
        self.assertEqual(vector_path, self.agent.path / "retrieval/dense_qwen_256/index.npz")
        with closing(sqlite3.connect(word_path)) as database:
            rows = database.execute("SELECT docid,text,start_char,end_char FROM passages ORDER BY rowid").fetchall()
        with np.load(vector_path, allow_pickle=False) as saved:
            dense_rows = [(str(docid), int(start), int(end))
                          for docid, start, end in zip(saved["docids"], saved["starts"], saved["ends"])]
        self.assertEqual(dense_rows, [(docid, start, end) for docid, _, start, end in rows])
        self.assertEqual([len(text.split()) for _, text, _, _ in rows], [256, 256, 152])
        encoded = [text for batch in self.encoder.passage_calls[encoded_before:] for text in batch]
        self.assertEqual(encoded, [text for _, text, _, _ in rows])
        covered = set()
        for _, text, start, end in rows:
            self.assertEqual(text, body[start:end])
            covered.update(range(start, end))
        self.assertEqual(covered, set(range(len(body))))

        index_before = self._snapshot(self.agent.path / "retrieval")
        passage_calls = deepcopy(self.encoder.passage_calls)
        self.assertTrue(method.prepare(self.agent.path)["reused"])
        with patch.object(bm25, "prepare", side_effect=AssertionError("Unexpected word-index rebuild")), \
                patch.object(dense_qwen, "_prepare_index", side_effect=AssertionError("Unexpected embedding rebuild")):
            hits = method.retrieve("unmatched query", self.agent.path)
        self.assertEqual(len(hits), 3)
        for hit in hits:
            location = hit["metadata"]["location"]
            self.assertEqual(hit["text"], body[location["start_char"]:location["end_char"]])
            self.assertEqual(hit["metadata"]["source"], metadata)
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(self._snapshot(self.agent.path / "retrieval"), index_before)
        self.assertEqual(self._snapshot(old_dir), old_before)
        self.assertEqual(source.read_bytes(), source_before)
        self.assertEqual(dense_qwen.SETTINGS, original_settings)
        self.assertIs(workflow.retrieve, selected_default)
        self.assertEqual(workflow.retrieve.__module__, "agent.answering.retrieval.planned_hybrid")

    def test_raw_hundred_candidates_and_final_eight_can_all_come_from_one_article(self):
        """The simple baseline has no hidden diversity cap in either branch or final fusion."""
        self.agent.ingest([{"body": "comet " * (256 + 224 * 119),
                            "metadata": {"url": "crowded"}}])
        method.prepare(self.agent.path)
        for ranker in (method._rank_bm25, method._rank_dense):
            ranked = ranker("comet", self.agent.path)
            self.assertEqual(len(ranked), 100)
            self.assertEqual(len({row[0] for row in ranked}), 1)
        with patch.object(bm25, "prepare", side_effect=AssertionError("Unexpected word-index rebuild")), \
                patch.object(dense_qwen, "_prepare_index", side_effect=AssertionError("Unexpected embedding rebuild")):
            hits = method.retrieve("comet", self.agent.path)
        self.assertEqual(len(hits), 8)
        self.assertEqual({hit["metadata"]["source"]["url"] for hit in hits}, {"crowded"})

    def test_dense_only_meaning_match_is_available_without_any_lexical_hit(self):
        """Hybrid search preserves the embedding branch when query wording differs from the source."""
        self.agent.ingest([{"body": "stone " * 256, "metadata": {"url": "unrelated"}},
                           {"body": "acquired " * 256, "metadata": {"url": "meaning-match"}}])
        method.prepare(self.agent.path)
        self.assertEqual(method._rank_bm25("bought", self.agent.path), [])
        hits = method.retrieve("bought", self.agent.path)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "meaning-match")
        self.assertNotIn("bought", hits[0]["text"])

    def test_missing_or_changed_source_indexes_fail_during_retrieval_without_building(self):
        """Explicit preparation, not a question, owns creation and refreshing of representations."""
        self.agent.ingest([{"body": "comet", "metadata": {"url": "old"}}])
        before = self._snapshot(self.agent.path)
        with patch.object(bm25, "prepare", side_effect=AssertionError("Unexpected word-index build")), \
                patch.object(dense_qwen, "_prepare_index", side_effect=AssertionError("Unexpected vector build")):
            with self.assertRaises((ValueError, FileNotFoundError)):
                method.retrieve("comet", self.agent.path)
        self.assertEqual(self._snapshot(self.agent.path), before)
        method.prepare(self.agent.path)
        self.agent.ingest([{"body": "stone", "metadata": {"url": "added"}}])
        before = self._snapshot(self.agent.path)
        with patch.object(bm25, "prepare", side_effect=AssertionError("Unexpected word-index refresh")), \
                patch.object(dense_qwen, "_prepare_index", side_effect=AssertionError("Unexpected vector refresh")):
            with self.assertRaises(ValueError):
                method.retrieve("comet", self.agent.path)
        self.assertEqual(self._snapshot(self.agent.path), before)

    def test_blank_or_nonstring_questions_stop_before_model_or_index_access(self):
        """Invalid questions do not accidentally create an index or load model assets."""
        missing = self.agent.path / "missing"
        with patch.object(dense_qwen, "_get_encoder", side_effect=AssertionError("Unexpected encoder")):
            self.assertEqual(method.retrieve(" \n\t ", missing), [])
            for question in (None, 7, ["question"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    method.retrieve(question, missing)
        self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
