"""Verify BM25/mLateOn reranking without real models, planning or network calls.

The integration fixture uses real temporary sources and aligned component
indexes. Only the learned encoder and reranker are replaced. A high-value
passage late inside a crowded article must reach scoring before final caps.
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
    bm25_capped_128, dense_qwen, hybrid_bm25_mlateon as baseline,
    hybrid_bm25_mlateon_rerank as method, hybrid_rrf_rerank as reranking,
    late_interaction_mlateon,
)
from agent.answering.retrieval.hybrid_rrf_rerank.reranker import DEFAULT_INSTRUCTION
from agent.answering.retrieval.passages import make_passage
from agent.instances.storage import document_hash
from agent.tests.test_hybrid_rrf_rerank import FakeReranker
from agent.tests.test_late_interaction_mlateon import FakeEncoder


class ModelFreeRerankTests(unittest.TestCase):
    """Exercise the new method against immutable existing component representations."""

    def setUp(self):
        """Keep storage real while blocking every external model/provider boundary."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder, self.scorer = FakeEncoder(), FakeReranker()
        for owner, name, value in ((late_interaction_mlateon, "_get_encoder", self.encoder),
                                   (reranking, "_get_reranker", self.scorer)):
            replacement = patch.object(owner, name, return_value=value)
            replacement.start()
            self.addCleanup(replacement.stop)
        for target in ("llm_provider.call_llm",):
            blocked = patch(target, side_effect=AssertionError("No provider or planner calls are allowed"))
            blocked.start()
            self.addCleanup(blocked.stop)
        blocked = patch.object(dense_qwen, "_get_encoder", side_effect=AssertionError("Unexpected Qwen encoder"))
        blocked.start()
        self.addCleanup(blocked.stop)
        for cached in (late_interaction_mlateon._load_index, baseline._check_alignment):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def _prepare_components(self, documents):
        """Construct only the small fake-vector indexes needed before the reuse-only test."""
        self.agent.ingest(documents)
        bm25_capped_128.prepare(self.agent.path)
        late_interaction_mlateon.prepare(self.agent.path)

    def _snapshot(self):
        """Detect rewrites, timestamp changes or newly created files inside the instance."""
        return {str(p.relative_to(self.agent.path)): (p.read_bytes(), p.stat().st_mtime_ns)
                for p in self.agent.path.rglob("*") if p.is_file()}

    def test_settings_add_only_body_reranking_and_keep_the_original_hybrid_independent(self):
        """The candidate generator and final allowance remain the saved BM25/mLateOn policy."""
        expected = deepcopy(baseline.SETTINGS)
        expected.update(rerank_candidates=100, reranker_input="body",
                        reranker_instruction=DEFAULT_INSTRUCTION)
        self.assertEqual(method.METHOD, "hybrid_bm25_mlateon_rerank")
        self.assertEqual(method.SETTINGS, expected)
        self.assertIsNot(method.SETTINGS["weights"], baseline.SETTINGS["weights"])
        self.assertEqual((method.SETTINGS["top_k"], method.SETTINGS["max_passages_per_article"]), (16, 6))

    def test_preparation_copies_nested_provenance_and_reranker_identity(self):
        """Adding reranker metadata cannot relabel or mutate a saved baseline record."""
        record = {"method": "hybrid_bm25_mlateon", "settings": deepcopy(baseline.SETTINGS),
                  "reused": True, "passage_count": 100,
                  "encoder": {"model": "fake-mLateOn", "provenance": {"revision": "original"}}}
        before = deepcopy(record)
        with patch.object(baseline, "prepare", return_value=record) as prepare:
            result = method.prepare(self.agent.path)
        prepare.assert_called_once_with(self.agent.path)
        self.assertEqual(result["method"], method.METHOD)
        self.assertEqual(result["settings"], method.SETTINGS)
        self.assertEqual(result["reranker"], self.scorer.identity)
        result["settings"]["weights"]["bm25"] = 99
        result["encoder"]["provenance"]["revision"] = "modified"
        result["reranker"]["model"] = "modified"
        self.assertEqual(record, before)
        self.assertEqual(self.scorer.identity["model"], "fake-reranker")
        self.assertEqual(method.SETTINGS["weights"]["bm25"], 2)

    def test_hundred_candidate_pool_precedes_caps_and_late_crowded_source_passage_can_win(self):
        """A passage rejected by the old final cap can be promoted without re-encoding sources."""
        body = "comet " * (128 + 96 * 79 - 1) + "priority"
        documents = [{"body": body, "metadata": {"url": "crowded", "title": "Café தமிழ்",
                                                "nested": {"values": [None, 7]}}}]
        documents += [{"body": "stone " * 128, "metadata": {"url": f"other-{i}"}} for i in range(20)]
        self._prepare_components(documents)
        self.assertFalse(any("priority" in passage["text"]
                             for passage in baseline.retrieve("comet", self.agent.path)))
        before, passage_calls = self._snapshot(), deepcopy(self.encoder.passage_calls)
        baseline_settings = deepcopy(baseline.SETTINGS)
        with patch.object(bm25_capped_128, "prepare", side_effect=AssertionError("Unexpected word-index build")), \
                patch.object(late_interaction_mlateon, "prepare", side_effect=AssertionError("Unexpected vector build")), \
                patch.object(self.encoder, "encode_passages", side_effect=AssertionError("Unexpected document encoding")), \
                patch.object(baseline, "fuse_rankings", wraps=baseline.fuse_rankings) as fuse:
            prepared = method.prepare(self.agent.path)
            candidates = method.get_candidates("comet", self.agent.path)
            self.assertEqual(len(candidates), 100)
            counts = Counter(p["metadata"]["location"]["document_sha256"] for p in candidates)
            self.assertEqual(max(counts.values()), 80)
            self.assertEqual(fuse.call_args.kwargs, {"top_k": 100, "max_passages_per_article": 100, "rrf_k": 10})
            self.assertEqual(self.scorer.calls, [])
            passages = method.retrieve("comet", self.agent.path)
        self.assertEqual(prepared["method"], method.METHOD)
        self.assertTrue(prepared["reused"])
        self.assertEqual(len(passages), 16)
        self.assertIn("priority", passages[0]["text"])
        final_counts = Counter(p["metadata"]["location"]["document_sha256"] for p in passages)
        self.assertEqual(max(final_counts.values()), 6)
        self.assertEqual(len(self.scorer.calls), 1)
        question, texts, instruction = self.scorer.calls[0]
        self.assertEqual(question, "comet")
        self.assertEqual(texts, [p["text"] for p in candidates])
        self.assertEqual(instruction, DEFAULT_INSTRUCTION)
        self.assertEqual(len(texts), 100)
        self.assertGreater(next(i for i, text in enumerate(texts) if "priority" in text), 6)
        by_url = {document["metadata"]["url"]: document for document in documents}
        for passage in passages:
            metadata, location = passage["metadata"]["source"], passage["metadata"]["location"]
            document = by_url[metadata["url"]]
            self.assertEqual(passage["text"], document["body"][location["start_char"]:location["end_char"]])
            self.assertEqual(metadata, document["metadata"])
            self.assertEqual(location["document_sha256"], document_hash(document["body"], metadata))
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(self._snapshot(), before)
        self.assertEqual(baseline.SETTINGS, baseline_settings)

    def test_missing_stale_or_changed_model_representations_are_refused_without_builds(self):
        """Preparation cannot repair indexes or silently switch their source/model identity."""
        self.agent.ingest([{"body": "comet evidence", "metadata": {"url": "old"}}])
        before = self._snapshot()
        with patch.object(bm25_capped_128, "prepare", side_effect=AssertionError("Unexpected word-index build")), \
                patch.object(late_interaction_mlateon, "prepare", side_effect=AssertionError("Unexpected vector build")):
            with self.assertRaises((ValueError, FileNotFoundError)):
                method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        bm25_capped_128.prepare(self.agent.path)
        late_interaction_mlateon.prepare(self.agent.path)
        method.prepare(self.agent.path)
        before = self._snapshot()
        self.encoder.identity = {**self.encoder.identity, "revision": "changed"}
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        self.encoder.identity["revision"] = "test-v1"
        self.agent.ingest([{"body": "stone added", "metadata": {"url": "new"}}])
        before = self._snapshot()
        with patch.object(bm25_capped_128, "prepare", side_effect=AssertionError("Unexpected word-index refresh")), \
                patch.object(late_interaction_mlateon, "prepare", side_effect=AssertionError("Unexpected vector refresh")):
            with self.assertRaises(ValueError):
                method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)

    def test_invalid_questions_or_shortlist_limits_stop_before_search(self):
        """Blank input and malformed limits need no source files or learned model work."""
        missing = self.agent.path / "missing"
        with patch.object(method, "prepare", side_effect=AssertionError("Unexpected preparation")), \
                patch.object(baseline, "_rank_bm25", side_effect=AssertionError("Unexpected search")):
            self.assertEqual(method.retrieve(" \n ", missing), [])
            self.assertEqual(method.get_candidates(" \n ", missing), [])
            for question in (None, 9, ["question"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    method.retrieve(question, missing)
                with self.subTest(candidate_question=question), self.assertRaises(ValueError):
                    method.get_candidates(question, missing)
            for limit in (0, -1, True, 1.5):
                with self.subTest(limit=limit), self.assertRaises(ValueError):
                    method.get_candidates("question", missing, limit=limit)
        self.assertEqual(self.scorer.calls, [])

    def test_empty_sources_or_shortlists_do_not_call_the_reranker(self):
        """The empty path returns no evidence rather than sending an empty scoring batch."""
        with patch.object(method, "prepare", return_value={"passage_count": 0}), \
                patch.object(method, "get_candidates", side_effect=AssertionError("Unexpected search")), \
                patch.object(reranking, "_get_reranker", side_effect=AssertionError("Unexpected scorer")):
            self.assertEqual(method.retrieve("question", self.agent.path), [])
        with patch.object(method, "prepare", return_value={"passage_count": 1}), \
                patch.object(method, "get_candidates", return_value=[]), \
                patch.object(reranking, "_get_reranker", side_effect=AssertionError("Unexpected scorer")):
            self.assertEqual(method.retrieve("question", self.agent.path), [])

    def test_bad_score_count_shape_and_nonfinite_values_reach_shared_validation(self):
        """The wrapper cannot ignore malformed output or misalign scores and source passages."""
        candidates = [make_passage(body, {"url": str(i)}, 0, len(body))
                      for i, body in enumerate(["First original.", "Second original."])]
        with patch.object(method, "prepare", return_value={"passage_count": 2}), \
                patch.object(method, "get_candidates", return_value=candidates):
            for scores in ([1], [1, 2, 3], [[1], [2]], [np.nan, 1], [1, np.inf]):
                with self.subTest(scores=scores), \
                        patch.object(self.scorer, "score", return_value=scores), self.assertRaises(ValueError):
                    method.retrieve("question", self.agent.path)


if __name__ == "__main__":
    unittest.main()
