"""Verify local reranking without GPU inference or paid model calls.

Real temporary source records and component indexes exercise the retrieval
boundary. Small fake encoders/scorers replace learned models, keeping these
checks separate from the recorded live benchmark and local timing pilot.
"""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent import create_instance
from agent.answering.retrieval import bm25_capped_128, dense_qwen, hybrid_rrf_weighted_k10
from agent.answering.retrieval import hybrid_rrf_rerank as rerank
from agent.answering.retrieval.hybrid_rrf_rerank import reranker
from agent.answering.retrieval.passages import make_passage
from agent.instances.storage import document_hash
from agent.tests.test_dense_qwen import FakeEncoder


class FakeReranker:
    """Prioritize a known late candidate so selection changes are observable."""

    def __init__(self):
        """Expose lightweight provenance and keep calls for boundary assertions."""
        self.identity = {"model": "fake-reranker", "revision": "offline-test"}
        self.calls = []

    def score(self, question, passages, *, instruction):
        """Use only supplied text and preserve the candidate-to-score order."""
        self.calls.append((question, list(passages), instruction))
        return np.asarray([1.0 if "priority" in text else 0.0 for text in passages], dtype=np.float32)


class RerankSelectionTests(unittest.TestCase):
    """Check selection by content score without losing the context allowance."""

    def _passage(self, body, start=0, end=None, **metadata):
        """Build the exact public passage structure used by real methods."""
        return make_passage(body, metadata, start, len(body) if end is None else end)

    def test_scores_change_order_and_equal_scores_preserve_candidate_order(self):
        """Reranking uses scores, with the existing RRF order breaking ties."""
        candidates = [self._passage(f"body {i}", url=str(i)) for i in range(4)]
        before = deepcopy(candidates)
        selected = rerank.select_passages(candidates, [0.1, 0.8, 0.8, -0.2])
        self.assertEqual(selected, [candidates[1], candidates[2], candidates[0], candidates[3]])
        self.assertEqual(candidates, before)

    def test_article_cap_uses_source_fingerprint_not_publisher_or_url(self):
        """Several passages of one source share a cap; distinct source versions do not."""
        candidates = [self._passage("first source " * 100, i, i + 20,
                                    url="shared", publisher="same") for i in range(10)]
        candidates += [self._passage(f"another body {i}", url="shared", publisher="same")
                       for i in range(15)]
        selected = rerank.select_passages(candidates, np.arange(len(candidates), 0, -1))
        counts = Counter(p["metadata"]["location"]["document_sha256"] for p in selected)
        self.assertEqual(len(selected), 16)
        self.assertEqual(max(counts.values()), 6)
        self.assertEqual(len(counts), 11)

    def test_bad_score_count_shape_and_nonfinite_values_are_rejected(self):
        """A broken scorer must not silently misalign passages or sort NaNs."""
        candidates = [self._passage("one"), self._passage("two")]
        for scores in ([1.0], [1.0, 2.0, 3.0], [[1.0], [2.0]], [np.nan, 0], [0, np.inf]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                rerank.select_passages(candidates, scores)
        self.assertEqual(rerank.select_passages([], []), [])


class RerankIndexTests(unittest.TestCase):
    """Keep the source/index lifecycle real and replace only expensive model execution."""

    def setUp(self):
        """Create isolated source records and deterministic local model substitutes."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        self.scorer = FakeReranker()
        for owner, name, value in ((dense_qwen, "_get_encoder", self.encoder),
                                   (rerank, "_get_reranker", self.scorer)):
            selected = patch.object(owner, name, return_value=value)
            selected.start()
            self.addCleanup(selected.stop)

    def _prepare(self, documents):
        """Build the two existing representations once, outside the operation under test."""
        self.agent.ingest(documents)
        bm25_capped_128.prepare(self.agent.path)
        dense_qwen.prepare(self.agent.path)

    def _snapshot(self):
        """Detect writes to existing source records and derived representations."""
        return {str(p.relative_to(self.agent.path)): (p.read_bytes(), p.stat().st_mtime_ns)
                for p in self.agent.path.rglob("*") if p.is_file()}

    def test_fifty_candidate_shortlist_precedes_the_six_per_article_cap(self):
        """The reranker may inspect more than six regions from one promising source."""
        self._prepare([{"body": "comet " * (128 + 96 * 59), "metadata": {"url": "crowded"}}])
        before = self._snapshot()
        with patch.object(rerank.hybrid.weighted, "fuse_rankings",
                          wraps=rerank.hybrid.weighted.fuse_rankings) as fusion:
            candidates = rerank.get_candidates("comet", self.agent.path, limit=50)
        self.assertEqual(len(candidates), 50)
        self.assertEqual(len({p["metadata"]["location"]["document_sha256"] for p in candidates}), 1)
        self.assertEqual(fusion.call_args.kwargs,
                         {"top_k": 50, "max_passages_per_article": 50, "rrf_k": 10})
        self.assertEqual(self.scorer.calls, [])
        self.assertEqual(self._snapshot(), before)
        self.assertEqual(len(rerank.select_passages(candidates, np.zeros(50))), 6)

    def test_retrieval_promotes_late_candidate_without_builds_or_source_mutation(self):
        """A candidate outside the old sixteen can reach answering with exact metadata."""
        documents = [{"body": "comet " * 127 + f"ordinary{i}",
                      "metadata": {"url": str(i), "nested": {"values": [None, "தமிழ்"]}}}
                     for i in range(23)]
        documents.append({"body": "comet " * 127 + "priority",
                          "metadata": {"url": "priority", "title": "café"}})
        self._prepare(documents)
        before = self._snapshot()
        base_settings = deepcopy(hybrid_rrf_weighted_k10.SETTINGS)
        passage_calls = deepcopy(self.encoder.passage_calls)
        with patch.object(bm25_capped_128, "prepare", side_effect=AssertionError("Unexpected index build")), \
                patch.object(dense_qwen, "prepare", side_effect=AssertionError("Unexpected embedding build")), \
                patch.object(dense_qwen, "_prepare_index", side_effect=AssertionError("Unexpected embedding build")), \
                patch("llm_provider.call_llm", side_effect=AssertionError("Unexpected paid call")):
            prepared = rerank.prepare(self.agent.path)
            hits = rerank.retrieve("comet", self.agent.path)
        self.assertTrue(prepared["reused"])
        self.assertEqual(prepared["method"], "hybrid_rrf_rerank")
        self.assertEqual(prepared["settings"]["rerank_candidates"], 50)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "priority")
        self.assertEqual(len(hits), 16)
        self.assertEqual(len(self.scorer.calls), 1)
        question, texts, instruction = self.scorer.calls[0]
        self.assertEqual(question, "comet")
        self.assertEqual(len(texts), 24)
        self.assertEqual(texts[-1], documents[-1]["body"])
        self.assertEqual(instruction, reranker.DEFAULT_INSTRUCTION)
        by_url = {d["metadata"]["url"]: d for d in documents}
        for hit in hits:
            document = by_url[hit["metadata"]["source"]["url"]]
            location = hit["metadata"]["location"]
            self.assertEqual(hit["text"], document["body"][location["start_char"]:location["end_char"]])
            self.assertEqual(hit["metadata"]["source"], document["metadata"])
            self.assertEqual(location["document_sha256"], document_hash(document["body"], document["metadata"]))
        self.assertEqual(self._snapshot(), before)
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(hybrid_rrf_weighted_k10.SETTINGS, base_settings)
        self.assertFalse((self.agent.path / "retrieval/hybrid_rrf_rerank").exists())

    def test_missing_indexes_and_invalid_questions_do_not_trigger_paid_or_build_calls(self):
        """The new stage preserves explicit readiness and input-validation boundaries."""
        self.agent.ingest([{"body": "comet", "metadata": {}}])
        before = self._snapshot()
        with self.assertRaises((ValueError, FileNotFoundError)):
            rerank.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        with patch.object(rerank, "prepare", side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(rerank.retrieve(" \n ", self.agent.path), [])
            for question in (None, 9, ["question"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    rerank.retrieve(question, self.agent.path)


class QwenRerankerBoundaryTests(unittest.TestCase):
    """Check prompt/token/score contracts without importing a learned model."""

    def setUp(self):
        """Bypass loading and provide just the tokenizer/predict operations scoring uses."""
        self.scorer = reranker.QwenReranker.__new__(reranker.QwenReranker)
        self.scorer.model = SimpleNamespace(
            prompts={"query": reranker.DEFAULT_INSTRUCTION},
            tokenizer=Mock(),
            predict=Mock(return_value=np.asarray([1.25, -2.0], dtype=np.float32)),
        )
        self.scorer.model.tokenizer.apply_chat_template.return_value = [10, 20, 30]

    def test_complete_pairs_use_explicit_token_ids_and_nontruncating_batch_eight(self):
        """Count token IDs rather than BatchEncoding keys, then retain score alignment."""
        scores = self.scorer.score("question", ["passage one", "passage two"],
                                   instruction=reranker.DEFAULT_INSTRUCTION)
        np.testing.assert_array_equal(scores, [1.25, -2.0])
        self.assertEqual(self.scorer.model.tokenizer.apply_chat_template.call_count, 2)
        for call in self.scorer.model.tokenizer.apply_chat_template.call_args_list:
            self.assertIs(call.kwargs["return_dict"], False)
            self.assertIs(call.kwargs["truncation"], False)
            self.assertEqual([entry["role"] for entry in call.args[0]], ["system", "query", "document"])
        kwargs = self.scorer.model.predict.call_args.kwargs
        self.assertEqual(kwargs["batch_size"], 8)
        self.assertIs(kwargs["processing_kwargs"]["text"]["truncation"], False)
        self.assertEqual(kwargs["processing_kwargs"]["text"]["logits_to_keep"], 1)
        self.assertEqual(self.scorer.model.predict.call_args.args[0],
                         [("question", "passage one"), ("question", "passage two")])

    def test_oversized_later_pair_rejects_whole_request_before_prediction(self):
        """An oversized candidate is never silently shortened or partially scored."""
        self.scorer.model.tokenizer.apply_chat_template.side_effect = [[1], [1] * 32769]
        with self.assertRaises(ValueError):
            self.scorer.score("question", ["short", "too long"], instruction=reranker.DEFAULT_INSTRUCTION)
        self.scorer.model.predict.assert_not_called()

    def test_unexpected_tokenizer_shape_cannot_masquerade_as_a_short_pair(self):
        """Protect against the observed dict-length-of-two tokenizer API pitfall."""
        self.scorer.model.tokenizer.apply_chat_template.return_value = {"input_ids": [1], "attention_mask": [1]}
        with self.assertRaises(ValueError):
            self.scorer.score("question", ["passage"], instruction=reranker.DEFAULT_INSTRUCTION)
        self.scorer.model.predict.assert_not_called()

    def test_invalid_prediction_count_shape_and_values_are_rejected(self):
        """Never pass a misaligned or nonfinite score vector into passage selection."""
        for values in ([1.0], [[1.0], [2.0]], [np.nan, 1.0], [1.0, np.inf]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.scorer.model.predict.return_value = np.asarray(values)
                self.scorer.score("question", ["one", "two"], instruction=reranker.DEFAULT_INSTRUCTION)


if __name__ == "__main__":
    unittest.main()
