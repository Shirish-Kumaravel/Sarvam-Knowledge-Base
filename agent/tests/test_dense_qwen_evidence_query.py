"""Check a question-instruction experiment without loading a local model.

The real source store, body-only index and cosine ranking remain in use. Only
the expensive encoder is replaced, allowing the tests to verify that changing
question encoding never re-encodes passages or changes baseline configuration.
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
from agent.answering.retrieval import dense_qwen, dense_qwen_evidence_query
from agent.answering.retrieval.dense_qwen.encoder import MAX_TOKENS, QUERY_PROMPT as BASELINE_PROMPT
from agent.instances.storage import document_hash
from agent.tests.test_dense_qwen import FakeEncoder


INSTRUCTION = (
    "Given a multi-part question, retrieve passages that help verify or refute "
    "one or more of its factual conditions."
)


class EvidenceQueryTests(unittest.TestCase):
    """Exercise independent question encoding against the unchanged body index."""

    def setUp(self):
        """Create temporary sources and replace model operations with tiny vectors."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        self.encoder.model = SimpleNamespace(
            prompts={"query": BASELINE_PROMPT, "document": ""},
            tokenizer=Mock(return_value={"input_ids": [10, 20, 30]}),
            encode=Mock(side_effect=self._model_vectors),
        )
        encoder_patch = patch.object(dense_qwen, "_get_encoder", return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)
        self.index_dir = self.agent.path / "retrieval" / "dense_qwen"

    def _model_vectors(self, texts, **kwargs):
        """Produce known query vectors while retaining all prompt kwargs for inspection."""
        return np.asarray([self.encoder._vector(text) for text in texts], dtype=np.float32)

    def _snapshot(self, directory):
        """Detect file replacement or rewriting in any original representation."""
        return {str(path.relative_to(directory)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in directory.rglob("*") if path.is_file()}

    def test_custom_instruction_is_query_only_and_does_not_mutate_model_prompts(self):
        """The complete question uses an explicit prompt override, leaving defaults intact."""
        question = "Which company bought the comet business?"
        previous = deepcopy(self.encoder.model.prompts)
        self.encoder.model.encode.side_effect = None
        self.encoder.model.encode.return_value = np.asarray([[3, 4, 0, 0]], dtype=np.float16)
        vector = dense_qwen_evidence_query._encode_query(question)

        self.assertEqual(dense_qwen_evidence_query.QUERY_INSTRUCTION, INSTRUCTION)
        self.assertEqual(dense_qwen_evidence_query.QUERY_PROMPT,
                         "Instruct: " + INSTRUCTION + "\nQuery:")
        self.encoder.model.tokenizer.assert_called_once_with(
            dense_qwen_evidence_query.QUERY_PROMPT + question, truncation=False)
        args, kwargs = self.encoder.model.encode.call_args
        self.assertEqual(args[0], [question])
        self.assertEqual(kwargs["prompt"], dense_qwen_evidence_query.QUERY_PROMPT)
        self.assertIsNone(kwargs.get("prompt_name"))
        self.assertEqual(self.encoder.model.prompts, previous)
        self.assertEqual(self.encoder.query_calls, [])
        self.assertEqual(vector.dtype, np.float32)
        np.testing.assert_allclose(vector, [0.6, 0.8, 0, 0])
        self.assertNotEqual(dense_qwen_evidence_query.QUERY_PROMPT, BASELINE_PROMPT)

    def test_prepare_reuses_exact_passage_index_and_reports_question_policy_separately(self):
        """Changing the query instruction neither copies nor rebuilds passage vectors."""
        body = "\r\n " + " ".join([f"w{i}" for i in range(299)] + ["தமிழ்"]) + "\r\n"
        metadata = {"title": "café", "source": "News", "nested": {"values": [None, 7]}}
        self.agent.ingest([{"body": body, "metadata": metadata}])
        baseline = dense_qwen.prepare(self.agent.path)
        previous = self._snapshot(self.agent.path)
        encoded_before = deepcopy(self.encoder.passage_calls)

        prepared = dense_qwen_evidence_query.prepare(self.agent.path)
        hits = dense_qwen_evidence_query.retrieve("question", self.agent.path)

        self.assertEqual(prepared["method"], "dense_qwen_evidence_query")
        self.assertTrue(prepared["reused"])
        self.assertEqual(prepared["passage_index_method"], "dense_qwen")
        self.assertEqual(prepared["passage_encoder"], baseline["encoder"])
        self.assertEqual(prepared["query_policy"]["instruction"], INSTRUCTION)
        self.assertEqual(prepared["query_policy"]["prompt"], dense_qwen_evidence_query.QUERY_PROMPT)
        self.assertEqual(tuple(prepared["settings"][key] for key in
                               ("passage_words", "overlap_words", "top_k",
                                "max_passages_per_article")), (128, 32, 16, 6))
        self.assertEqual(self.encoder.passage_calls, encoded_before)
        self.assertEqual(self._snapshot(self.agent.path), previous)
        self.assertFalse((self.agent.path / "retrieval" / "dense_qwen_evidence_query").exists())
        self.assertEqual([len(hit["text"].split()) for hit in hits], [128, 128, 108])
        covered = set()
        for hit in hits:
            location = hit["metadata"]["location"]
            start, end = location["start_char"], location["end_char"]
            self.assertEqual(hit["text"], body[start:end])
            self.assertEqual(hit["metadata"]["source"], metadata)
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))
            covered.update(range(start, end))
        self.assertEqual(covered, set(range(len(body))))

    def test_new_query_vector_changes_ranking_without_changing_original_query_encoder(self):
        """The variant ranks with its explicit query representation, not the baseline call."""
        self.agent.ingest([
            {"body": "comet " * 128, "metadata": {"url": "comet-article"}},
            {"body": "stone " * 128, "metadata": {"url": "stone-article"}},
        ])
        self.encoder.model.encode.side_effect = None
        self.encoder.model.encode.return_value = np.asarray([self.encoder._vector("stone " * 128)])
        hits = dense_qwen_evidence_query.retrieve("comet " * 128, self.agent.path)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "stone-article")
        self.assertEqual(self.encoder.query_calls, [])
        before = self._snapshot(self.index_dir)
        original = dense_qwen.retrieve("comet " * 128, self.agent.path)
        self.assertEqual(original[0]["metadata"]["source"]["url"], "comet-article")
        self.assertEqual(self._snapshot(self.index_dir), before)
        self.assertEqual(self.encoder.model.prompts["query"], BASELINE_PROMPT)

    def test_top_sixteen_cap_six_and_stable_ties_use_full_similarity_ranking(self):
        """Skipped hits from a crowded article do not hide eligible later articles."""
        documents = [{"body": "comet " * (128 + 96 * 19),
                      "metadata": {"url": "crowded", "source": "Same publisher"}}]
        documents.extend({"body": "comet " + "stone " * 127,
                          "metadata": {"url": f"other-{number}", "source": "Same publisher"}}
                         for number in range(12))
        self.agent.ingest(documents)
        hits = dense_qwen_evidence_query.retrieve("comet " * 128, self.agent.path)
        urls = [hit["metadata"]["source"]["url"] for hit in hits]
        self.assertEqual(urls, ["crowded"] * 6 + [f"other-{number}" for number in range(10)])
        self.assertEqual((len(hits), max(Counter(urls).values())), (16, 6))
        self.assertEqual(dense_qwen_evidence_query.retrieve("comet " * 128, self.agent.path), hits)

    def test_blank_or_invalid_questions_do_not_prepare_an_index(self):
        """Reject invalid input before loading the model or touching passage storage."""
        with patch.object(dense_qwen, "prepare", side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(dense_qwen_evidence_query.retrieve(" \n ", self.agent.path), [])
            for question in (None, 7, ["comet"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    dense_qwen_evidence_query.retrieve(question, self.agent.path)
        self.encoder.model.encode.assert_not_called()

    def test_oversized_question_is_not_silently_truncated(self):
        """Check the full instructed question before inference can discard any tokens."""
        self.encoder.model.tokenizer.return_value = {"input_ids": [1] * (MAX_TOKENS + 1)}
        with self.assertRaises(ValueError):
            dense_qwen_evidence_query._encode_query("comet")
        self.encoder.model.encode.assert_not_called()

    def test_invalid_query_vectors_cannot_reach_similarity_ranking(self):
        """Reject malformed, nonfinite and zero vectors against a valid saved index."""
        self.agent.ingest([{"body": "A silver comet.", "metadata": {}}])
        dense_qwen.prepare(self.agent.path)
        self.encoder.model.encode.side_effect = None
        cases = (
            np.zeros((1, 4)),
            np.asarray([[np.nan, 0, 0, 1]]),
            np.asarray([[np.inf, 0, 0, 1]]),
            np.ones((1, 3)),
            np.ones((2, 4)),
        )
        for values in cases:
            with self.subTest(values=values):
                self.encoder.model.encode.return_value = values
                with self.assertRaises(ValueError):
                    dense_qwen_evidence_query.retrieve("comet", self.agent.path)


if __name__ == "__main__":
    unittest.main()
