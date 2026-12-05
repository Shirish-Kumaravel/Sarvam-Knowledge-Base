"""Check dense retrieval with tiny deterministic vectors, without loading Qwen.

These tests exercise source locations, representation reuse, cosine ranking and
the sixteen-results/six-per-article policy. The fake encoder replaces only the
expensive local model; the actual dense preparation and retrieval code runs.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import re
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from agent import create_instance
from agent.answering.retrieval import bm25_capped_128, dense_qwen
from agent.answering.retrieval.dense_qwen.encoder import (
    BATCH_SIZE, MAX_TOKENS, QUERY_PROMPT, QwenEncoder,
)
from agent.instances.storage import document_hash


class FakeEncoder:
    """Map a few words to normalized vectors so ordering is easy to verify."""

    def __init__(self):
        """Keep an explicit model identity and record each encoding operation."""
        self.identity = {"model": "fake-qwen", "revision": "test-v1", "dimensions": 4}
        self.passage_calls = []
        self.query_calls = []

    def _vector(self, text):
        """Treat bought/acquired as synonyms, with a constant to avoid zero vectors."""
        words = re.findall(r"\w+", text.lower())
        vector = np.asarray([words.count("comet"), words.count("stone"),
                             words.count("bought") + words.count("acquired"), 1],
                            dtype=np.float32)
        return vector / np.linalg.norm(vector)

    def encode_passages(self, texts):
        """Record the exact source slices being encoded and return one vector each."""
        self.passage_calls.append(list(texts))
        return np.asarray([self._vector(text) for text in texts], dtype=np.float32).reshape(-1, 4)

    def encode_query(self, question):
        """Encode only the current question, keeping no conversational history."""
        self.query_calls.append(question)
        return self._vector(question)


class DenseQwenTests(unittest.TestCase):
    """Exercise a real temporary source store with an inexpensive fake encoder."""

    def setUp(self):
        """Isolate sources, indexes and model calls from every real benchmark run."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        encoder_patch = patch.object(dense_qwen, "_get_encoder", return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)
        self.index_dir = self.agent.path / "retrieval" / "dense_qwen"

    def _snapshot(self, directory):
        """Capture published index bytes and modification times without assuming its format."""
        return {str(path.relative_to(directory)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in directory.rglob("*") if path.is_file()}

    def test_passages_match_word_baseline_and_preserve_exact_source_locations(self):
        """Dense preparation covers the complete body using the agreed 128/32 windows."""
        body = "\r\n " + " ".join([f"w{i}" for i in range(299)] + ["தமிழ்"]) + "\r\n"
        metadata = {"title": "café", "nested": {"values": [None, 7]}}
        self.agent.ingest([{"body": body, "metadata": metadata}])
        source_before = (self.agent.path / "source.sqlite3").read_bytes()
        prepared = dense_qwen.prepare(self.agent.path)
        self.assertFalse(prepared["reused"])
        self.assertEqual(prepared["method"], "dense_qwen")
        self.assertEqual(prepared["passage_count"], 3)
        self.assertEqual(tuple(prepared["settings"][key] for key in
                               ("passage_words", "overlap_words", "top_k",
                                "max_passages_per_article")), (128, 32, 16, 6))

        # Compare exact slices against the existing BM25 representation. This
        # checks the common experimental input, without requiring shared code.
        bm25_capped_128.prepare(self.agent.path)
        with closing(sqlite3.connect(
                self.agent.path / "retrieval/bm25_capped_128/index.sqlite3")) as database:
            expected = database.execute(
                "SELECT text,start_char,end_char FROM passages ORDER BY rowid").fetchall()
        hits = dense_qwen.retrieve("question", self.agent.path)
        actual = [(hit["text"], hit["metadata"]["location"]["start_char"],
                   hit["metadata"]["location"]["end_char"]) for hit in hits]
        self.assertEqual(actual, expected)
        self.assertEqual([len(text.split()) for text, _, _ in actual], [128, 128, 108])
        covered = set()
        for hit, (text, start, end) in zip(hits, actual):
            self.assertEqual(text, body[start:end])
            self.assertEqual(hit["metadata"]["source"], metadata)
            self.assertEqual(hit["metadata"]["location"]["document_sha256"],
                             document_hash(body, metadata))
            covered.update(range(start, end))
        self.assertEqual(covered, set(range(len(body))))
        self.assertEqual((self.agent.path / "source.sqlite3").read_bytes(), source_before)

    def test_reuse_does_not_reencode_or_modify_dense_and_word_indexes(self):
        """Preparation is cached, while each retrieval encodes just its new question."""
        self.agent.ingest([{"body": "comet " * 300, "metadata": {"url": "article"}}])
        bm25_capped_128.prepare(self.agent.path)
        word_dir = self.agent.path / "retrieval" / "bm25_capped_128"
        word_before = self._snapshot(word_dir)
        dense_qwen.prepare(self.agent.path)
        passage_calls = deepcopy(self.encoder.passage_calls)
        dense_before = self._snapshot(self.index_dir)
        self.assertTrue(dense_before)
        self.assertTrue(dense_qwen.prepare(self.agent.path)["reused"])
        dense_qwen.retrieve("comet", self.agent.path)
        dense_qwen.retrieve("stone", self.agent.path)
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(self.encoder.query_calls, ["comet", "stone"])
        self.assertEqual(self._snapshot(self.index_dir), dense_before)
        self.assertEqual(self._snapshot(word_dir), word_before)

    def test_ranking_uses_vectors_even_when_question_words_do_not_match(self):
        """Dense ranking can return a meaning match without an exact query-word match."""
        self.agent.ingest([
            {"body": "stone " * 128, "metadata": {"url": "unrelated"}},
            {"body": "acquired " * 128, "metadata": {"url": "meaning-match"}},
        ])
        hits = dense_qwen.retrieve("bought", self.agent.path)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "meaning-match")
        self.assertNotIn("bought", hits[0]["text"])
        self.assertFalse((self.agent.path / "retrieval" / "bm25").exists())
        self.assertFalse((self.agent.path / "retrieval" / "bm25_capped_128").exists())

    def test_article_cap_scans_past_crowded_hits_and_preserves_stable_ties(self):
        """Sixteen results can include later articles after six hits from a crowded one."""
        documents = [{"body": "comet " * (128 + 96 * 19),
                      "metadata": {"url": "crowded", "source": "Same publisher"}}]
        documents.extend({"body": "comet " + "stone " * 127,
                          "metadata": {"url": f"other-{number}", "source": "Same publisher"}}
                         for number in range(12))
        self.agent.ingest(documents)
        hits = dense_qwen.retrieve("comet " * 128, self.agent.path)
        urls = [hit["metadata"]["source"]["url"] for hit in hits]
        self.assertEqual(urls, ["crowded"] * 6 + [f"other-{number}" for number in range(10)])
        self.assertEqual((len(hits), max(Counter(urls).values())), (16, 6))
        self.assertEqual(dense_qwen.retrieve("comet " * 128, self.agent.path), hits)

    def test_source_or_encoder_identity_changes_invalidate_saved_vectors(self):
        """A repeat batch reuses vectors, but new content or a new model rebuilds them."""
        original = {"body": "A silver comet.", "metadata": {"url": "first"}}
        self.agent.ingest([original])
        first = dense_qwen.prepare(self.agent.path)
        self.agent.ingest([original])
        self.assertTrue(dense_qwen.prepare(self.agent.path)["reused"])
        self.agent.ingest([{"body": "A golden stone.", "metadata": {"url": "second"}}])
        changed = dense_qwen.prepare(self.agent.path)
        self.assertFalse(changed["reused"])
        self.assertNotEqual(first["corpus_fingerprint"], changed["corpus_fingerprint"])
        calls_before = len(self.encoder.passage_calls)
        self.encoder.identity = {**self.encoder.identity, "revision": "test-v2"}
        self.assertFalse(dense_qwen.prepare(self.agent.path)["reused"])
        self.assertGreater(len(self.encoder.passage_calls), calls_before)
        self.assertTrue(dense_qwen.prepare(self.agent.path)["reused"])

    def test_empty_inputs_and_insufficient_article_diversity(self):
        """Empty evidence stays empty and a single article never fills all sixteen slots."""
        self.assertEqual(dense_qwen.prepare(self.agent.path)["passage_count"], 0)
        self.assertEqual(dense_qwen.retrieve("anything", self.agent.path), [])
        self.assertEqual(dense_qwen.retrieve(" \n ", self.agent.path), [])
        self.agent.ingest([{"body": "comet " * 1952, "metadata": {}}])
        self.assertEqual(len(dense_qwen.retrieve("comet", self.agent.path)), 6)
        for invalid in (None, 7, ["comet"]):
            with self.subTest(question=invalid), self.assertRaises(ValueError):
                dense_qwen.retrieve(invalid, self.agent.path)

    def test_failed_preparation_keeps_the_previous_completed_index_unchanged(self):
        """A failure after one successful batch never publishes a partial replacement."""
        self.agent.ingest([{"body": "A silver comet.", "metadata": {"url": "old"}}])
        dense_qwen.prepare(self.agent.path)
        completed = self._snapshot(self.index_dir)
        # This article creates more than one outer encoding batch. Fail the
        # second batch so the test covers partial work, rather than only startup.
        self.agent.ingest([{"body": "stone " * (128 + 96 * 128),
                            "metadata": {"url": "new"}}])
        sources_before = (self.agent.path / "source.sqlite3").read_bytes()
        original_encode = self.encoder.encode_passages
        batches = []

        def fail_second_batch(texts):
            """Produce one valid batch, then simulate a local model execution failure."""
            batches.append(len(texts))
            if len(batches) == 2:
                raise RuntimeError("simulated model failure")
            return original_encode(texts)

        with patch.object(self.encoder, "encode_passages", side_effect=fail_second_batch):
            with self.assertRaisesRegex(RuntimeError, "simulated model failure"):
                dense_qwen.prepare(self.agent.path)
        self.assertEqual(len(batches), 2)
        self.assertEqual(self._snapshot(self.index_dir), completed)
        self.assertEqual((self.agent.path / "source.sqlite3").read_bytes(), sources_before)

    def test_invalid_passage_vectors_cannot_replace_a_completed_index(self):
        """Bad shapes, nonfinite values and non-unit vectors stop publication."""
        self.agent.ingest([{"body": "A silver comet.", "metadata": {}}])
        dense_qwen.prepare(self.agent.path)
        completed = self._snapshot(self.index_dir)
        self.encoder.identity = {**self.encoder.identity, "revision": "rebuild-required"}
        cases = {
            "wrong dimensions": np.ones((1, 3), dtype=np.float32),
            "wrong passage count": np.ones((2, 4), dtype=np.float32) / 2,
            "nan": np.asarray([[np.nan, 0, 0, 1]], dtype=np.float32),
            "infinity": np.asarray([[np.inf, 0, 0, 1]], dtype=np.float32),
            "zero": np.zeros((1, 4), dtype=np.float32),
            "not normalized": np.ones((1, 4), dtype=np.float32),
        }
        for name, values in cases.items():
            with self.subTest(values=name):
                with patch.object(self.encoder, "encode_passages", return_value=values):
                    with self.assertRaises(ValueError):
                        dense_qwen.prepare(self.agent.path)
                self.assertEqual(self._snapshot(self.index_dir), completed)

    def test_invalid_query_vectors_are_rejected_before_similarity_ranking(self):
        """A valid saved representation cannot make an invalid query embedding safe."""
        self.agent.ingest([{"body": "A silver comet.", "metadata": {}}])
        dense_qwen.prepare(self.agent.path)
        for values in (np.zeros(4), np.asarray([np.nan, 0, 0, 1]), np.ones(3)):
            with self.subTest(vector=values):
                with patch.object(self.encoder, "encode_query", return_value=values):
                    with self.assertRaises(ValueError):
                        dense_qwen.retrieve("comet", self.agent.path)


class QwenEncoderTests(unittest.TestCase):
    """Check prompt selection and full-input validation without importing torch."""

    def setUp(self):
        """Bypass weight loading and provide only the model operations encoding uses."""
        self.encoder = QwenEncoder.__new__(QwenEncoder)
        self.encoder.model = SimpleNamespace(
            prompts={"query": QUERY_PROMPT, "document": ""},
            tokenizer=Mock(return_value={"input_ids": [10, 20, 30]}),
            encode=Mock(return_value=np.asarray([[3, 4, 0, 0]], dtype=np.float16)),
        )

    def test_passages_use_document_prompt_and_return_float32_unit_vectors(self):
        """Plain source text is token-checked completely and normalized after encoding."""
        texts = ["A company acquired another company.", "Revenue grew."]
        self.encoder.model.encode.return_value = np.asarray(
            [[3, 4, 0, 0], [0, 0, 0, 2]], dtype=np.float16)
        vectors = self.encoder.encode_passages(texts)
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(vectors, [[0.6, 0.8, 0, 0], [0, 0, 0, 1]])
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1])
        self.assertEqual(self.encoder.model.tokenizer.call_args_list,
                         [call(text, truncation=False) for text in texts])
        self.encoder.model.encode.assert_called_once_with(
            texts, prompt_name="document", batch_size=BATCH_SIZE,
            show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=False)

    def test_query_uses_query_prompt_and_preserves_the_original_question(self):
        """The complete prefixed question is checked; the model receives its named prompt."""
        question = "Which company bought it?"
        vector = self.encoder.encode_query(question)
        self.assertEqual(vector.dtype, np.float32)
        self.assertEqual(vector.shape, (4,))
        np.testing.assert_allclose(np.linalg.norm(vector), 1)
        self.encoder.model.tokenizer.assert_called_once_with(
            QUERY_PROMPT + question, truncation=False)
        self.encoder.model.encode.assert_called_once_with(
            [question], prompt_name="query", batch_size=BATCH_SIZE,
            show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=False)

    def test_oversized_input_stops_the_whole_batch_before_model_encoding(self):
        """A later oversized passage cannot be silently truncated after earlier checks."""
        self.encoder.model.tokenizer.side_effect = [
            {"input_ids": [1] * MAX_TOKENS},
            {"input_ids": [1] * (MAX_TOKENS + 1)},
        ]
        with self.assertRaisesRegex(ValueError, "no text was truncated"):
            self.encoder.encode_passages(["fits exactly", "too long"])
        self.encoder.model.encode.assert_not_called()
        self.assertEqual(self.encoder.model.tokenizer.call_args_list,
                         [call("fits exactly", truncation=False),
                          call("too long", truncation=False)])

    def test_nonfinite_and_zero_model_outputs_are_rejected(self):
        """Float32 normalization rejects unusable values rather than ranking with NaNs."""
        for values in ([[np.nan, 0, 0, 1]], [[np.inf, 0, 0, 1]], [[0, 0, 0, 0]]):
            with self.subTest(vector=values):
                self.encoder.model.encode.return_value = np.asarray(values, dtype=np.float32)
                with self.assertRaisesRegex(ValueError, "nonfinite or zero embeddings"):
                    self.encoder.encode_query("question")


if __name__ == "__main__":
    unittest.main()
