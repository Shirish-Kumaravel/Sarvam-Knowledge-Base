"""Exercise real ragged index storage and retrieval with a tiny fake token encoder.

These offline tests do not load mLateOn or make provider calls. They check that
the separate method preserves source windows, uses every passage, applies the
shared article/context limits, and never publishes an incomplete index.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import re
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agent import create_instance
from agent.answering.retrieval import bm25_capped_128, late_interaction_mlateon as method
from agent.instances.storage import document_hash


class FakeEncoder:
    """Encode individual words as unit vectors, with one explicit synonym pair."""

    def __init__(self):
        """Record calls and an identity that can change to invalidate representation reuse."""
        self.identity = {"model": "fake-mlateon", "revision": "test-v1", "dimensions": 128}
        self.passage_calls, self.query_calls, self.score_calls = [], [], []

    def _encode(self, text):
        """Give different passage lengths different numbers of searchable token vectors."""
        words = re.findall(r"\w+", text.lower()) or ["empty"]
        vectors = np.zeros((len(words), 128), dtype=np.float16)
        for i, word in enumerate(words):
            column = {"comet": 0, "stone": 1, "bought": 2, "acquired": 2}.get(word, 3)
            vectors[i, column] = 1
        return vectors

    def encode_passages(self, texts):
        """Keep the actual body strings for assertions about metadata exclusion."""
        self.passage_calls.append(list(texts))
        return [self._encode(text) for text in texts]

    def encode_query(self, question):
        """Record each complete question without conversational history or rewriting."""
        self.query_calls.append(question)
        return self._encode(question)

    def score(self, query, passages):
        """Compute direct MaxSim over every passed ragged token matrix."""
        self.score_calls.append(len(passages))
        return np.asarray([(query.astype(np.float32) @ passage.astype(np.float32).T)
                           .max(axis=1).sum() for passage in passages], dtype=np.float32)


class MLateOnMethodTests(unittest.TestCase):
    """Keep each source store, model stub and cached matrix independent."""

    def setUp(self):
        """Create a temporary instance and replace only the expensive model boundary."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        method._load_index.cache_clear()
        self.addCleanup(method._load_index.cache_clear)
        self.encoder = FakeEncoder()
        encoder_patch = patch.object(method, "_get_encoder", return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)
        self.index_dir = self.agent.path / "retrieval" / method.METHOD
        self.index_path = self.index_dir / "index.npz"

    def _snapshot(self, directory):
        """Compare full bytes and timestamps for small test artifacts."""
        return {str(path.relative_to(directory)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in directory.rglob("*") if path.is_file()}

    def _rewrite_index(self, **changes):
        """Deliberately corrupt a saved array to exercise persisted-format validation."""
        with np.load(self.index_path, allow_pickle=False) as saved:
            values = {name: saved[name] for name in saved.files}
        values.update(changes)
        with self.index_path.open("wb") as stream:
            np.savez(stream, **values)
        method._load_index.cache_clear()

    def test_exact_windows_body_only_input_and_source_locations(self):
        """Use the baseline windows while keeping arbitrary metadata out of model input."""
        body = "\r\n " + " ".join([f"w{i}" for i in range(299)] + ["தமிழ்"]) + "\r\n"
        metadata = {"title": "SecretPublisher", "source": "publisher", "nested": {"x": [None, 7]}}
        self.agent.ingest([{"body": body, "metadata": metadata}])
        before = (self.agent.path / "source.sqlite3").read_bytes()
        prepared = method.prepare(self.agent.path)
        self.assertEqual(prepared["method"], method.METHOD)
        self.assertEqual(prepared["passage_count"], 3)
        self.assertEqual(prepared["settings"]["embedded_fields"], ["body"])
        self.assertFalse(prepared["reused"])
        bm25_capped_128.prepare(self.agent.path)
        with closing(sqlite3.connect(self.agent.path / "retrieval/bm25_capped_128/index.sqlite3")) as db:
            expected = db.execute("SELECT text,start_char,end_char FROM passages ORDER BY rowid").fetchall()
        hits = method.retrieve("question", self.agent.path)
        self.assertEqual([(hit["text"], hit["metadata"]["location"]["start_char"],
                           hit["metadata"]["location"]["end_char"]) for hit in hits], expected)
        self.assertEqual(self.encoder.passage_calls, [[row[0] for row in expected]])
        self.assertFalse(any("SecretPublisher" in text for batch in self.encoder.passage_calls for text in batch))
        for hit in hits:
            self.assertEqual(hit["metadata"]["source"], metadata)
            location = hit["metadata"]["location"]
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))
            self.assertEqual(hit["text"], body[location["start_char"]:location["end_char"]])
        self.assertEqual((self.agent.path / "source.sqlite3").read_bytes(), before)

    def test_ragged_offsets_and_cached_views_share_one_loaded_matrix(self):
        """Different token counts remain distinct without padding or duplicate full payloads."""
        self.agent.ingest([{"body": "comet", "metadata": {}},
                           {"body": "comet stone acquired", "metadata": {}}])
        method.prepare(self.agent.path)
        loaded = method._index(self.index_path)
        self.assertEqual(loaded["offsets"].tolist(), [0, 1, 4])
        self.assertEqual([value.shape for value in loaded["passage_vectors"]], [(1, 128), (3, 128)])
        self.assertTrue(all(np.shares_memory(value, loaded["vectors"])
                            for value in loaded["passage_vectors"]))
        self.assertEqual(loaded["vectors"].dtype, np.float16)
        self.assertEqual(loaded["record"]["token_count"], 4)
        # prepare has already warmed this exact loaded payload before timing asks.
        self.assertIs(method._index(self.index_path), loaded)

    def test_reuse_only_encodes_new_questions_and_preserves_other_methods(self):
        """Repeated preparation/ingestion reuses vectors and leaves word indexes untouched."""
        document = {"body": "comet " * 300, "metadata": {"url": "article"}}
        self.agent.ingest([document])
        bm25_capped_128.prepare(self.agent.path)
        word_dir = self.agent.path / "retrieval/bm25_capped_128"
        before_word = self._snapshot(word_dir)
        method.prepare(self.agent.path)
        before_index = self._snapshot(self.index_dir)
        calls = deepcopy(self.encoder.passage_calls)
        self.agent.ingest([document])
        self.assertTrue(method.prepare(self.agent.path)["reused"])
        method.retrieve("comet", self.agent.path)
        method.retrieve("stone", self.agent.path)
        self.assertEqual(self.encoder.passage_calls, calls)
        self.assertEqual(self.encoder.query_calls, ["comet", "stone"])
        self.assertEqual(self._snapshot(self.index_dir), before_index)
        self.assertEqual(self._snapshot(word_dir), before_word)

    def test_semantic_token_match_uses_no_lexical_filter(self):
        """A synonym-only match can win even though the exact question word is absent."""
        self.agent.ingest([{"body": "stone", "metadata": {"url": "unrelated"}},
                           {"body": "acquired", "metadata": {"url": "match"}}])
        hits = method.retrieve("bought", self.agent.path)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "match")
        self.assertNotIn("bought", hits[0]["text"])
        self.assertEqual(self.encoder.score_calls, [2])
        self.assertFalse((self.agent.path / "retrieval/dense_qwen").exists())
        self.assertFalse((self.agent.path / "retrieval/bm25_capped_128").exists())

    def test_all_passages_are_scored_and_final_cap_scans_past_crowded_article(self):
        """The six-per-article cap applies after ranking the entire collection."""
        documents = [{"body": "comet " * (128 + 96 * 19), "metadata": {"url": "crowded"}}]
        documents += [{"body": "stone " * 128, "metadata": {"url": f"other-{i}"}}
                      for i in range(12)]
        self.agent.ingest(documents)
        hits = method.retrieve("comet", self.agent.path)
        urls = [hit["metadata"]["source"]["url"] for hit in hits]
        self.assertEqual(self.encoder.score_calls, [32])
        self.assertEqual(urls, ["crowded"] * 6 + [f"other-{i}" for i in range(10)])
        self.assertEqual((len(hits), max(Counter(urls).values())), (16, 6))
        self.assertEqual(method.retrieve("comet", self.agent.path), hits)

    def test_changed_source_or_encoder_identity_rebuilds_only_this_index(self):
        """New content and a changed model identity cannot silently reuse stale vectors."""
        self.agent.ingest([{"body": "comet", "metadata": {}}])
        first = method.prepare(self.agent.path)
        self.agent.ingest([{"body": "stone", "metadata": {}}])
        second = method.prepare(self.agent.path)
        self.assertFalse(second["reused"])
        self.assertNotEqual(first["corpus_fingerprint"], second["corpus_fingerprint"])
        self.encoder.identity = {**self.encoder.identity, "revision": "test-v2"}
        third = method.prepare(self.agent.path)
        self.assertFalse(third["reused"])
        self.assertEqual(third["encoder"]["revision"], "test-v2")
        self.assertTrue(method.prepare(self.agent.path)["reused"])

    def test_empty_store_blank_and_invalid_questions(self):
        """Empty evidence stays empty, and invalid questions never reach the encoder."""
        self.assertEqual(method.prepare(self.agent.path)["passage_count"], 0)
        self.assertEqual(method.retrieve("anything", self.agent.path), [])
        self.assertEqual(method.retrieve(" \n ", self.agent.path), [])
        self.assertEqual(self.encoder.query_calls, [])
        for value in (None, 3, ["question"]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                method.retrieve(value, self.agent.path)

    def test_failure_after_first_encoding_batch_preserves_previous_index(self):
        """Partial encoding never replaces a previously completed representation."""
        self.agent.ingest([{"body": "comet", "metadata": {"url": "old"}}])
        method.prepare(self.agent.path)
        before = self._snapshot(self.index_dir)
        self.agent.ingest([{"body": "stone " * (128 + 96 * 128), "metadata": {"url": "new"}}])
        source_before = (self.agent.path / "source.sqlite3").read_bytes()
        original = self.encoder.encode_passages
        calls = []

        def fail_second_batch(texts):
            """Simulate an interrupted local model only after valid partial work exists."""
            calls.append(len(texts))
            if len(calls) == 2:
                raise RuntimeError("simulated model failure")
            return original(texts)

        with patch.object(self.encoder, "encode_passages", side_effect=fail_second_batch):
            with self.assertRaisesRegex(RuntimeError, "simulated model failure"):
                method.prepare(self.agent.path)
        self.assertEqual(calls, [128, 2])
        self.assertEqual(self._snapshot(self.index_dir), before)
        self.assertEqual((self.agent.path / "source.sqlite3").read_bytes(), source_before)

    def test_malformed_ragged_offsets_and_invalid_payload_are_rejected(self):
        """Bad boundaries or nonfinite vectors fail clearly rather than misassign sources."""
        for changes in ({"offsets": np.asarray([0, 0, 3], dtype=np.int64)},
                        {"offsets": np.asarray([0, 2], dtype=np.int64)},
                        {"offsets": np.asarray([0, 4, 3], dtype=np.int64)},
                        {"vectors": np.full((3, 128), np.nan, dtype=np.float16)}):
            with self.subTest(changes=list(changes)):
                self.index_path.unlink(missing_ok=True)
                self.agent.ingest([{"body": "comet", "metadata": {}},
                                   {"body": "stone acquired", "metadata": {}}])
                method.prepare(self.agent.path)
                self._rewrite_index(**changes)
                with self.assertRaises(ValueError):
                    method.prepare(self.agent.path)

    def test_invalid_model_output_never_creates_completed_index(self):
        """Bad token dimensions and empty passages cannot be persisted as a valid index."""
        self.agent.ingest([{"body": "comet", "metadata": {}}])
        for vectors in ([np.empty((0, 128), dtype=np.float16)],
                        [np.ones((1, 127), dtype=np.float16)],
                        [np.ones((1, 128), dtype=np.float32)], []):
            with self.subTest(shapes=[value.shape for value in vectors]):
                with patch.object(self.encoder, "encode_passages", return_value=vectors):
                    with self.assertRaises(ValueError):
                        method.prepare(self.agent.path)
                self.assertFalse(self.index_path.exists())

    def test_nonfinite_or_misaligned_scores_are_rejected(self):
        """Never rank malformed model scores as if they were valid evidence matches."""
        self.agent.ingest([{"body": "comet", "metadata": {}}])
        method.prepare(self.agent.path)
        for scores in (np.asarray([np.nan]), np.asarray([]), np.asarray([[1.0]])):
            with self.subTest(shape=scores.shape):
                with patch.object(self.encoder, "score", return_value=scores):
                    with self.assertRaises(ValueError):
                        method.retrieve("comet", self.agent.path)


if __name__ == "__main__":
    unittest.main()
