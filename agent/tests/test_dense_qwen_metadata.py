"""Check metadata-aware dense passages without loading a real embedding model.

Only the expensive encoder is replaced. These tests exercise real source
storage, passage construction, index reuse and final passage selection. The
metadata prefix must influence embeddings without changing cited source text.
"""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agent import create_instance
from agent.answering.retrieval import bm25_capped_128, dense_qwen, dense_qwen_metadata
from agent.instances.storage import document_hash


class RecordingEncoder:
    """Provide predictable vectors while recording the exact text being embedded."""

    def __init__(self):
        """Identify the fake encoder explicitly so real saved vectors cannot be reused."""
        self.identity = {"model": "fake-qwen", "revision": "metadata-test-v1", "dimensions": 4}
        self.passage_calls = []
        self.query_calls = []

    def _vector(self, text):
        """Make comet/stone counts distinguishable and keep every vector nonzero."""
        words = re.findall(r"\w+", text.lower())
        vector = np.asarray([words.count("comet"), words.count("stone"), 0, 1], dtype=np.float32)
        return vector / np.linalg.norm(vector)

    def encode_passages(self, texts):
        """Remember metadata-prefixed inputs and return a normalized vector per passage."""
        self.passage_calls.append(list(texts))
        return np.asarray([self._vector(text) for text in texts], dtype=np.float32).reshape(-1, 4)

    def encode_query(self, question):
        """Remember the unchanged question, rather than adding document metadata to it."""
        self.query_calls.append(question)
        return self._vector(question)


class MetadataDenseTests(unittest.TestCase):
    """Use isolated temporary sources and never load GPU weights or call an LLM."""

    def setUp(self):
        """Replace only the shared local encoder and keep all instance data temporary."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = RecordingEncoder()
        encoder_patch = patch.object(dense_qwen, "_get_encoder", return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)
        self.index_dir = self.agent.path / "retrieval/dense_qwen_metadata"

    def _snapshot(self, directory):
        """Capture published file bytes and timestamps without assuming index internals."""
        return {str(path.relative_to(directory)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in directory.rglob("*") if path.is_file()}

    def test_embedded_prefix_preserves_body_windows_and_original_citation_locations(self):
        """Metadata sits outside the 128-word body allowance and never enters returned text."""
        body = "\r\n " + " ".join([f"w{number}" for number in range(299)] + ["தமிழ்"]) + "\r\n"
        # A long title would change the windows if metadata were accidentally
        # inserted before chunking rather than added to each completed passage.
        metadata = {"title": "A café title " + "titleword " * 160,
                    "source": "Publisher X", "published_at": "2023-11-27T08:45:59+00:00",
                    "author": None, "url": "https://example.test/article",
                    "custom": {"location": [1, None]}}
        self.agent.ingest([{"body": body, "metadata": metadata}])
        source_before = (self.agent.path / "source.sqlite3").read_bytes()
        prepared = dense_qwen_metadata.prepare(self.agent.path)
        self.assertFalse(prepared["reused"])
        self.assertEqual(prepared["method"], "dense_qwen_metadata")
        self.assertEqual(prepared["passage_count"], 3)
        self.assertEqual(tuple(prepared["settings"][key] for key in
                               ("passage_words", "overlap_words", "top_k", "max_passages_per_article")),
                         (128, 32, 16, 6))
        self.assertEqual(prepared["settings"]["embedded_fields"],
                         ["title", "source", "published_at", "body"])

        hits = dense_qwen_metadata.retrieve("question", self.agent.path)
        prefix = (f"Title: {metadata['title']}\nPublisher: {metadata['source']}\n"
                  f"Published: {metadata['published_at']}\n\n")
        embedded = [text for batch in self.encoder.passage_calls for text in batch]
        self.assertEqual(embedded, [prefix + hit["text"] for hit in hits])
        self.assertEqual([len(hit["text"].split()) for hit in hits], [128, 128, 108])
        covered = set()
        for hit in hits:
            location = hit["metadata"]["location"]
            start, end = location["start_char"], location["end_char"]
            self.assertEqual(hit["text"], body[start:end])
            self.assertEqual(hit["metadata"]["source"], metadata)
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))
            self.assertNotIn("Title:", hit["text"])
            covered.update(range(start, end))
        self.assertEqual(covered, set(range(len(body))))
        self.assertEqual((self.agent.path / "source.sqlite3").read_bytes(), source_before)
        self.assertEqual(self.encoder.query_calls, ["question"])

    def test_new_index_reuses_its_vectors_and_preserves_existing_representations(self):
        """The metadata experiment neither replaces nor rebuilds the body-only baseline."""
        self.agent.ingest([{"body": "comet " * 300,
                            "metadata": {"title": "Comet report", "source": "News", "url": "article"}}])
        dense_qwen.prepare(self.agent.path)
        bm25_capped_128.prepare(self.agent.path)
        baseline_dir = self.agent.path / "retrieval/dense_qwen"
        word_dir = self.agent.path / "retrieval/bm25_capped_128"
        baseline_before, word_before = self._snapshot(baseline_dir), self._snapshot(word_dir)
        first = dense_qwen_metadata.prepare(self.agent.path)
        encoded_before = deepcopy(self.encoder.passage_calls)
        metadata_before = self._snapshot(self.index_dir)
        self.assertTrue(metadata_before)
        self.assertEqual(first["passage_count"], 3)
        self.assertTrue(dense_qwen_metadata.prepare(self.agent.path)["reused"])
        dense_qwen_metadata.retrieve("comet", self.agent.path)
        self.assertEqual(self.encoder.passage_calls, encoded_before)
        self.assertEqual(self._snapshot(self.index_dir), metadata_before)
        self.assertEqual(self._snapshot(baseline_dir), baseline_before)
        self.assertEqual(self._snapshot(word_dir), word_before)

    def test_title_information_actually_participates_in_similarity_ranking(self):
        """Identical bodies can rank differently because their titles are embedded."""
        self.agent.ingest([
            {"body": "A neutral body.", "metadata": {"title": "stone", "url": "unrelated"}},
            {"body": "A neutral body.", "metadata": {"title": "comet", "url": "matching-title"}},
        ])
        hits = dense_qwen_metadata.retrieve("comet", self.agent.path)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "matching-title")
        self.assertEqual(hits[0]["text"], "A neutral body.")

    def test_sixteen_results_and_cap_six_apply_to_articles_not_publishers(self):
        """Crowded hits cannot prevent later articles from filling the sixteen slots."""
        documents = [{"body": "comet " * (128 + 96 * 19),
                      "metadata": {"source": "Same publisher", "url": "crowded"}}]
        documents.extend({"body": "comet " + "stone " * 127,
                          "metadata": {"source": "Same publisher", "url": f"other-{number}"}}
                         for number in range(12))
        self.agent.ingest(documents)
        hits = dense_qwen_metadata.retrieve("comet " * 128, self.agent.path)
        urls = [hit["metadata"]["source"]["url"] for hit in hits]
        self.assertEqual(urls, ["crowded"] * 6 + [f"other-{number}" for number in range(10)])
        self.assertEqual((len(hits), max(Counter(urls).values())), (16, 6))

    def test_missing_null_and_other_json_metadata_have_explicit_prefix_values(self):
        """General ingestion metadata is retained rather than rejected by the formatter."""
        variants = [({}, ("", "", "")),
                    ({"title": None, "source": None, "published_at": None}, ("", "", "")),
                    ({"title": {"b": 2, "a": 1}, "source": 17, "published_at": False},
                     (json.dumps({"a": 1, "b": 2}, ensure_ascii=False, sort_keys=True), "17", "false"))]
        self.agent.ingest([{"body": f"Neutral body {number}.", "metadata": metadata}
                           for number, (metadata, _) in enumerate(variants)])
        dense_qwen_metadata.prepare(self.agent.path)
        embedded = [text for batch in self.encoder.passage_calls for text in batch]
        expected = [f"Title: {title}\nPublisher: {source}\nPublished: {published}\n\nNeutral body {number}."
                    for number, (_, (title, source, published)) in enumerate(variants)]
        self.assertEqual(embedded, expected)
        hits = dense_qwen_metadata.retrieve("question", self.agent.path)
        self.assertEqual([hit["metadata"]["source"] for hit in hits],
                         [metadata for metadata, _ in variants])


if __name__ == "__main__":
    unittest.main()
