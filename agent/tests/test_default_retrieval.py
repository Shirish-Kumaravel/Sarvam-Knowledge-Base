"""Check the default hybrid's public instance lifecycle without GPU or network use.

Source storage, word indexes, token-vector files and fusion are real temporary
artifacts. Only neural encoding and the answering provider are replaced. These
tests cover the preparation that connects ordinary API/CLI questions to the
strict, reuse-only BM25 + mLateOn retrieval implementation.
"""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent import create_instance
from agent.answering.retrieval import dense_qwen, hybrid_bm25_mlateon, late_interaction_mlateon
from agent.tests.test_answering import provider_reply
from agent.tests.test_late_interaction_mlateon import FakeEncoder


class DefaultRetrievalTests(unittest.TestCase):
    """Exercise the selected workflow through the same instance API used by callers."""

    def setUp(self):
        """Keep source/index files isolated and forbid either real model boundary."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        encoder_patch = patch.object(late_interaction_mlateon, "_get_encoder",
                                     return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)
        qwen_patch = patch.object(dense_qwen, "_get_encoder",
                                 side_effect=AssertionError("The default must not load Qwen"))
        qwen_patch.start()
        self.addCleanup(qwen_patch.stop)
        provider_patch = patch("llm_provider.call_llm", return_value=provider_reply("A sourced answer."))
        self.provider = provider_patch.start()
        self.addCleanup(provider_patch.stop)
        for cached in (late_interaction_mlateon._load_index, hybrid_bm25_mlateon._check_alignment):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        self.word_path = self.agent.path / "retrieval/bm25_capped_128/index.sqlite3"
        self.mlate_path = self.agent.path / "retrieval/late_interaction_mlateon/index.npz"

    def _index_snapshot(self):
        """Detect rewriting of either completed search artifact on later questions."""
        return [(path.read_bytes(), path.stat().st_mtime_ns)
                for path in (self.word_path, self.mlate_path)]

    def test_explicit_preparation_builds_both_components_then_questions_reuse_them(self):
        """A fresh instance becomes usable without prebuilding either index manually."""
        body = "comet " * 300
        metadata = {"title": "Comet report", "url": "https://example.test/comet"}
        self.agent.ingest([{"body": body, "metadata": metadata}])
        self.assertFalse(self.word_path.exists())
        self.assertFalse(self.mlate_path.exists())

        prepared = self.agent.prepare_search()
        self.assertEqual(prepared["method"], "hybrid_bm25_mlateon")
        self.assertEqual((prepared["document_count"], prepared["passage_count"]), (1, 3))
        self.assertFalse(prepared["reused"])
        for component in prepared["components"].values():
            self.assertFalse(component["reused"])
            self.assertEqual(component["corpus_fingerprint"], self.agent.corpus_fingerprint)
        self.provider.assert_not_called()
        passage_calls = deepcopy(self.encoder.passage_calls)
        before = self._index_snapshot()

        self.assertTrue(self.agent.prepare_search()["reused"])
        for question in ("comet", "What about the comet?"):
            result = self.agent.ask(question)
            passages = result["context"][1]["results"]
            self.assertEqual(len(passages), 3)
            for passage in passages:
                location = passage["metadata"]["location"]
                self.assertEqual(passage["metadata"]["source"], metadata)
                self.assertEqual(passage["text"], body[location["start_char"]:location["end_char"]])
            self.assertEqual(result["stats"]["search_calls"], 1)
            self.assertEqual(result["stats"]["model_calls"], 1)
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(self.encoder.query_calls, ["comet", "What about the comet?"])
        self.assertEqual(self.provider.call_count, 2)
        self.assertEqual(self._index_snapshot(), before)
        self.assertFalse((self.agent.path / "retrieval/dense_qwen").exists())

    def test_direct_questions_prepare_fresh_and_newly_ingested_sources(self):
        """The ordinary ask path refreshes both indexes before querying changed sources."""
        self.agent.ingest([{"body": "comet", "metadata": {"url": "first"}}])
        first = self.agent.ask("comet")
        self.assertEqual(first["context"][1]["results"][0]["metadata"]["source"]["url"], "first")
        first_fingerprint = self.agent.corpus_fingerprint
        passage_calls = deepcopy(self.encoder.passage_calls)

        self.agent.ingest([{"body": "acquired", "metadata": {"url": "new"}}])
        second = self.agent.ask("bought")
        sources = [passage["metadata"]["source"]["url"]
                   for passage in second["context"][1]["results"]]
        self.assertEqual(sources[0], "new")
        self.assertEqual(set(sources), {"first", "new"})
        self.assertNotEqual(self.agent.corpus_fingerprint, first_fingerprint)
        self.assertNotEqual(self.encoder.passage_calls, passage_calls)
        prepared = self.agent.prepare_search()
        self.assertTrue(prepared["reused"])
        self.assertEqual(prepared["document_count"], 2)
        for component in prepared["components"].values():
            self.assertEqual(component["corpus_fingerprint"], self.agent.corpus_fingerprint)
        self.assertEqual(self.encoder.query_calls, ["comet", "bought"])
        self.assertEqual(self.provider.call_count, 2)

    def test_failed_preparation_stops_before_retrieval_and_answering(self):
        """Unavailable local embeddings cannot silently produce a document-free answer."""
        self.agent.ingest([{"body": "comet", "metadata": {"url": "saved"}}])
        with patch.object(self.encoder, "encode_passages", side_effect=RuntimeError("local encoding failed")):
            with self.assertRaisesRegex(RuntimeError, "local encoding failed"):
                self.agent.ask("comet")
        self.provider.assert_not_called()
        self.assertEqual(self.encoder.query_calls, [])
        self.assertFalse(self.mlate_path.exists())
        self.assertEqual(self.agent.document_count, 1)

        # A later successful preparation can reuse the word index left by the
        # failed attempt; neither source re-ingestion nor a new instance is needed.
        recovered = self.agent.ask("comet")
        self.assertEqual(len(recovered["context"][1]["results"]), 1)
        self.provider.assert_called_once()


if __name__ == "__main__":
    unittest.main()
