"""Check the default planned hybrid through the public API without model/network use.

Source storage, word indexes, token-vector files and fusion are real temporary
artifacts. Only neural encoding and the shared provider boundary are replaced.
The provider dispatches separate simulated planning and answering responses so
the real workflow must preserve both calls, their inputs and their usage records.
"""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent import create_instance
from agent.answering.retrieval import (
    dense_qwen, hybrid_bm25_mlateon, late_interaction_mlateon, planned_hybrid,
)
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
        provider_patch = patch("llm_provider.call_llm", side_effect=self.complete)
        self.provider = provider_patch.start()
        self.addCleanup(provider_patch.stop)
        for cached in (late_interaction_mlateon._load_index, hybrid_bm25_mlateon._check_alignment,
                       planned_hybrid.search._load_catalogue):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        self.word_path = self.agent.path / "retrieval/bm25_capped_128/index.sqlite3"
        self.mlate_path = self.agent.path / "retrieval/late_interaction_mlateon/index.npz"

    def complete(self, messages, **options):
        """Exercise one shared call boundary while keeping planner and answer usage distinct."""
        if messages[0]["content"] == planned_hybrid.planning.SYSTEM_PROMPT:
            payload = json.loads(messages[1]["content"])
            self.assertEqual(set(payload), {"question", "publisher_catalogue"})
            question = payload["question"]
            raw = json.dumps({"requirements": [{"question_span": question, "search_query": question,
                                                "source": None, "source_span": None}]})
            return replace(provider_reply(raw), input_tokens=10, output_tokens=5,
                           elapsed_seconds=.05, response_id="planner-response")
        return provider_reply("A sourced answer.")

    def assert_planning_record(self, result, question):
        """Check durable diagnostics and separate accounting without changing scorer inputs."""
        diagnostics = result["retrieval"]
        self.assertEqual(diagnostics["requirements"], [
            {"question_span": question, "search_query": question, "source": None, "source_span": None}])
        self.assertIsNone(diagnostics["fallback_reason"])
        planning = diagnostics["planning"]
        payload = json.loads(planning["messages"][1]["content"])
        self.assertEqual(payload["question"], question)
        self.assertEqual(json.loads(planning["raw_response"])["requirements"], diagnostics["requirements"])
        self.assertEqual((planning["stats"]["input_tokens"], planning["stats"]["output_tokens"]), (10, 5))
        self.assertEqual((result["stats"]["answer_model_calls"], result["stats"]["planning_model_calls"],
                          result["stats"]["model_calls"]), (1, 1, 2))
        self.assertEqual((result["stats"]["input_tokens"], result["stats"]["output_tokens"]), (20, 4))
        self.assertEqual(result["stats"]["model_elapsed_seconds"], .25)
        saved = json.loads(Path(result["response_log"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["retrieval"], diagnostics)
        self.assertEqual(saved["stats"], result["stats"])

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
        self.assertEqual(prepared["method"], "planned_hybrid")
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
            self.assert_planning_record(result, question)
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(self.encoder.query_calls, ["comet", "comet", "What about the comet?", "What about the comet?"])
        self.assertEqual(self.provider.call_count, 4)
        for offset, question in enumerate(("comet", "What about the comet?")):
            planning_messages = self.provider.call_args_list[offset * 2].args[0]
            answering_messages = self.provider.call_args_list[offset * 2 + 1].args[0]
            self.assertEqual(planning_messages[0]["content"], planned_hybrid.planning.SYSTEM_PROMPT)
            self.assertEqual(json.loads(planning_messages[1]["content"])["question"], question)
            context = json.loads(answering_messages[1]["content"])
            self.assertEqual(context[0], {"role": "user", "content": question})
            self.assertEqual([entry["role"] for entry in context], ["user", "search"])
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
        self.assertEqual(self.encoder.query_calls, ["comet", "comet", "bought", "bought"])
        self.assertEqual(self.provider.call_count, 4)
        self.assert_planning_record(second, "bought")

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
        self.assertEqual(self.provider.call_count, 2)
        self.assert_planning_record(recovered, "comet")

    def test_empty_source_collection_needs_only_the_answering_call(self):
        """No evidence means no planning/search encoding, while answering receives empty results."""
        result = self.agent.ask("What do the documents say?")
        self.provider.assert_called_once()
        self.assertEqual(self.encoder.query_calls, [])
        self.assertEqual(result["context"][1], {"role": "search", "results": []})
        self.assertIsNone(result["retrieval"])
        self.assertEqual((result["stats"]["answer_model_calls"], result["stats"]["planning_model_calls"],
                          result["stats"]["model_calls"]), (1, 0, 1))

    def test_invalid_plan_falls_back_once_and_records_planning_usage_separately(self):
        """Fallback preserves original evidence and costs without repeating planning or search."""
        self.agent.ingest([{"body": "comet " * 300, "metadata": {"url": "saved"}}])
        self.agent.prepare_search()
        expected = hybrid_bm25_mlateon.retrieve("comet", self.agent.path)
        self.encoder.query_calls.clear()

        def invalid_plan(messages, **options):
            """Give the real planner invalid JSON, then let the ordinary answer call complete."""
            if messages[0]["content"] == planned_hybrid.planning.SYSTEM_PROMPT:
                return replace(provider_reply("invalid plan JSON"), input_tokens=10, output_tokens=5,
                               response_id="invalid-planner-response")
            return provider_reply("A sourced answer.")

        self.provider.side_effect = invalid_plan
        result = self.agent.ask("comet")
        self.assertEqual(self.provider.call_count, 2)
        self.assertEqual(self.encoder.query_calls, ["comet"])
        self.assertEqual(result["context"][1]["results"], expected)
        self.assertEqual(result["retrieval"]["fallback_reason"], "invalid_plan")
        self.assertEqual(result["retrieval"]["requirements"], [])
        self.assertEqual(result["retrieval"]["planning"]["raw_response"], "invalid plan JSON")
        self.assertEqual((result["stats"]["answer_model_calls"], result["stats"]["planning_model_calls"],
                          result["stats"]["model_calls"]), (1, 1, 2))
        self.assertEqual(result["stats"]["input_tokens"], 20)
        self.assertEqual(result["retrieval"]["planning"]["stats"]["input_tokens"], 10)
        saved = json.loads(Path(result["response_log"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["retrieval"], result["retrieval"])

    def test_historical_plain_list_retriever_remains_compatible_without_planning(self):
        """An older retrieval experiment can still replace the workflow hook directly."""
        with patch("agent.answering.workflow.prepare", return_value={}), \
                patch("agent.answering.workflow.retrieve", return_value=[]):
            result = self.agent.ask("Independent question")
        self.provider.assert_called_once()
        self.assertIsNone(result["retrieval"])
        self.assertEqual((result["stats"]["answer_model_calls"], result["stats"]["planning_model_calls"],
                          result["stats"]["model_calls"]), (1, 0, 1))
        self.assertEqual(result["stats"]["input_tokens"], 20)


if __name__ == "__main__":
    unittest.main()
