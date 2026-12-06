"""Exercise source-section preparation with real storage and simulated Cisco calls.

No model, GPU, network or credentials are required. Tests inspect original text
coverage, strict output validation, paid-call accounting and durable work reuse
after failures. The source database is never a writable preparation target.
"""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent import create_instance
from agent.answering.retrieval.hierarchical import preparation as method
from llm_provider import LLMError, LLMResponse


SETTINGS = {
    "max_section_words": 800, "max_description_words": 80, "max_label_words": 16,
    "preparation_batch_words": 2000, "preparation_batch_blocks": 24,
    "preparation_output_tokens": 4096,
}


def model_reply(text: str, *, status: str = "completed", input_tokens=100, output_tokens=25) -> LLMResponse:
    """Supply only normalized shared-provider fields, never a live transport."""
    return LLMResponse(
        text=text, provider="cisco", requested_model="test-model", model="test-revision",
        input_tokens=input_tokens, output_tokens=output_tokens, status=status,
        finish_reason="stop" if status == "completed" else "length", response_id="test-response",
    )


def groups_for(messages: list[dict]) -> dict:
    """Produce one valid section per supplied block, preserving its actual ID."""
    payload = json.loads(messages[1]["content"])
    return {"sections": [{"first_block": block["block_id"], "last_block": block["block_id"],
                          "label": "Source topic", "description": "Specific source events and reported claims."}
                         for block in payload["blocks"]]}


class HierarchicalPreparationTests(unittest.TestCase):
    """Keep sources, attempt history, selected model and provider fake local to each test."""

    def setUp(self):
        """Create a real source instance and intercept only configuration and model calls."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.config = SimpleNamespace(provider="cisco", model="test-model", reasoning_effort=None,
                                      client_secret="DO-NOT-SAVE-THIS-CREDENTIAL")
        configured = patch.object(method, "load_config", side_effect=lambda: self.config)
        configured.start()
        self.addCleanup(configured.stop)
        provider = patch("llm_provider.call_llm", side_effect=self.complete)
        self.provider = provider.start()
        self.addCleanup(provider.stop)
        self.work_path = self.agent.path / "retrieval/hierarchical/preparation.sqlite3"

    def complete(self, messages, **options):
        """Simulate a completed, valid grouping through the real shared-call signature."""
        self.assertEqual(options, {"max_output_tokens": 4096})
        return model_reply(json.dumps(groups_for(messages)))

    def prepare(self, **changes):
        """Prepare this instance with a small explicit settings override when needed."""
        return method.prepare_sections(self.agent.path, settings={**SETTINGS, **changes})

    def attempts(self):
        """Inspect persisted attempt rows without depending on a live database handle."""
        with closing(sqlite3.connect(self.work_path)) as database:
            database.row_factory = sqlite3.Row
            return [dict(row) for row in database.execute("SELECT * FROM attempts ORDER BY attempt_id")]

    def assert_exact_coverage(self, article):
        """Verify that section ranges partition all original Unicode text exactly once."""
        sections, body = article["sections"], article["body"]
        self.assertTrue(sections)
        self.assertEqual(sections[0]["start_char"], 0)
        self.assertEqual(sections[-1]["end_char"], len(body))
        self.assertEqual("".join(body[s["start_char"]:s["end_char"]] for s in sections), body)
        for i, section in enumerate(sections, 1):
            self.assertEqual(section["section_id"], f"{article['docid']}/section-{i:06d}")
            self.assertLess(section["start_char"], section["end_char"])
            if i > 1:
                self.assertEqual(sections[i - 2]["end_char"], section["start_char"])

    def test_unicode_source_spans_metadata_and_source_bytes_are_preserved(self):
        """Generated navigation never changes ingested text, metadata or source storage."""
        body = " \r\n\r\nதமிழ் முதல் paragraph.\r\n\r\nSecond café paragraph!\n\n\n尾巴 last paragraph.  \n"
        metadata = {"title": "Original café", "nested": {"values": [None, "தமிழ்"]}}
        ingested = self.agent.ingest([{"body": body, "metadata": metadata}])
        source_path = self.agent.path / "source.sqlite3"
        before = source_path.read_bytes()
        result = self.prepare()
        self.assertEqual(result["corpus_fingerprint"], self.agent.corpus_fingerprint)
        self.assertEqual(result["document_count"], 1)
        article = result["articles"][0]
        self.assertEqual(article["metadata"], metadata)
        self.assertEqual(article["body"], body)
        self.assertEqual(article["document_sha256"], ingested["documents"][0]["document_sha256"])
        self.assert_exact_coverage(article)
        self.assertEqual(source_path.read_bytes(), before)
        payload = json.loads(self.provider.call_args.args[0][1]["content"])
        self.assertEqual(payload["metadata"], metadata)
        self.assertEqual("".join(b["text"] for b in payload["blocks"]), body)
        self.assertEqual(result["preparation"]["model_calls"], 1)
        attempt = self.attempts()[0]
        self.assertEqual(attempt["status"], "completed")
        self.assertEqual(json.loads(attempt["usage"])["input_tokens"], 100)
        self.assertNotIn(self.config.client_secret, json.dumps(attempt))

    def test_word_and_block_budgets_split_long_articles_without_losing_whitespace(self):
        """A long paragraph is split at sentence/word boundaries before bounded work calls."""
        body = "\n " + "one " * 799 + "ends. " + "two " * 850 + "\n\n" + "third " * 500 + "\n"
        self.agent.ingest([{"body": body, "metadata": {}}])
        result = self.prepare()
        self.assertGreater(self.provider.call_count, 1)
        self.assert_exact_coverage(result["articles"][0])
        for call in self.provider.call_args_list:
            blocks = json.loads(call.args[0][1]["content"])["blocks"]
            self.assertLessEqual(len(blocks), 24)
            self.assertLessEqual(sum(b["word_count"] for b in blocks), 2000)
            self.assertTrue(all(b["word_count"] <= 800 for b in blocks))
        self.assertEqual(result["articles"][0]["sections"][0]["end_char"], body.index("two"))

        self.agent.ingest([{"body": "\n\n".join(f"Paragraph {i}." for i in range(53)), "metadata": {}}])
        before = self.provider.call_count
        result = self.prepare()
        self.assertEqual(self.provider.call_count - before, 3)
        self.assertEqual(result["preparation"]["reused_work_units"], 2)
        self.assert_exact_coverage(result["articles"][1])

    def test_reuses_work_and_only_new_source_content_needs_generation(self):
        """Repeated ingestion changes batches without charging to prepare unchanged sources."""
        document = {"body": "First paragraph.\n\nSecond paragraph.", "metadata": {"title": "Original"}}
        self.agent.ingest([document])
        first = self.prepare()
        self.agent.ingest([document])
        again = self.prepare(max_articles=99, max_sections_per_article=99)
        self.assertEqual(again["articles"], first["articles"])
        self.assertEqual(again["preparation"]["model_calls"], 0)
        self.assertEqual(again["preparation"]["reused_work_units"], 1)
        self.assertEqual(again["preparation"]["input_tokens"], 0)
        self.assertEqual(len(self.attempts()), 1)

        self.agent.ingest([{**document, "metadata": {"title": "Changed source metadata"}}])
        added = self.prepare()
        self.assertEqual(added["document_count"], 2)
        self.assertEqual(added["preparation"]["model_calls"], 1)
        self.assertEqual(added["preparation"]["reused_work_units"], 1)

    def test_prompt_preparation_settings_and_model_identity_invalidate_reuse(self):
        """A generation change is distinct from a query allowance change."""
        self.agent.ingest([{"body": "Original source.", "metadata": {}}])
        self.prepare()
        self.prepare(max_description_words=79)
        self.config.model = "another-model"

        def changed_model(messages, **options):
            """Reflect the requested model in the normalized simulated transport reply."""
            reply = model_reply(json.dumps(groups_for(messages)))
            return LLMResponse(**{**reply.__dict__, "requested_model": "another-model"})

        self.provider.side_effect = changed_model
        self.prepare(max_description_words=79)
        with patch("agent.answering.retrieval.hierarchical.prompts.SYSTEM_PROMPT", "Changed source-only instructions"):
            self.prepare(max_description_words=79)
        self.assertEqual(self.provider.call_count, 4)

    def test_rejects_incomplete_duplicate_reordered_or_invented_groups(self):
        """Malformed partitions cannot become completed, reusable preparation records."""
        self.agent.ingest([{"body": "First.\n\nSecond.", "metadata": {}}])
        good = {"label": "Topic", "description": "Reported event"}
        invalid = [
            [{**good, "first_block": 1, "last_block": 1}],
            [{**good, "first_block": 1, "last_block": 1}, {**good, "first_block": 1, "last_block": 2}],
            [{**good, "first_block": 2, "last_block": 2}, {**good, "first_block": 1, "last_block": 1}],
            [{**good, "first_block": 1, "last_block": 3}],
            [{**good, "first_block": True, "last_block": 2}],
        ]
        for sections in invalid:
            with self.subTest(sections=sections):
                self.provider.return_value = model_reply(json.dumps({"sections": sections}))
                self.provider.side_effect = None
                with self.assertRaises(ValueError):
                    self.prepare()
        self.assertEqual(len(self.attempts()), len(invalid))
        self.assertTrue(all(row["status"] == "invalid" for row in self.attempts()))

    def test_rejects_oversized_source_sections_or_navigation_and_invalid_json(self):
        """Explicit limits constrain both source groups and their generated descriptions."""
        self.agent.ingest([{"body": "first " * 450 + "\n\n" + "second " * 450, "metadata": {}}])
        invalid = [
            "not JSON",
            json.dumps({"sections": []}),
            json.dumps({"sections": [{"first_block": 1, "last_block": 2,
                                      "label": "Too much source", "description": "A description"}]}),
        ]
        for field, count in [("label", 17), ("description", 81)]:
            payload = {"sections": [{"first_block": i, "last_block": i,
                                     "label": "Label", "description": "Description"} for i in [1, 2]]}
            payload["sections"][0][field] = "word " * count
            invalid.append(json.dumps(payload))
        for text in invalid:
            with self.subTest(text=text[:80]):
                self.provider.side_effect = None
                self.provider.return_value = model_reply(text)
                with self.assertRaises(ValueError):
                    self.prepare()
        self.assertTrue(all(row["status"] == "invalid" for row in self.attempts()))

    def test_truncated_reply_retains_usage_and_stops_without_retry(self):
        """A response cut off at the token allowance is logged but never accepted."""
        self.agent.ingest([{"body": "Source.", "metadata": {}}])
        self.provider.side_effect = None
        self.provider.return_value = model_reply('{"sections":[', status="truncated", output_tokens=4096)
        with self.assertRaisesRegex(ValueError, "completed response"):
            self.prepare()
        self.provider.assert_called_once()
        attempt = self.attempts()[0]
        self.assertEqual(attempt["status"], "truncated")
        self.assertEqual(attempt["raw_reply"], '{"sections":[')
        self.assertEqual(json.loads(attempt["usage"])["output_tokens"], 4096)

    def test_failure_stops_and_next_preparation_resumes_completed_units(self):
        """An interrupted model call cannot erase earlier completed, paid preparation."""
        self.agent.ingest([{"body": "First.\n\nSecond.\n\nThird.", "metadata": {}}])
        count = 0

        def interrupt(messages, **options):
            """Fail the second bounded unit with an error whose text must not be logged."""
            nonlocal count
            count += 1
            if count == 2:
                raise RuntimeError("DO-NOT-SAVE-RAW-UPSTREAM-SECRET")
            return self.complete(messages, **options)

        self.provider.side_effect = interrupt
        with self.assertRaises(RuntimeError):
            self.prepare(preparation_batch_blocks=1)
        attempts = self.attempts()
        self.assertEqual([a["status"] for a in attempts], ["completed", "failed"])
        self.assertNotIn("DO-NOT-SAVE-RAW-UPSTREAM-SECRET", json.dumps(attempts))
        self.provider.side_effect = self.complete
        result = self.prepare(preparation_batch_blocks=1)
        self.assertEqual(result["preparation"]["reused_work_units"], 1)
        self.assertEqual(result["preparation"]["prepared_work_units"], 2)
        self.assertEqual(result["preparation"]["model_calls"], 2)
        self.assertEqual(result["preparation"]["input_tokens"], 200)
        self.assert_exact_coverage(result["articles"][0])

    def test_unknown_usage_and_safe_provider_failures_remain_inspectable(self):
        """Missing provider counts remain unknown and safe diagnostic fields survive."""
        self.agent.ingest([{"body": "First.", "metadata": {}}])
        self.provider.side_effect = LLMError("http_error", http_status=429)
        with self.assertRaises(LLMError):
            self.prepare()
        attempt = self.attempts()[0]
        self.assertEqual(json.loads(attempt["error"])["http_status"], 429)
        self.assertIsNone(json.loads(attempt["usage"])["input_tokens"])

        def unknown_usage(messages, **options):
            """Supply a successful provider reply that contains no token counters."""
            return model_reply(json.dumps(groups_for(messages)), input_tokens=None, output_tokens=None)

        self.provider.side_effect = unknown_usage
        stats = self.prepare()["preparation"]
        self.assertEqual((stats["input_tokens"], stats["output_tokens"]), (0, 0))
        self.assertEqual((stats["unknown_input_usage_calls"], stats["unknown_output_usage_calls"]), (1, 1))

    def test_source_change_during_calls_does_not_hold_a_source_lock_or_return_mixed_data(self):
        """Concurrent ingestion is possible, but invalidates publication of the old snapshot."""
        self.agent.ingest([{"body": "Original.", "metadata": {}}])

        def ingest_while_preparing(messages, **options):
            """Write through the real ingestion API while the simulated model is running."""
            self.agent.ingest([{"body": "Added during preparation.", "metadata": {}}])
            return self.complete(messages, **options)

        self.provider.side_effect = ingest_while_preparing
        with self.assertRaisesRegex(ValueError, "Source content changed"):
            self.prepare()
        self.assertEqual(self.agent.document_count, 2)
        self.provider.side_effect = self.complete
        result = self.prepare()
        self.assertEqual(result["document_count"], 2)
        self.assertEqual(result["preparation"]["reused_work_units"], 1)
        self.assertEqual(result["preparation"]["prepared_work_units"], 1)

    def test_generation_requires_cisco_and_detects_changed_response_route(self):
        """An accidental standard-OpenAI selection cannot spend credits on section preparation."""
        self.agent.ingest([{"body": "Source.", "metadata": {}}])
        self.config.provider = "openai"
        with self.assertRaisesRegex(ValueError, "Cisco provider"):
            self.prepare()
        self.provider.assert_not_called()
        self.assertEqual(self.attempts(), [])
        self.config.provider = "cisco"

        def changed_route(messages, **options):
            """Simulate an environment change after the preparation snapshot was taken."""
            reply = self.complete(messages, **options)
            return LLMResponse(**{**reply.__dict__, "provider": "openai"})

        self.provider.side_effect = changed_route
        with self.assertRaisesRegex(ValueError, "provider or requested model changed"):
            self.prepare()
        self.assertNotEqual(self.attempts()[0]["status"], "completed")

    def test_empty_collection_needs_no_provider_configuration_or_model(self):
        """Preparing no source text has no paid side effects."""
        with patch.object(method, "load_config", side_effect=AssertionError("Unexpected credentials read")):
            result = self.prepare()
        self.assertEqual(result["articles"], [])
        self.assertEqual(result["preparation"]["model_calls"], 0)
        self.provider.assert_not_called()

    def test_blank_sources_keep_original_bytes_without_inventing_sections_or_model_calls(self):
        """Empty and whitespace-only documents contain no topics to describe or retrieve."""
        bodies = ["", " \r\n\r\n\t \n"]
        self.agent.ingest([{"body": body, "metadata": {"title": f"Blank {i}"}}
                           for i, body in enumerate(bodies)])
        before = (self.agent.path / "source.sqlite3").read_bytes()
        with patch.object(method, "load_config", side_effect=AssertionError("Unexpected credentials read")):
            result = self.prepare()
        self.assertEqual([article["body"] for article in result["articles"]], bodies)
        self.assertTrue(all(article["sections"] == [] for article in result["articles"]))
        self.assertEqual(result["document_count"], 2)
        self.assertEqual(result["preparation"]["model_calls"], 0)
        self.assertEqual((self.agent.path / "source.sqlite3").read_bytes(), before)
        self.provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
