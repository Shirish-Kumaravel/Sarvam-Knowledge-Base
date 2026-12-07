"""Check the retrieval-to-answering boundary without network calls.

These tests use the public instance API and replace the common LLM call.
They inspect the messages actually sent to that boundary, the returned usage
statistics, and the durable query records. Previous queries remain inspectable
in logs but never become context for a later question. Empty instances supply
no evidence; simulated retrieval isolates the context and timing contract.
"""

import json
from pathlib import Path
import tempfile
from threading import current_thread
import unittest
from unittest.mock import patch

from agent import create_instance, open_instance
from agent.answering.retrieval import bm25_capped_128, make_passage
from llm_provider import LLMError, LLMResponse


def provider_reply(text: str = "Hello!", *, status: str = "completed",
                   elapsed_seconds: float = 0.25) -> LLMResponse:
    """Supply realistic normalized provider metadata without contacting a model."""
    return LLMResponse(
        text=text, provider="openai", requested_model="requested-model", model="reported-model",
        input_tokens=20, output_tokens=4, status=status,
        finish_reason="stop" if status == "completed" else "max_output_tokens",
        response_id="response-123", elapsed_seconds=elapsed_seconds,
    )


class AnsweringTests(unittest.TestCase):
    """Answer independent questions using only the selected retriever's passages."""

    def setUp(self):
        """Create a temporary instance and mock the existing shared provider boundary."""
        # Keep these lightweight API/storage checks independent of whichever
        # retriever is selected for live experiments. Dedicated dense tests
        # verify its encoder and ranking without loading a real model here.
        for name in ("prepare", "retrieve"):
            selected = patch(f"agent.answering.workflow.{name}", getattr(bm25_capped_128, name))
            selected.start()
            self.addCleanup(selected.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.instances = self.root / "instances"
        self.agent = create_instance(instances_dir=self.instances)
        self.addCleanup(self.agent.close)
        provider_patch = patch("llm_provider.call_llm", return_value=provider_reply())
        self.provider = provider_patch.start()
        self.addCleanup(provider_patch.stop)

    def assert_question_context(self, messages, question):
        """Inspect serialized model input, keeping it distinct from raw model output."""
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        context = json.loads(messages[1]["content"])
        self.assertEqual(context, [
            {"role": "user", "content": question},
            {"role": "search", "results": []},
        ])
        return context

    def test_empty_instance_can_answer_and_saves_exact_messages_answer_and_stats(self):
        """Answering needs no documents and records the actual model input and output."""
        result = self.agent.ask("Hello")
        self.provider.assert_called_once()
        messages = self.provider.call_args.args[0]
        context = self.assert_question_context(messages, "Hello")
        self.assertEqual(result["context"], context)
        self.assertEqual(result["messages"], messages)
        self.assertEqual((result["answer"], result["status"]), ("Hello!", "completed"))
        self.assertEqual(result["instance_id"], self.agent.instance_id)
        stats = result["stats"]
        self.assertEqual((stats["model_calls"], stats["search_calls"]), (1, 1))
        self.assertEqual((stats["provider"], stats["requested_model"], stats["model"]),
                         ("openai", "requested-model", "reported-model"))
        self.assertEqual((stats["input_tokens"], stats["output_tokens"]), (20, 4))
        self.assertEqual(stats["model_elapsed_seconds"], 0.25)
        self.assertGreaterEqual(stats["retrieval_elapsed_seconds"], 0)
        self.assertGreaterEqual(stats["elapsed_seconds"], 0)
        self.assertEqual((result["finish_reason"], result["response_id"]), ("stop", "response-123"))

        record_path = Path(result["response_log"])
        self.assertEqual(record_path.parent, self.agent.path / "logs")
        self.assertEqual(record_path.name, result["query_id"] + ".json")
        saved = json.loads(record_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["messages"], messages)
        self.assertEqual(saved["context"], context)
        self.assertEqual(saved["answer"], result["answer"])
        self.assertEqual(saved["stats"], stats)
        events = [json.loads(line) for line in (self.agent.path / "logs/events.jsonl").read_text().splitlines()]
        self.assertTrue(any(event["event"] == "query" and event["query_id"] == result["query_id"]
                            for event in events))

    def test_explicit_preparation_records_settings_without_calling_model(self):
        """Prepare source representations separately from ingestion and question timing."""
        self.agent.ingest([{"body": "Robotics researchers developed a lunar rover.",
                            "metadata": {"url": "https://example.test/rover"}}])
        result = self.agent.prepare_search()
        self.assertEqual(result["method"], "bm25_capped_128")
        self.assertEqual((result["document_count"], result["passage_count"]), (1, 1))
        self.assertFalse(result["reused"])
        self.assertEqual(result["corpus_fingerprint"], self.agent.corpus_fingerprint)
        self.provider.assert_not_called()
        again = self.agent.prepare_search()
        self.assertTrue(again["reused"])
        events = [json.loads(line) for line in (self.agent.path / "logs/events.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["event"], "prepare_search")
        self.assertEqual(events[-1]["settings"], result["settings"])
        self.agent.close()
        with self.assertRaises(RuntimeError):
            self.agent.prepare_search()

    def test_progress_reports_real_stages_and_preserves_the_raw_saved_response(self):
        """Terminal progress follows work boundaries without moving work or changing JSON."""
        phases = []
        caller = current_thread()
        raw = '{"answer": null, "citations": {}}'

        def prepare(instance_path):
            """Preparation must begin only after its progress notification."""
            self.assertIs(current_thread(), caller)
            self.assertEqual(phases, ["preparing"])
            return {}

        def retrieve(question, instance_path):
            """Searching must be visible before retrieval, including its planner."""
            self.assertIs(current_thread(), caller)
            self.assertEqual(phases, ["preparing", "searching"])
            return []

        def complete(messages):
            """Answering is announced after retrieval and before generation."""
            self.assertIs(current_thread(), caller)
            self.assertEqual(phases, ["preparing", "searching", "answering"])
            return provider_reply(raw)

        self.provider.side_effect = complete
        with patch("agent.answering.workflow.prepare", side_effect=prepare), \
                patch("agent.answering.workflow.retrieve", side_effect=retrieve):
            result = self.agent.ask("What is supported?", on_progress=phases.append)
        self.assertEqual(result["answer"], raw)
        saved = json.loads(Path(result["response_log"]).read_text())
        self.assertEqual(saved["answer"], raw)
        self.assertEqual(saved["context"], result["context"])
        self.assertNotIn("on_progress", saved)

    def test_failed_retrieval_never_announces_answering(self):
        """A search error must not claim that the answering model has started."""
        phases = []
        with patch("agent.answering.workflow.retrieve", side_effect=ValueError("Search failed")):
            with self.assertRaisesRegex(ValueError, "Search failed"):
                self.agent.ask("A question", on_progress=phases.append)
        self.assertEqual(phases, ["preparing", "searching"])
        self.provider.assert_not_called()

    def test_next_question_excludes_previous_query_and_preserves_its_record(self):
        """An existing query log is retained without becoming the next request's context."""
        self.provider.side_effect = [provider_reply("First answer"), provider_reply("Second answer")]
        first = self.agent.ask("My name is Mira.")
        first_messages = [dict(message) for message in first["messages"]]
        first_record_path = Path(first["response_log"])
        first_record_bytes = first_record_path.read_bytes()
        self.agent.ask("What is my name?")
        messages = self.provider.call_args.args[0]
        self.assert_question_context(messages, "What is my name?")
        self.assertEqual(sum(message["role"] == "system" for message in messages), 1)
        self.assertEqual(first["messages"], first_messages)
        self.assertEqual(first_record_path.read_bytes(), first_record_bytes)
        self.assertEqual(self.provider.call_count, 2)

    def test_other_instances_and_reopened_instances_do_not_replay_query_logs(self):
        """Saved query records remain available without being replayed into any request."""
        self.agent.ask("A question in the first instance.")
        second = create_instance(instances_dir=self.instances)
        self.addCleanup(second.close)
        second.ask("A question in a separate instance.")
        self.assert_question_context(self.provider.call_args.args[0], "A question in a separate instance.")

        instance_id = self.agent.instance_id
        self.agent.close()
        reopened = open_instance(instance_id, instances_dir=self.instances)
        self.addCleanup(reopened.close)
        reopened.ask("A question in the reopened original instance.")
        self.assert_question_context(self.provider.call_args.args[0], "A question in the reopened original instance.")
        self.assertEqual(len(list((reopened.path / "logs").glob("*.json"))), 2)

    def test_failed_provider_call_does_not_affect_the_next_question_or_leak_error_text(self):
        """Successes and failures are excluded from the next question's model input."""
        secret = "RAW-UPSTREAM-ERROR-MUST-NOT-BE-LOGGED"
        self.provider.side_effect = [provider_reply("First answer"), RuntimeError(secret), provider_reply("Recovered")]
        self.agent.ask("First message")
        with self.assertRaises(RuntimeError):
            self.agent.ask("Failed message")
        self.agent.ask("Try a different message")
        self.assert_question_context(self.provider.call_args.args[0], "Try a different message")
        events_text = (self.agent.path / "logs/events.jsonl").read_text()
        self.assertNotIn(secret, events_text)
        events = [json.loads(line) for line in events_text.splitlines()]
        self.assertTrue(any(event["event"] == "error" and event.get("operation") == "ask"
                            and event.get("error_type") == "RuntimeError" for event in events))

    def test_safe_provider_failure_details_remain_available_to_users_and_logs(self):
        """HTTP failures remain diagnosable without exposing upstream exception bodies."""
        self.provider.side_effect = LLMError("http_error", stage="inference", http_status=401)
        with self.assertRaisesRegex(RuntimeError, "inference: http_error.*HTTP 401"):
            self.agent.ask("A failed message")
        events = [json.loads(line) for line in (self.agent.path / "logs/events.jsonl").read_text().splitlines()]
        error_event = events[-1]
        self.assertEqual((error_event["code"], error_event["stage"], error_event["http_status"]),
                         ("http_error", "inference", 401))

    def test_invalid_questions_fail_before_provider_and_do_not_affect_later_inputs(self):
        """Reject invalid questions before retrieving passages or calling a model."""
        with patch("agent.answering.workflow.retrieve", return_value=[]) as retrieve:
            for question in ("", "   ", None, 123, {"text": "not a question string"}):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    self.agent.ask(question)
            retrieve.assert_not_called()
            self.provider.assert_not_called()
            self.agent.ask("Valid message")
            retrieve.assert_called_once_with("Valid message", self.agent.path)
        self.assert_question_context(self.provider.call_args.args[0], "Valid message")

    def test_blank_retriever_does_not_read_an_instance_or_return_passages(self):
        """The placeholder accepts the common inputs without opening source storage."""
        from agent.answering.retrieval.blank_retrieval import retrieve

        missing_instance = self.root / "does-not-exist"
        self.assertEqual(retrieve("Any question", missing_instance), [])
        self.assertFalse(missing_instance.exists())

    def test_retrieved_passages_reach_model_context_and_logs_for_only_the_current_question(self):
        """Route the instance path to retrieval and preserve returned text and metadata."""
        first_body = "The first article reports a launch."
        second_body = "The second article reports a delay.\nA revised date is pending."
        first_passages = [make_passage(first_body,
                          {"title": "Launch", "url": "https://example.com/first"}, 0, len(first_body))]
        second_passages = [make_passage(second_body,
                           {"title": "Update", "url": "https://example.com/second",
                            "published_at": "2023-11-27T08:45:59+00:00", "author": None}, 0, len(second_body))]
        with patch("agent.answering.workflow.retrieve",
                   side_effect=[first_passages, second_passages]) as retrieve:
            first = self.agent.ask("What launched?")
            first_record = Path(first["response_log"]).read_bytes()
            second = self.agent.ask("What was delayed?")

        self.assertEqual(retrieve.call_args_list[0].args, ("What launched?", self.agent.path))
        self.assertEqual(retrieve.call_args_list[1].args, ("What was delayed?", self.agent.path))
        expected = [{"role": "user", "content": "What was delayed?"},
                    {"role": "search", "results": second_passages}]
        messages = self.provider.call_args.args[0]
        self.assertEqual(json.loads(messages[1]["content"]), expected)
        self.assertEqual(second["context"], expected)
        self.assertEqual(second["messages"], messages)
        saved = json.loads(Path(second["response_log"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["context"], expected)
        self.assertEqual(saved["messages"], messages)
        self.assertNotIn("https://example.com/first", messages[1]["content"])
        self.assertNotIn("What launched?", messages[1]["content"])
        self.assertEqual(Path(first["response_log"]).read_bytes(), first_record)
        self.assertEqual(first["context"][1]["results"], first_passages)
        self.assertEqual((second["stats"]["search_calls"], second["stats"]["model_calls"]), (1, 1))

    def test_retrieval_time_excludes_preparation_and_model_and_is_saved_with_context(self):
        """Time only search, keeping preparation and answering in overall elapsed time."""
        now = 10.0
        body = "The launch happened on Tuesday."
        passages = [make_passage(body, {"url": "https://example.com/launch"}, 0, len(body))]

        def prepare_search(instance_path):
            """Simulate a slower first-use index build without loading an encoder."""
            nonlocal now
            now += 3.0
            return {"reused": False}

        def retrieve_passages(question, instance_path):
            """Advance the fake monotonic clock for retrieval without sleeping."""
            nonlocal now
            now += 0.125
            return passages

        def complete(messages):
            """Account for a slower model call independently of retrieval."""
            nonlocal now
            now += 2.0
            return provider_reply("Tuesday", elapsed_seconds=2.0)

        self.provider.side_effect = complete
        with patch("agent.answering.workflow.time.perf_counter", side_effect=lambda: now), \
                patch("agent.answering.workflow.prepare", side_effect=prepare_search) as prepare, \
                patch("agent.answering.workflow.retrieve", side_effect=retrieve_passages) as retrieve:
            result = self.agent.ask("When was the launch?")

        prepare.assert_called_once_with(self.agent.path)
        retrieve.assert_called_once_with("When was the launch?", self.agent.path)
        self.provider.assert_called_once()
        stats = result["stats"]
        self.assertEqual(stats["retrieval_elapsed_seconds"], 0.125)
        self.assertEqual(stats["model_elapsed_seconds"], 2.0)
        self.assertEqual(stats["elapsed_seconds"], 5.125)
        expected_context = [{"role": "user", "content": "When was the launch?"},
                            {"role": "search", "results": passages}]
        messages = self.provider.call_args.args[0]
        self.assertEqual(json.loads(messages[1]["content"]), expected_context)
        self.assertEqual(result["context"], expected_context)
        saved = json.loads(Path(result["response_log"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["stats"], stats)
        self.assertEqual(saved["context"], expected_context)
        self.assertEqual(saved["messages"], messages)

    def test_blank_retrieval_keeps_ingested_text_and_source_out_of_question_context(self):
        """Stored documents are not model context when the retriever returns no passages."""
        secret = "DOCUMENT-CONTENT-NOT-AVAILABLE-TO-CHAT"
        url = "https://unavailable.invalid/secret-source"
        self.agent.ingest([{"body": secret, "metadata": {"url": url}}])
        with patch("agent.answering.workflow.retrieve", return_value=[]), \
                patch("agent.instances.storage.read_summary", side_effect=AssertionError("Answering read source storage")):
            self.agent.ask("Please answer an ordinary question.")
        messages_text = json.dumps(self.provider.call_args.args[0])
        self.assertNotIn(secret, messages_text)
        self.assertNotIn(url, messages_text)
        self.assert_question_context(self.provider.call_args.args[0], "Please answer an ordinary question.")
        self.assertEqual(self.provider.call_count, 1)

    def test_nonempty_truncated_answer_is_explicit_but_not_reused_as_context(self):
        """Return partial text honestly while keeping the next question independent."""
        self.provider.side_effect = [provider_reply("A partial answer", status="truncated"), provider_reply("A new answer")]
        first = self.agent.ask("Tell me something")
        self.assertEqual((first["status"], first["answer"]), ("truncated", "A partial answer"))
        self.agent.ask("A different question")
        self.assert_question_context(self.provider.call_args.args[0], "A different question")

    def test_empty_or_whitespace_truncated_answer_does_not_affect_the_next_question(self):
        """A reply without usable text cannot affect a later request on the same handle."""
        for text in ("", "   "):
            with self.subTest(text=text):
                self.provider.side_effect = [provider_reply(text, status="truncated"), provider_reply("A new answer")]
                first = self.agent.ask("A question with no generated answer text")
                self.assertEqual((first["status"], first["answer"]), ("truncated", text))
                self.agent.ask("A fresh question")
                self.assert_question_context(self.provider.call_args.args[0], "A fresh question")


if __name__ == "__main__":
    unittest.main()
