"""Exercise CLI instance selection, mode switching, and source ingestion.

The terminal must prepare before accepting questions, retain ingest mode after
preparation errors, and stop its spinner even on interruption. Model work is
simulated; source storage and instance lifecycle use temporary real files.
"""

import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from threading import Event, current_thread, enumerate as active_threads
from unittest.mock import Mock, patch

from agent import create_instance, list_instances, open_instance
from agent.cli import _ask_with_progress, _prepare_for_ask, _show_reply, main
from llm_provider import LLMResponse


class CliTests(unittest.TestCase):
    """Verify that terminal selections and file paths reach the saved instance."""

    def setUp(self):
        """Redirect the CLI's default instance root into an isolated temporary folder."""
        # CLI behavior does not depend on search ranking. Explicitly supply no
        # passages and skip preparation so the live default never loads an
        # encoder here. A separate public-API lifecycle test covers preparation.
        preparation = patch("agent.answering.workflow.prepare", return_value={})
        self.preparation = preparation.start()
        self.addCleanup(preparation.stop)
        retrieval = patch("agent.answering.workflow.retrieve", return_value=[])
        retrieval.start()
        self.addCleanup(retrieval.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.instances = self.root / "instances"
        default_root = patch("agent.instances.manager.DEFAULT_INSTANCES", self.instances)
        default_root.start()
        self.addCleanup(default_root.stop)

    def run_cli(self, inputs):
        """Simulate one terminal session and collect its normal user-facing output."""
        output = io.StringIO()
        with patch("builtins.input", side_effect=inputs) as read_input, redirect_stdout(output):
            exit_code = main()
        self.prompts = [call.args[0] if call.args else "" for call in read_input.call_args_list]
        return exit_code, output.getvalue()

    def test_default_new_instance_ingests_quoted_file_path_with_spaces(self):
        """Pressing Enter starts a new collection; paths with spaces need no shell parsing."""
        source = self.root / "source notes.txt"
        source.write_text("A saved source", encoding="utf-8")
        exit_code, output = self.run_cli(["", f'"{source}"', "/exit"])
        self.assertEqual(exit_code, 0)
        saved = list_instances(instances_dir=self.instances)
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["document_count"], 1)
        self.assertIn("batch-000001", output)
        self.assertIn("Added", output)
        self.assertFalse(any("question>" in prompt for prompt in self.prompts))

    def test_existing_instance_selection_reingests_into_that_instance(self):
        """Selecting an existing collection adds a batch instead of creating another collection."""
        source = self.root / "notes.md"
        source.write_text("Existing source", encoding="utf-8")
        agent = create_instance(instances_dir=self.instances)
        instance_id = agent.instance_id
        agent.ingest_file(source)
        agent.close()
        exit_code, output = self.run_cli(["1", str(source), "/exit"])
        self.assertEqual(exit_code, 0)
        saved = list_instances(instances_dir=self.instances)
        self.assertEqual([item["instance_id"] for item in saved], [instance_id])
        self.assertEqual(saved[0]["document_count"], 1)
        self.assertIn("batch-000002", output)
        reopened = open_instance(instance_id, instances_dir=self.instances)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.document_count, 1)

    def test_ask_and_ingest_modes_keep_the_instance_and_keep_questions_independent(self):
        """Mode switches preserve documents without carrying previous questions into context."""
        source = self.root / "notes.txt"
        source.write_text("Only ingest this in ingest mode.", encoding="utf-8")
        reply = LLMResponse(text="An independent answer.", provider="openai", requested_model="test-model",
                            model="test-snapshot", input_tokens=12, output_tokens=5, status="completed",
                            finish_reason="stop", response_id="test-reply", elapsed_seconds=0.01)
        with patch("llm_provider.call_llm", return_value=reply) as model:
            exit_code, output = self.run_cli([
                "", "/ask", "What is in my documents?", str(source),
                "/ingest", str(source), "/ask", "What is two plus two?", "/exit",
            ])
        self.assertEqual(model.call_count, 3)
        final_messages = model.call_args.args[0]
        self.assertEqual(len(final_messages), 2)
        self.assertEqual(json.loads(final_messages[1]["content"]),
                         [{"role": "user", "content": "What is two plus two?"},
                          {"role": "search", "results": []}])
        self.assertNotIn("Only ingest this in ingest mode.", str(final_messages))
        self.assertEqual(exit_code, 0)
        saved = list_instances(instances_dir=self.instances)
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["document_count"], 1)
        self.assertIn("ask> ", self.prompts)
        self.assertNotIn("chat> ", self.prompts)
        self.assertIn("ingest> ", self.prompts)
        self.assertIn("Assistant: An independent answer.", output)
        self.assertIn("The configured LLM plans source-linked searches; BM25 + mLateOn retrieves the passages.", output)
        self.assertIn("Search is prepared. Questions reuse compatible indexes.", output)
        # Two mode transitions prepare explicitly; the three questions retain
        # the API's existing freshness check and reuse their representations.
        self.assertEqual(self.preparation.call_count, 5)
        self.assertEqual(output.count("Supported formats (UTF-8):"), 2)
        self.assertIn('Required: "body"', output)
        self.assertIn('Optional: "metadata"', output)
        with closing(sqlite3.connect(Path(saved[0]["path"]) / "source.sqlite3")) as database:
            # Exactly one batch proves that the valid file path entered while
            # in ask mode was not accidentally treated as an ingestion request.
            self.assertEqual(database.execute("SELECT COUNT(*) FROM batches").fetchone()[0], 1)

    def test_each_ingest_to_ask_transition_prepares_before_the_question_prompt(self):
        """Prepare both the initial collection and later ingestions, once per transition."""
        source = self.root / "new notes.txt"
        source.write_text("A newly ingested document.", encoding="utf-8")
        prepared_counts = []

        def prepare(instance_path):
            """Observe the actual stored collection at each explicit preparation."""
            with closing(sqlite3.connect(instance_path / "source.sqlite3")) as database:
                prepared_counts.append(database.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            return {}

        self.preparation.side_effect = prepare
        with patch("llm_provider.call_llm") as model:
            exit_code, output = self.run_cli([
                "", "/ask", "/ask", "/ingest", str(source), "/ask", "/exit",
            ])
        self.assertEqual(exit_code, 0)
        self.assertEqual(prepared_counts, [0, 1])
        self.assertEqual(output.count("Preparing..."), 2)
        self.assertLess(output.index("Preparing..."), output.index("Ask mode:"))
        self.assertIn("ask> ", self.prompts)
        model.assert_not_called()

    def test_failed_preparation_stays_in_ingest_mode_and_can_be_retried(self):
        """A failed mode switch accepts another source file before preparation is retried."""
        source = self.root / "recovery.txt"
        source.write_text("Stored after failed preparation.", encoding="utf-8")
        self.preparation.side_effect = [ValueError("Missing local model"), {}]
        with patch("llm_provider.call_llm") as model:
            exit_code, output = self.run_cli(["", "/ask", str(source), "/ask", "/exit"])
        self.assertEqual(exit_code, 0)
        self.assertEqual(self.prompts, ["Instance [new]: ", "ingest> ", "ingest> ",
                                        "ingest> ", "ask> "])
        self.assertIn("Missing local model", output)
        self.assertIn("Still in ingest mode", output)
        self.assertEqual(output.count("Ask mode:"), 1)
        self.assertEqual(list_instances(instances_dir=self.instances)[0]["document_count"], 1)
        model.assert_not_called()

    def test_terminal_spinner_stops_and_preparation_stays_on_the_calling_thread(self):
        """Success, preparation errors and Ctrl-C all clean up the live progress display."""
        class TerminalOutput(io.StringIO):
            """Exercise the terminal display without requiring an interactive test runner."""

            def __init__(self):
                """Record an animation frame so the test need not guess a sleep duration."""
                super().__init__()
                self.animated = Event()

            def isatty(self):
                """Report a terminal so the real spinner thread is exercised."""
                return True

            def write(self, text):
                """Signal when the background display advances past its initial frame."""
                count = super().write(text)
                if text.startswith("\r") and "Preparing..." in text:
                    self.animated.set()
                return count

        for failure in (None, ValueError("Cannot prepare"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__):
                output = TerminalOutput()
                caller = current_thread()
                existing_threads = set(active_threads())
                spinner_threads = []

                def prepare():
                    """Check progress is visible while model preparation stays on this thread."""
                    self.assertIs(current_thread(), caller)
                    self.assertIn("| Preparing...", output.getvalue())
                    spinner_threads.extend(set(active_threads()) - existing_threads)
                    print("Internal preparation progress")
                    if failure is not None:
                        raise failure
                    self.assertTrue(output.animated.wait(timeout=2))

                instance = Mock(prepare_search=Mock(side_effect=prepare))
                with redirect_stdout(output):
                    if failure is None:
                        _prepare_for_ask(instance)
                    else:
                        with self.assertRaises(type(failure)):
                            _prepare_for_ask(instance)
                instance.prepare_search.assert_called_once_with()
                self.assertTrue(spinner_threads)
                self.assertTrue(all(not thread.is_alive() for thread in spinner_threads))
                self.assertNotIn("Internal preparation progress", output.getvalue())
                self.assertTrue(output.getvalue().endswith("\r" + " " * len("| Preparing...") + "\r"))

    def _reply_record(self, answer, *, status="completed"):
        """Build a small public reply with realistic display statistics and a log path."""
        return {
            "answer": answer, "status": status,
            "stats": {"model": "test-snapshot", "requested_model": "test-model",
                      "input_tokens": 120, "output_tokens": 30,
                      "retrieval_elapsed_seconds": 0.25, "model_elapsed_seconds": 0.5,
                      "elapsed_seconds": 1.0},
            "response_log": str(self.root / "query.json"),
        }

    def test_structured_reply_shows_answer_and_located_sources_without_changing_records(self):
        """Readable output retains markers, arbitrary source fields and precise passage ranges."""
        payload = {
            "answer": "Chennai meets the conditions.[1][2]\nIts safety sign-off is pending.[2]",
            "citations": {
                "[1]": {
                    "source": {"title": "Pilot decision", "source": "Demo News",
                               "published_at": "2026-12-07", "url": "https://example.test/policy",
                               "author": None, "labels": ["pilot", "approval"]},
                    "location": {"document_sha256": "a" * 64, "start_char": 12, "end_char": 58},
                },
                "[2]": {
                    "source": {"url": (self.root / "site report.md").as_uri()},
                    "location": {"document_sha256": "b" * 64, "start_char": 0, "end_char": 42},
                },
            },
        }
        result = self._reply_record(json.dumps(payload))
        original = deepcopy(result)
        log = Path(result["response_log"])
        log.write_text(json.dumps(result), encoding="utf-8")
        original_log = log.read_bytes()
        output = io.StringIO()
        with redirect_stdout(output):
            _show_reply(result)
        text = output.getvalue()
        self.assertLess(text.index("Answer\n"), text.index("Citations\n"))
        self.assertLess(text.index("Citations\n"), text.index("Statistics\n"))
        self.assertIn(payload["answer"], text)
        self.assertIn("[1] Pilot decision", text)
        self.assertIn("[2] site report.md", text)
        self.assertIn("Source: Demo News", text)
        self.assertIn("Published at: 2026-12-07", text)
        self.assertIn("URL: https://example.test/policy", text)
        self.assertIn('Labels: ["pilot", "approval"]', text)
        self.assertIn("Passage: characters 12–58 (end exclusive)", text)
        self.assertIn("Passage: characters 0–42 (end exclusive)", text)
        self.assertIn("Search: 0.25s | Answering: 0.50s | Total: 1.00s", text)
        self.assertIn(f"Record: {log}", text)
        self.assertNotIn(result["answer"], text)
        self.assertEqual(result, original)
        self.assertEqual(log.read_bytes(), original_log)

    def test_structured_abstention_explains_missing_evidence_without_raw_json(self):
        """A null answer remains an abstention, with an explicit empty citation list."""
        result = self._reply_record(json.dumps({"answer": None, "citations": {}}))
        output = io.StringIO()
        with redirect_stdout(output):
            _show_reply(result)
        text = output.getvalue()
        self.assertIn("Insufficient evidence in the retrieved sources", text)
        self.assertIn("Citations\n---------\nNone.", text)
        self.assertNotIn('"answer": null', text)
        self.assertEqual(json.loads(result["answer"]), {"answer": None, "citations": {}})

    def test_citation_with_malformed_url_remains_readable_and_preserves_metadata(self):
        """A source's URL string need not be parseable to display its answer and citation."""
        payload = {
            "answer": "The site is ready.[1]",
            "citations": {"[1]": {
                "source": {"url": "http://[", "reviewed_by": "Operations"},
                "location": {"document_sha256": "a" * 64, "start_char": 0, "end_char": 18},
            }},
        }
        result = self._reply_record(json.dumps(payload))
        original = deepcopy(result)
        output = io.StringIO()
        with redirect_stdout(output):
            _show_reply(result)
        text = output.getvalue()
        self.assertIn("The site is ready.[1]", text)
        self.assertIn("Citations\n", text)
        self.assertIn("URL: http://[", text)
        self.assertIn("Reviewed by: Operations", text)
        self.assertIn("Passage: characters 0–18", text)
        self.assertIn("Statistics\n", text)
        self.assertEqual(result, original)

    def test_excessively_nested_json_uses_raw_fallback_without_losing_response(self):
        """Decoder recursion limits must not prevent users seeing the original model output."""
        depth = sys.getrecursionlimit() + 100
        raw = ('{"answer":"A reply","citations":{"[1]":' + "[" * depth
               + "0" + "]" * depth + "}}")
        result = self._reply_record(raw)
        output = io.StringIO()
        # Decoder nesting ceilings vary across Python releases. Simulate that
        # resource-limit failure rather than depending on one specific ceiling.
        with redirect_stdout(output), patch("agent.cli.json.loads", side_effect=RecursionError):
            _show_reply(result)
        text = output.getvalue()
        self.assertIn(f"Assistant: {raw}", text)
        self.assertNotIn("\nAnswer\n", text)
        self.assertIn("Statistics\n", text)
        self.assertEqual(result["answer"], raw)

    def test_malformed_or_truncated_reply_stays_visible_without_being_repaired(self):
        """Formatting must not turn incomplete JSON or an invalid shape into a valid answer."""
        for raw, status in (("{\"answer\":\"An unfinished answer", "truncated"),
                            ("not JSON", "completed"),
                            ('{"answer": 7, "citations": {}}', "completed")):
            with self.subTest(raw=raw, status=status):
                result = self._reply_record(raw, status=status)
                output = io.StringIO()
                with redirect_stdout(output):
                    _show_reply(result)
                text = output.getvalue()
                self.assertIn(f"Assistant: {raw}", text)
                self.assertNotIn("\nAnswer\n", text)
                self.assertEqual("The reply reached the output-token limit" in text,
                                 status == "truncated")
                self.assertEqual(result["answer"], raw)

    def test_question_spinner_tracks_phases_and_cleans_up_after_failures_and_interrupts(self):
        """The display animates while asking stays on this thread, including failure paths."""
        class TerminalOutput(io.StringIO):
            """Observe an actual background spinner frame without relying on a sleep."""

            def __init__(self):
                """Remember the caller so only a frame from the spinner satisfies the event."""
                super().__init__()
                self.caller = current_thread()
                self.background_frame = Event()

            def isatty(self):
                """Exercise terminal animation rather than the piped-output path."""
                return True

            def write(self, text):
                """Signal after the background thread visibly draws a searching frame."""
                count = super().write(text)
                if current_thread() is not self.caller and "Searching..." in text:
                    self.background_frame.set()
                return count

        cases = ((None, "answering"), (RuntimeError("Search failed"), "searching"),
                 (RuntimeError("Answer failed"), "answering"),
                 (KeyboardInterrupt(), "searching"), (KeyboardInterrupt(), "answering"))
        for failure, failed_phase in cases:
            with self.subTest(failure=type(failure).__name__, phase=failed_phase):
                output, errors = TerminalOutput(), io.StringIO()
                caller = current_thread()
                existing_threads = set(active_threads())
                spinner_threads = []
                result = self._reply_record("Unmodified raw reply")

                def ask(question, *, on_progress):
                    """Simulate phase boundaries and errors without moving work to the spinner."""
                    self.assertIs(current_thread(), caller)
                    self.assertEqual(question, "Which site qualifies?")
                    self.assertIn("| Preparing...", output.getvalue())
                    on_progress("preparing")
                    on_progress("searching")
                    spinner_threads.extend(set(active_threads()) - existing_threads)
                    self.assertTrue(output.background_frame.wait(timeout=2))
                    print("Internal search progress")
                    print("Internal model progress", file=sys.stderr)
                    if failure is not None and failed_phase == "searching":
                        raise failure
                    on_progress("answering")
                    self.assertIn("| Answering...", output.getvalue())
                    if failure is not None:
                        raise failure
                    return result

                instance = Mock(ask=Mock(side_effect=ask))
                with redirect_stdout(output), redirect_stderr(errors):
                    if failure is None:
                        self.assertIs(_ask_with_progress(instance, "Which site qualifies?"), result)
                    else:
                        with self.assertRaises(type(failure)):
                            _ask_with_progress(instance, "Which site qualifies?")
                instance.ask.assert_called_once()
                self.assertTrue(spinner_threads)
                self.assertTrue(all(not thread.is_alive() for thread in spinner_threads))
                text = output.getvalue()
                self.assertLess(text.index("Preparing..."), text.index("Searching..."))
                if failed_phase == "answering":
                    self.assertLess(text.index("Searching..."), text.index("Answering..."))
                self.assertNotIn("Internal search progress", text)
                self.assertNotIn("Internal model progress", errors.getvalue())
                self.assertTrue(text.endswith("\r" + " " * len("| Preparing...") + "\r"))

    def test_piped_question_progress_prints_each_phase_once_without_animation(self):
        """Redirected sessions stay readable and do not create a spinner thread."""
        result = self._reply_record("Raw reply")

        def ask(question, *, on_progress):
            """Repeated phase notifications should not repeat the non-terminal status line."""
            for phase in ("preparing", "searching", "searching", "answering"):
                on_progress(phase)
            return result

        instance, output = Mock(ask=Mock(side_effect=ask)), io.StringIO()
        with redirect_stdout(output), patch("agent.cli.Thread") as spinner:
            self.assertIs(_ask_with_progress(instance, "Question"), result)
        self.assertEqual(output.getvalue(), "Preparing...\nSearching...\nAnswering...\n")
        spinner.assert_not_called()

    def test_eof_and_keyboard_interrupt_exit_cleanly_with_saved_instance(self):
        """Leaving the ingestion prompt must preserve the instance just created."""
        for interruption in (EOFError, KeyboardInterrupt):
            with self.subTest(interruption=interruption.__name__):
                before = len(list_instances(instances_dir=self.instances))
                exit_code, output = self.run_cli(["", interruption()])
                self.assertEqual(exit_code, 0)
                self.assertEqual(len(list_instances(instances_dir=self.instances)), before + 1)
                self.assertNotIn("Traceback", output)


if __name__ == "__main__":
    unittest.main()
