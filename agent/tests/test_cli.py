"""Exercise CLI instance selection, mode switching, and source ingestion.

The terminal must prepare before accepting questions, retain ingest mode after
preparation errors, and stop its spinner even on interruption. Model work is
simulated; source storage and instance lifecycle use temporary real files.
"""

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from threading import Event, current_thread, enumerate as active_threads
from unittest.mock import Mock, patch

from agent import create_instance, list_instances, open_instance
from agent.cli import _prepare_for_ask, main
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
