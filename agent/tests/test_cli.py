"""Exercise CLI instance selection, mode switching, and source ingestion.

The terminal must call the same instance and ingestion API as Python callers.
Ask mode calls the answering API; all model replies in these tests are simulated.
"""

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent import create_instance, list_instances, open_instance
from agent.cli import main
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
        self.assertIn("Search indexes are prepared when needed and reused for later questions.", output)
        self.assertEqual(self.preparation.call_count, 3)
        self.assertEqual(output.count("Supported formats (UTF-8):"), 2)
        self.assertIn('Required: "body"', output)
        self.assertIn('Optional: "metadata"', output)
        with closing(sqlite3.connect(Path(saved[0]["path"]) / "source.sqlite3")) as database:
            # Exactly one batch proves that the valid file path entered while
            # in ask mode was not accidentally treated as an ingestion request.
            self.assertEqual(database.execute("SELECT COUNT(*) FROM batches").fetchone()[0], 1)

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
