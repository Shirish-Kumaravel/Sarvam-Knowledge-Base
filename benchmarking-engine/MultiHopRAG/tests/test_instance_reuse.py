"""Exercise fresh and reused benchmark instances without spending model credits.

Each test uses its own temporary source store and the real BM25 preparation.
Only the local dataset loader and model replies are replaced; scoring and report
generation still run, so successful reuse covers the whole benchmark boundary.
"""

from contextlib import redirect_stderr, redirect_stdout
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent import KnowledgeAgent, create_instance
from agent.answering.retrieval import bm25_capped_128
from llm_provider import LLMResponse


BENCHMARK = Path(__file__).resolve().parents[1].name
runner = importlib.import_module(f"benchmarking-engine.{BENCHMARK}.run")


class InstanceReuseTests(unittest.TestCase):
    """Verify optional-instance behavior through the public API and CLI."""

    def setUp(self):
        """Use two source records and one unanswerable question in isolated folders."""
        # Reuse assertions below inspect the BM25 index specifically. Keep the
        # fixture explicit when the live workflow selects a different method.
        for name in ("prepare", "retrieve"):
            selected = patch(f"agent.answering.workflow.{name}", getattr(bm25_capped_128, name))
            selected.start()
            self.addCleanup(selected.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.instances = self.root / "instances"
        self.runs = self.root / "runs"
        self.documents = [
            {"body": "Cedar Observatory measured an asteroid on Monday.",
             "metadata": {"title": "Cedar record", "url": "https://example.invalid/cedar"}},
            {"body": "Birch Laboratory measured an asteroid on Tuesday.",
             "metadata": {"title": "Birch record", "url": "https://example.invalid/birch"}},
        ]
        self.query = "Which asteroid measurement occurred on Wednesday?"
        self.reference = {"query": self.query, "answer": "Insufficient information.",
                          "question_type": "null_query", "evidence_list": []}
        self.reply = LLMResponse(
            text='{"answer":null,"citations":{}}', provider="openai",
            requested_model="fixture-model", model="fixture-model", input_tokens=20,
            output_tokens=5, status="completed", finish_reason="stop",
            response_id="fixture-response", elapsed_seconds=0.01,
        )

    def run_fixture(self, instance_id=None):
        """Run real orchestration and scoring with no network access or public-data edits."""
        questions = [{"question_index": 1, "question": self.query}]
        with patch.object(runner, "load_dataset", return_value=(
                self.documents, questions, {"dataset": "fixture"})), \
                patch.object(runner, "load_references", return_value=[self.reference]), \
                patch("llm_provider.call_llm", return_value=self.reply), \
                redirect_stdout(io.StringIO()):
            return runner.run_benchmark(instance_id, runs_dir=self.runs,
                                        instances_dir=self.instances)

    def stored_instance(self, documents=None):
        """Create a saved instance that the runner must reopen rather than replace."""
        instance = create_instance(instances_dir=self.instances)
        self.addCleanup(instance.close)
        instance.ingest(self.documents if documents is None else documents)
        return instance

    def test_default_creates_instance_and_records_one_ingestion(self):
        """Omitting an ID preserves the original create-and-ingest workflow."""
        info = self.run_fixture()
        self.assertEqual(info["status"], "completed")
        self.assertFalse(info["instance_reused"])
        self.assertEqual(info["ingestion_batch_id"], "batch-000001")
        run_dir = Path(info["run_dir"])
        ingestion = json.loads((run_dir / "ingestion.json").read_text())
        self.assertEqual(ingestion["document_count"], 2)
        self.assertEqual(ingestion["added"], 2)
        self.assertEqual(len(list(self.instances.iterdir())), 1)

    def test_existing_instance_skips_ingestion_and_reuses_prepared_index(self):
        """Reusing sources adds no batch and leaves the prepared index unchanged."""
        instance = self.stored_instance(list(reversed(self.documents)))
        instance.prepare_search()
        source = instance.path / "source.sqlite3"
        index = instance.path / "retrieval" / "bm25_capped_128" / "index.sqlite3"
        source_before = source.read_bytes()
        index_before = (index.read_bytes(), index.stat().st_mtime_ns)
        with patch.object(runner, "create_instance") as create, \
                patch.object(KnowledgeAgent, "ingest",
                             side_effect=AssertionError("Existing instances must not ingest")):
            info = self.run_fixture(instance.instance_id)
        create.assert_not_called()
        self.assertEqual(info["instance_id"], instance.instance_id)
        self.assertTrue(info["instance_reused"])
        self.assertIsNone(info["ingestion_batch_id"])
        self.assertTrue(info["retrieval"]["reused"])
        self.assertEqual(source.read_bytes(), source_before)
        self.assertEqual((index.read_bytes(), index.stat().st_mtime_ns), index_before)
        run_dir = Path(info["run_dir"])
        self.assertFalse((run_dir / "ingestion.json").exists())
        self.assertEqual(json.loads((run_dir / "run.json").read_text()), info)
        self.assertTrue((run_dir / "report.md").exists())
        self.assertEqual((info["responses_collected"], info["questions_scored"]), (1, 1))

    def test_existing_sources_without_index_are_prepared_without_ingestion(self):
        """A missing representation is built while the source records stay intact."""
        instance = self.stored_instance()
        source = instance.path / "source.sqlite3"
        before = source.read_bytes()
        self.assertFalse((instance.path / "retrieval").exists())
        with patch.object(KnowledgeAgent, "ingest",
                          side_effect=AssertionError("No ingestion allowed")):
            info = self.run_fixture(instance.instance_id)
        self.assertFalse(info["retrieval"]["reused"])
        self.assertEqual(source.read_bytes(), before)
        self.assertTrue((Path(info["run_dir"]) / "preparation.json").is_file())

    def test_repeated_runs_keep_one_instance_and_separate_run_records(self):
        """Every benchmark execution gets its own results even when sources are shared."""
        first = self.run_fixture()
        second = self.run_fixture(first["instance_id"])
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertNotEqual(first["run_dir"], second["run_dir"])
        self.assertEqual(len(list(self.instances.iterdir())), 1)
        self.assertEqual(len(list(self.runs.iterdir())), 2)
        self.assertTrue((Path(first["run_dir"]) / "ingestion.json").exists())
        self.assertFalse((Path(second["run_dir"]) / "ingestion.json").exists())

    def test_wrong_corpus_is_rejected_before_preparation_or_model_calls(self):
        """Missing, extra, edited-body and edited-metadata sources cannot skew a run."""
        variants = {
            "missing": self.documents[:1],
            "extra": self.documents + [{"body": "An unrelated source.", "metadata": {}}],
            "body": [{**self.documents[0], "body": "Edited body."}, self.documents[1]],
            "metadata": [{**self.documents[0], "metadata": {"title": "Edited title"}},
                         self.documents[1]],
        }
        for name, documents in variants.items():
            with self.subTest(name=name):
                instance = self.stored_instance(documents)
                source = instance.path / "source.sqlite3"
                before = source.read_bytes()
                with patch.object(runner, "create_instance") as create, \
                        patch.object(KnowledgeAgent, "ingest") as ingest, \
                        patch.object(KnowledgeAgent, "prepare_search") as prepare, \
                        patch.object(KnowledgeAgent, "ask") as ask:
                    with self.assertRaisesRegex(ValueError, "source documents|corpus"):
                        self.run_fixture(instance.instance_id)
                for operation in (create, ingest, prepare, ask):
                    operation.assert_not_called()
                self.assertEqual(source.read_bytes(), before)

    def test_unknown_or_empty_instance_never_falls_back_to_creation(self):
        """Only omitted IDs request a fresh instance; invalid supplied IDs fail."""
        for instance_id in ("missing-instance", "", "../outside"):
            with self.subTest(instance_id=instance_id), \
                    patch.object(runner, "create_instance") as create, \
                    patch.object(KnowledgeAgent, "prepare_search") as prepare, \
                    patch.object(KnowledgeAgent, "ask") as ask:
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self.run_fixture(instance_id)
                for operation in (create, prepare, ask):
                    operation.assert_not_called()
        self.assertFalse(self.instances.exists())

    def test_cli_forwards_optional_instance_id(self):
        """Both CLI forms call the same API and return its report location."""
        result = {"responses_collected": 1, "questions_scored": 1,
                  "run_dir": str(self.runs / "fixture")}
        for arguments, expected in (([], None), (["--instance", "saved-id"], "saved-id")):
            with self.subTest(arguments=arguments), \
                    patch.object(runner, "run_benchmark", return_value=result) as run, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(arguments), 0)
                run.assert_called_once_with(instance_id=expected)

    def test_cli_help_and_unknown_options_do_not_start_a_run(self):
        """Help is free, and unapproved extra options are rejected before the API runs."""
        for arguments, code in ((["--help"], 0), (["--limit", "1"], 2), (["--instance"], 2)):
            with self.subTest(arguments=arguments), \
                    patch.object(runner, "run_benchmark") as run, \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as stopped:
                    runner.main(arguments)
                self.assertEqual(stopped.exception.code, code)
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
