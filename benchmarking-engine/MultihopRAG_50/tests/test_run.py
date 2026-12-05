"""Verify the independent 50-question benchmark without using model credits.

The audited subset keeps the public record shape and its own unchanged corpus.
Coverage checks protect the chosen cases; a copied-folder run verifies that no
other benchmark directory is needed to execute it.
"""

from collections import Counter
from contextlib import redirect_stdout
import hashlib
import importlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from agent.answering.retrieval import bm25_capped_128
from llm_provider import LLMResponse

dataset = importlib.import_module("benchmarking-engine.MultihopRAG_50.dataset")
runner = importlib.import_module("benchmarking-engine.MultihopRAG_50.run")

# These pins identify the unchanged corpus and the reviewed question snapshot.
# Tests need no sibling benchmark files to verify the packaged data.
CORPUS_SHA256 = "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f"
QUESTIONS_SHA256 = "0927b4b2add24435ecc46bad63bca59dc5c4ecba51680c9ac19ed7e25887c15c"


class MultihopRAG50Tests(unittest.TestCase):
    """Protect native question records, agreed coverage, and independent execution."""

    def setUp(self):
        """Keep existing BM25 integration checks independent of the live method."""
        for name in ("prepare", "retrieve"):
            selected = patch(f"agent.answering.workflow.{name}", getattr(bm25_capped_128, name))
            selected.start()
            self.addCleanup(selected.stop)

    def test_entrypoint_uses_its_own_runner_and_local_data(self):
        """The small command invokes its own runner with no selection manifest or options."""
        with patch.object(runner, "run_benchmark",
                          return_value={"responses_collected": 50, "questions_scored": 50,
                                        "run_dir": "/temporary/run"}) as run:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main([]), 0)
        run.assert_called_once_with(instance_id=None)
        self.assertEqual(runner.BENCHMARK_NAME, "MultihopRAG_50")
        self.assertEqual(runner.DATA_DIR, Path(runner.__file__).resolve().parent / "data")
        self.assertEqual(dataset.DATA_DIR, runner.DATA_DIR)
        self.assertFalse((dataset.DATA_DIR / "selection.json").exists())

    def test_native_question_records_preserve_the_chosen_cases_and_source_coverage(self):
        """Keep the public record shape, the selected cases, and the agreed scenario balance."""
        documents, questions, manifest = dataset.load_dataset()
        question_bytes = (dataset.DATA_DIR / "MultiHopRAG.json").read_bytes()
        corpus_bytes = (dataset.DATA_DIR / "corpus.json").read_bytes()
        raw = json.loads(question_bytes)
        corpus = json.loads(corpus_bytes)
        self.assertEqual(hashlib.sha256(question_bytes).hexdigest(), QUESTIONS_SHA256)
        self.assertEqual(hashlib.sha256(corpus_bytes).hexdigest(), CORPUS_SHA256)
        self.assertEqual((len(documents), len(questions), len(raw)), (609, 50, 50))
        self.assertEqual(manifest["files"]["MultiHopRAG.json"]["records"], 50)
        self.assertEqual([question["question_index"] for question in questions], list(range(1, 51)))
        self.assertEqual(dataset.load_references(), raw)

        articles = {article["url"]: article for article in corpus}
        cells = Counter()
        publisher_cells = Counter()
        categories = set()
        for question, record in zip(questions, raw):
            self.assertEqual(set(record), {"query", "answer", "question_type", "evidence_list"})
            self.assertEqual(question["question"], record["query"])
            self.assertEqual(set(question), {"question_index", "question"})
            urls = {evidence["url"] for evidence in record["evidence_list"]}
            publishers = {articles[url]["source"] for url in urls}
            cells[(record["question_type"], len(urls))] += 1
            if urls:
                publisher_cells[(record["question_type"], len(urls), len(publishers) == 1)] += 1
            categories.update(articles[url]["category"] for url in urls)
            for evidence in record["evidence_list"]:
                self.assertIn(evidence["fact"], articles[evidence["url"]]["body"])

        expected = {("inference_query", count): 6 for count in (2, 3, 4)}
        expected.update({(kind, count): 6 for kind in ("comparison_query", "temporal_query") for count in (2, 3)})
        expected[("null_query", 0)] = 8
        self.assertEqual(dict(cells), expected)
        for kind, source_count in expected:
            if source_count:
                # One temporal cell relaxes publisher balance to exclude a
                # questionable date/label instead of mechanically meeting a quota.
                same_publisher = 1 if (kind, source_count) == ("temporal_query", 3) else 2
                self.assertEqual(publisher_cells[(kind, source_count, True)], same_publisher)
                self.assertEqual(publisher_cells[(kind, source_count, False)], 6 - same_publisher)
        self.assertEqual(categories, {"technology", "business", "sports", "entertainment", "science", "health"})

    def test_copied_benchmark_runs_using_only_its_local_files_and_the_agent(self):
        """Run the real 50-question scoring pipeline with only provider replies simulated."""
        source = Path(runner.__file__).resolve().parent
        reply = LLMResponse(
            text='{"answer":null,"citations":{}}', provider="openai", requested_model="fixture-model",
            model="fixture-model", input_tokens=20, output_tokens=5, status="completed",
            finish_reason="stop", response_id="fixture-response", elapsed_seconds=0.01,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            copied = root / "project" / "benchmarking-engine" / "MultihopRAG_50"
            shutil.copytree(source, copied, ignore=shutil.ignore_patterns("__pycache__", "tests"))
            references = json.loads((copied / "data" / "MultiHopRAG.json").read_bytes())
            requests = []

            def respond(messages):
                """Return 50 abstentions; all their correctness checks are deterministic."""
                requests.append(messages)
                position = len(requests) - 1
                self.assertLess(position, 50, "Abstentions must not trigger judge requests")
                context = json.loads(messages[1]["content"])
                self.assertEqual(context, [
                    {"role": "user", "content": references[position]["query"]},
                    {"role": "search", "results": []},
                ])
                return reply

            # Import the copied files as their own namespace package. The copy
            # has no sibling MultiHopRAG directory, so local defaults must suffice.
            package_name = "_isolated_multihop50"
            package = ModuleType(package_name)
            package.__path__ = [str(copied)]
            with patch.dict(sys.modules, {package_name: package}), patch.object(sys, "path", list(sys.path)):
                isolated = importlib.import_module(package_name + ".run")
                self.assertEqual(isolated.DATA_DIR, (copied / "data").resolve())
                # This test isolates folder independence and grading order.
                # Its deliberately blank search context is explicit now that
                # ordinary agent requests use the real BM25 retriever.
                with patch("agent.answering.workflow.retrieve", return_value=[]), \
                        patch("llm_provider.call_llm", side_effect=respond) as provider:
                    with redirect_stdout(io.StringIO()):
                        info = isolated.run_benchmark(runs_dir=root / "runs", instances_dir=root / "instances")
            self.assertEqual(info["benchmark"], "MultihopRAG_50")
            self.assertEqual(info["status"], "completed")
            self.assertEqual((info["corpus_document_count"], info["question_count"],
                              info["responses_collected"], info["questions_scored"]), (609, 50, 50, 50))
            self.assertEqual(info["question_indices"], list(range(1, 51)))
            self.assertTrue(Path(info["run_dir"]).name.startswith("MultihopRAG_50-"))
            self.assertEqual(provider.call_count, 50)
            run_dir = Path(info["run_dir"])
            self.assertTrue((run_dir / "report.md").is_file())
            self.assertEqual(len((run_dir / "responses.jsonl").read_text().splitlines()), 50)
            scores = [json.loads(line) for line in (run_dir / "scores.jsonl").read_text().splitlines()]
            self.assertEqual(len(scores), 50)
            self.assertTrue(all(score["status"] == "completed" for score in scores))
            self.assertEqual(sum(score["answer_correct"] for score in scores), 8)
            overall = json.loads((run_dir / "summary.json").read_text())["overall"]
            self.assertEqual(overall["correct_answer_count"], 8)
            self.assertEqual(overall["answer_accuracy"], 0.16)
            self.assertEqual(overall["retrieval"]["evidence_question_count"], 42)
            self.assertEqual(overall["retrieval"]["source_coverage"], 0.0)
            self.assertEqual(overall["retrieval"]["fact_coverage"], 0.0)
            self.assertIsNone(overall["citation_integrity"]["rate"])
            self.assertTrue(all(score["judge"]["status"] == "not_run" for score in scores))
            for index, score in enumerate(scores):
                self.assertEqual(score["inputs"]["question"], references[index]["query"])
                self.assertEqual(score["inputs"]["reference"], references[index])
                self.assertEqual(score["inputs"]["retrieval"]["passages"], [])
            for call in provider.call_args_list[:50]:
                context = json.loads(call.args[0][1]["content"])
                self.assertEqual(context[1], {"role": "search", "results": []})

    def test_bm25_preparation_and_exact_source_passages_are_recorded(self):
        """Run a real two-source search while keeping grading labels outside the agent."""
        from agent.answering.retrieval.bm25_capped_128 import SETTINGS
        documents = [
            {"body": "Cedar Observatory measured the asteroid on Monday.",
             "metadata": {"url": "https://example.invalid/cedar", "title": "Cedar record"}},
            {"body": "Birch Laboratory confirmed the asteroid result on Tuesday.",
             "metadata": {"url": "https://example.invalid/birch", "title": "Birch record"}},
        ]
        query = "Which observatory measured the asteroid?"
        reference = {"query": query, "answer": "REFERENCE-ONLY-LABEL",
                     "question_type": "inference_query",
                     "evidence_list": [{"url": documents[0]["metadata"]["url"],
                                        "fact": "EVIDENCE-ONLY-LABEL"}]}
        reply = LLMResponse(
            text='{"answer":null,"citations":{}}', provider="openai", requested_model="fixture-model",
            model="fixture-model", input_tokens=20, output_tokens=5, status="completed",
            finish_reason="stop", response_id="fixture-response", elapsed_seconds=0.01,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(runner, "load_dataset", return_value=(
                    documents, [{"question_index": 1, "question": query}], {"dataset": "fixture"})), \
                    patch.object(runner, "load_references", return_value=[reference]), \
                    patch.object(runner, "score_response", return_value={
                        "status": "completed", "question_type": "inference_query",
                        "answer_correct": False}), \
                    patch.object(runner, "summarize_scores", return_value={
                        "question_count": 1, "questions_scored": 1}), \
                    patch("llm_provider.call_llm", return_value=reply) as provider, \
                    redirect_stdout(io.StringIO()):
                info = runner.run_benchmark(runs_dir=root / "runs", instances_dir=root / "instances")
            run_dir = Path(info["run_dir"])
            preparation = json.loads((run_dir / "preparation.json").read_text())
            self.assertEqual(preparation, info["retrieval"])
            self.assertEqual(preparation["method"], "bm25_capped_128")
            self.assertEqual(preparation["settings"], SETTINGS)
            self.assertEqual((preparation["document_count"], preparation["passage_count"]), (2, 2))
            self.assertGreaterEqual(preparation["preparation_elapsed_seconds"], 0)
            self.assertEqual(info["agent_context"], "question_and_retrieved_passages")
            messages = provider.call_args.args[0]
            context = json.loads(messages[1]["content"])
            self.assertEqual(context[0], {"role": "user", "content": query})
            passages = context[1]["results"]
            self.assertTrue(passages)
            originals = {document["metadata"]["url"]: document for document in documents}
            for passage in passages:
                source = originals[passage["metadata"]["source"]["url"]]
                location = passage["metadata"]["location"]
                self.assertEqual(passage["metadata"]["source"], source["metadata"])
                self.assertEqual(passage["text"],
                                 source["body"][location["start_char"]:location["end_char"]])
            self.assertNotIn("REFERENCE-ONLY-LABEL", json.dumps(messages))
            self.assertNotIn("EVIDENCE-ONLY-LABEL", json.dumps(messages))
            self.assertEqual(provider.call_count, 1)


if __name__ == "__main__":
    unittest.main()
