"""Verify the benchmark's ingestion/asking boundary without any live model calls.

Small snapshots exercise the real agent and SQLite storage. Only the shared
LLM call is replaced, so reference-answer leakage and accidental question
carryover are checked at the model boundary rather than assumed away.
"""

from contextlib import closing, redirect_stdout
import hashlib
import importlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from llm_provider import LLMResponse
from agent.answering.retrieval import bm25_capped_128, make_passage

# The directory name is a user-facing project name, not a Python identifier.
# importlib loads its namespace package without adding package boilerplate.
dataset = importlib.import_module("benchmarking-engine.MultiHopRAG.dataset")
runner = importlib.import_module("benchmarking-engine.MultiHopRAG.run")

REFERENCE_MARKER = "REFERENCE-ANSWER-MUST-NOT-REACH-AGENT"
EVIDENCE_MARKER = "ANNOTATED-EVIDENCE-MUST-NOT-REACH-AGENT"


def model_reply(text: str = "A generated response.") -> LLMResponse:
    """Return realistic provider metadata without credentials or network traffic."""
    return LLMResponse(
        text=text, provider="openai", requested_model="fixture-model", model="fixture-snapshot",
        input_tokens=20, output_tokens=5, status="completed", finish_reason="stop",
        response_id="fixture-response", elapsed_seconds=0.01,
    )


def scored_response(query, response, reference, documents):
    """Keep runner-only tests independent of the separately tested judge implementation."""
    return {"status": "completed", "question_type": reference["question_type"],
            "answer_correct": False, "judge": {"reference": reference}}


def score_summary(scores, references):
    """Expose enough progress to verify the runner's incremental persistence."""
    return {"question_count": len(references), "questions_scored": len(scores)}


class MultiHopRunTests(unittest.TestCase):
    """Keep benchmark data, source ingestion, and independent questions separated."""

    def setUp(self):
        """Create isolated data/run/instance folders for each functional test."""
        # These existing integration fixtures deliberately exercise BM25.
        # Changing the live workflow method must not load a dense model here.
        for name in ("prepare", "retrieve"):
            selected = patch(f"agent.answering.workflow.{name}", getattr(bm25_capped_128, name))
            selected.start()
            self.addCleanup(selected.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data_dir = self.root / "benchmark-data"
        self.runs_dir = self.root / "benchmark-runs"
        self.instances_dir = self.root / "instances"
        self.articles = [
            {"title": "Launch report", "author": None, "source": "Publisher A",
             "published_at": "2023-11-27T08:00:00+00:00", "category": "technology",
             "url": "https://example.invalid/launch", "body": "First article.\r\nExact text stays here.\r\n"},
            {"title": "Calendar report", "author": "Mira Sen", "source": "Publisher B",
             "published_at": "2023-11-28T08:00:00+00:00", "category": "news",
             "url": "https://example.invalid/calendar", "body": "Second article.\n"},
        ]
        self.write_snapshot()

    def write_snapshot(self, *, question_count: int = 2):
        """Build a tiny official-shaped snapshot with its own independently hashed bytes."""
        self.data_dir.mkdir(exist_ok=True)
        self.raw_questions = [
            {"query": f"Independent fixture question {index}?", "answer": REFERENCE_MARKER,
             "question_type": "inference_query",
             "evidence_list": [{"url": self.articles[0]["url"], "fact": EVIDENCE_MARKER}]}
            for index in range(1, question_count + 1)
        ]
        manifest = {"dataset": "fixture/MultiHopRAG", "repository": "https://example.invalid/dataset",
                    "revision": "fixture-revision", "authors": ["Fixture Author"],
                    "license": "ODC-BY", "files": {}}
        for filename, records in (("corpus.json", self.articles), ("MultiHopRAG.json", self.raw_questions)):
            content = (json.dumps(records, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            (self.data_dir / filename).write_bytes(content)
            manifest["files"][filename] = {"url": f"https://example.invalid/{filename}",
                                            "sha256": hashlib.sha256(content).hexdigest(),
                                            "bytes": len(content), "records": len(records)}
        (self.data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    def run_fixture(self, *, score_effect=scored_response):
        """Use real ingestion and answering while isolating runner-only grading checks."""
        with patch.object(runner, "score_response", side_effect=score_effect), \
                patch.object(runner, "summarize_scores", side_effect=score_summary), \
                redirect_stdout(io.StringIO()):
            return runner.run_benchmark(data_dir=self.data_dir, runs_dir=self.runs_dir,
                                        instances_dir=self.instances_dir)

    def test_installed_snapshot_is_pinned_and_keeps_the_complete_public_collection(self):
        """The installed files validate at 609 articles and 2,556 unchanged query positions."""
        documents, questions, manifest = dataset.load_dataset()
        self.assertEqual((len(documents), len(questions)), (609, 2556))
        self.assertEqual(manifest["dataset"], "yixuantt/MultiHopRAG")
        self.assertEqual(len(manifest["revision"]), 40)
        self.assertEqual(questions[0]["question_index"], 1)
        self.assertEqual(questions[-1]["question_index"], 2556)
        self.assertTrue(all(set(question) == {"question_index", "question"} for question in questions))

        # Audit every installed article, not only the tiny functional fixtures.
        # The adapter must split fields without rewriting or dropping content.
        articles = json.loads((dataset.DATA_DIR / "corpus.json").read_bytes())
        for article, document in zip(articles, documents):
            self.assertEqual(set(document), {"body", "metadata"})
            self.assertEqual(document["body"], article["body"])
            self.assertEqual(document["metadata"],
                             {key: value for key, value in article.items() if key != "body"})
            self.assertEqual(set(document["metadata"]),
                             {"title", "author", "source", "published_at", "category", "url"})

    def test_adapter_preserves_nullable_metadata_and_exact_article_bodies(self):
        """Body and metadata remain separate, while reference answer labels stay outside."""
        original_corpus = (self.data_dir / "corpus.json").read_bytes()
        documents, questions, _ = dataset.load_dataset(self.data_dir)
        self.assertEqual((self.data_dir / "corpus.json").read_bytes(), original_corpus)
        for article, document in zip(self.articles, documents):
            self.assertEqual(set(document), {"body", "metadata"})
            self.assertEqual(document["body"], article["body"])
            self.assertEqual(document["metadata"],
                             {key: value for key, value in article.items() if key != "body"})
        self.assertIsNone(documents[0]["metadata"]["author"])
        self.assertEqual(documents[1]["metadata"]["author"], "Mira Sen")
        projected = json.dumps({"documents": documents, "questions": questions})
        self.assertNotIn(REFERENCE_MARKER, projected)
        self.assertNotIn(EVIDENCE_MARKER, projected)
        self.assertEqual(dataset.load_references(self.data_dir), self.raw_questions)

    def test_run_ingests_once_and_asks_only_independent_question_strings(self):
        """Real ingestion and saved responses contain no references, scores, or prior turns."""
        with patch("llm_provider.call_llm", return_value=model_reply()) as provider:
            info = self.run_fixture()
        self.assertEqual(info["status"], "completed")
        self.assertEqual((info["corpus_document_count"], info["question_count"]), (2, 2))
        self.assertEqual(info["question_indices"], [1, 2])
        self.assertNotIn("question_selection", info)
        self.assertEqual((info["questions_asked"], info["responses_collected"], info["questions_scored"]),
                         (2, 2, 2))
        self.assertEqual(info["agent_context"], "question_and_retrieved_passages")
        self.assertEqual(provider.call_count, 2)
        for index, call in enumerate(provider.call_args_list):
            messages = call.args[0]
            self.assertEqual(len(messages), 2)
            self.assertEqual(json.loads(messages[1]["content"]),
                             [{"role": "user", "content": self.raw_questions[index]["query"]},
                              {"role": "search", "results": []}])

        run_dir = Path(info["run_dir"])
        self.assertTrue(run_dir.name.startswith("MultiHopRAG-"))
        self.assertTrue((run_dir / "report.md").is_file())
        self.assertIn(self.raw_questions[0]["query"], (run_dir / "report.md").read_text())
        self.assertEqual(json.loads((run_dir / "run.json").read_text()), info)
        preparation = json.loads((run_dir / "preparation.json").read_text())
        self.assertEqual(preparation, info["retrieval"])
        self.assertEqual(preparation["method"], "bm25_capped_128")
        self.assertEqual((preparation["document_count"], preparation["passage_count"]), (2, 2))
        ingestion = json.loads((run_dir / "ingestion.json").read_text())
        self.assertEqual((ingestion["added"], ingestion["reingested"]), (2, 0))
        self.assertEqual(ingestion["batch"]["batch_id"], info["ingestion_batch_id"])
        self.assertEqual([document["metadata"] for document in ingestion["documents"]],
                         [{key: value for key, value in article.items() if key != "body"}
                          for article in self.articles])
        responses = [json.loads(line) for line in (run_dir / "responses.jsonl").read_text().splitlines()]
        self.assertEqual([row["question_index"] for row in responses], [1, 2])
        self.assertTrue(all(set(row) == {"question_index", "question", "response"} for row in responses))
        self.assertTrue(all(row["response"]["stats"]["search_calls"] == 1 for row in responses))

        instance_path = self.instances_dir / info["instance_id"]
        with closing(sqlite3.connect(instance_path / "source.sqlite3")) as database:
            self.assertEqual(database.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 2)
            self.assertEqual(database.execute("SELECT COUNT(*) FROM batches").fetchone()[0], 1)
            # Verify that real ingestion stored the adapter's two fields intact.
            stored = database.execute("SELECT body, metadata FROM documents ORDER BY docid").fetchall()
            for article, (body, metadata) in zip(self.articles, stored):
                self.assertEqual(body, article["body"])
                self.assertEqual(json.loads(metadata),
                                 {key: value for key, value in article.items() if key != "body"})
            source_dump = "\n".join(database.iterdump())
        # Score records may contain reference labels; the original response
        # records and the agent's own storage and logs must remain label-free.
        saved_run = "\n".join((run_dir / name).read_text()
                              for name in ("run.json", "ingestion.json", "responses.jsonl"))
        saved_logs = "\n".join(path.read_text() for path in (instance_path / "logs").iterdir())
        for marker in (REFERENCE_MARKER, EVIDENCE_MARKER):
            self.assertNotIn(marker, source_dump + saved_run + saved_logs)
        scores = [json.loads(line) for line in (run_dir / "scores.jsonl").read_text().splitlines()]
        self.assertEqual([score["question_index"] for score in scores], [1, 2])
        self.assertEqual(scores[0]["judge"]["reference"], self.raw_questions[0])
        self.assertEqual(json.loads((run_dir / "summary.json").read_text()),
                         {"question_count": 2, "questions_scored": 2})

    def test_real_bm25_passages_reach_the_model_without_reference_labels(self):
        """The benchmark calls the agent preparation API and receives verifiable source ranges."""
        from agent.answering.retrieval.bm25_capped_128 import SETTINGS
        documents, _, _ = dataset.load_dataset(self.data_dir)
        question = {"question_index": 1, "question": "Which article says exact text stays here?"}
        reference = {**self.raw_questions[0], "query": question["question"]}
        # This boundary fixture supplies its own question rather than the
        # packaged file, so it must not claim the packaged question hash.
        with patch.object(runner, "load_dataset", return_value=(documents, [question], {"dataset": "fixture"})), \
                patch.object(runner, "load_references", return_value=[reference]), \
                patch("llm_provider.call_llm", return_value=model_reply()) as provider:
            info = self.run_fixture()
        preparation = info["retrieval"]
        self.assertEqual(preparation["method"], "bm25_capped_128")
        self.assertEqual(preparation["settings"], SETTINGS)
        self.assertGreaterEqual(preparation["preparation_elapsed_seconds"], 0)
        self.assertEqual(json.loads((Path(info["run_dir"]) / "preparation.json").read_text()), preparation)
        messages = provider.call_args.args[0]
        context = json.loads(messages[1]["content"])
        self.assertEqual(context[0], {"role": "user", "content": question["question"]})
        passages = context[1]["results"]
        self.assertTrue(passages)
        originals = {document["metadata"]["url"]: document for document in documents}
        for passage in passages:
            source = originals[passage["metadata"]["source"]["url"]]
            location = passage["metadata"]["location"]
            self.assertEqual(passage["metadata"]["source"], source["metadata"])
            self.assertEqual(passage["text"],
                             source["body"][location["start_char"]:location["end_char"]])
        self.assertNotIn(REFERENCE_MARKER, json.dumps(messages))
        self.assertNotIn(EVIDENCE_MARKER, json.dumps(messages))
        self.assertEqual(provider.call_count, 1)

    def test_corrupt_snapshot_is_rejected_before_creating_an_instance_or_run(self):
        """A changed download cannot silently become a different benchmark run."""
        with (self.data_dir / "corpus.json").open("ab") as corpus:
            corpus.write(b" ")
        with patch.object(runner, "create_instance") as create, patch("llm_provider.call_llm") as provider:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.run_fixture()
        create.assert_not_called()
        provider.assert_not_called()
        self.assertFalse(self.runs_dir.exists())
        self.assertFalse(self.instances_dir.exists())

    def test_full_entrypoint_runs_its_own_complete_question_file(self):
        """The original command invokes its own runner without selection parameters."""
        with patch.object(runner, "run_benchmark",
                          return_value={"responses_collected": 2556, "questions_scored": 2556,
                                        "run_dir": "/temporary/run"}) as run:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main([]), 0)
        run.assert_called_once_with(instance_id=None)

    def test_complete_pipeline_judges_only_after_collecting_all_agent_responses(self):
        """Collect both independent answers before exposing only correctness inputs to a judge."""
        answer = model_reply('{"answer":"A generated answer.","citations":{}}')
        judgment = model_reply(json.dumps({
            "answer_correct": False, "answer_reason": "The generated answer differs from the reference.",
        }))
        with patch("llm_provider.call_llm",
                   side_effect=[answer, answer, judgment, judgment]) as provider:
            with redirect_stdout(io.StringIO()):
                info = runner.run_benchmark(data_dir=self.data_dir, runs_dir=self.runs_dir,
                                            instances_dir=self.instances_dir)
        self.assertEqual((info["status"], info["responses_collected"], info["questions_scored"]),
                         ("completed", 2, 2))
        self.assertEqual(provider.call_count, 4)
        for call in provider.call_args_list[:2]:
            self.assertNotIn(REFERENCE_MARKER, json.dumps(call.args[0]))
            self.assertNotIn(EVIDENCE_MARKER, json.dumps(call.args[0]))
        for index, call in enumerate(provider.call_args_list[2:]):
            payload = json.loads(call.args[0][1]["content"])
            self.assertEqual(set(payload), {"question", "agent_answer", "reference_answer"})
            self.assertEqual(payload["question"], self.raw_questions[index]["query"])
            self.assertEqual(payload["reference_answer"], REFERENCE_MARKER)
            self.assertNotIn(EVIDENCE_MARKER, json.dumps(call.args[0]))
        run_dir = Path(info["run_dir"])
        scores = [json.loads(line) for line in (run_dir / "scores.jsonl").read_text().splitlines()]
        self.assertTrue(all(score["status"] == "completed" for score in scores))
        self.assertTrue(all(score["answer_correct"] is False for score in scores))
        self.assertEqual(json.loads((run_dir / "summary.json").read_text())["overall"]["question_count"], 2)
        instance_path = self.instances_dir / info["instance_id"]
        self.assertNotIn(REFERENCE_MARKER,
                         "\n".join(path.read_text() for path in (instance_path / "logs").iterdir()))

    def test_scorer_inputs_and_five_metrics_are_saved_and_reported_end_to_end(self):
        """Persist the scorer inputs before publishing deterministic retrieval/citation results and correctness."""
        self.articles[0]["body"] = "Acme revenue in 2022 was 10."
        self.articles[1]["body"] = "Acme revenue in 2023 was 15."
        query = "How much did Acme revenue increase from 2022 to 2023?"
        reference = {"query": query, "answer": "5", "question_type": "comparison_query",
                     "evidence_list": [{"url": article["url"], "fact": article["body"]}
                                       for article in self.articles]}
        manifest_path = self.data_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        for filename, records in (("corpus.json", self.articles), ("MultiHopRAG.json", [reference])):
            content = (json.dumps(records, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            (self.data_dir / filename).write_bytes(content)
            manifest["files"][filename].update(sha256=hashlib.sha256(content).hexdigest(),
                                                bytes=len(content), records=len(records))
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        passages = [make_passage(article["body"],
                                {key: value for key, value in article.items() if key != "body"},
                                0, len(article["body"])) for article in self.articles]
        answer = {"answer": "Revenue increased by 5.[1][2]",
                  "citations": {f"[{index}]": passage["metadata"]
                                for index, passage in enumerate(passages, 1)}}
        judgement = {
            "answer_correct": True, "answer_reason": "The difference is 15 minus 10.",
        }
        with patch("agent.answering.workflow.retrieve", return_value=passages), \
                patch("llm_provider.call_llm", side_effect=[model_reply(json.dumps(answer)),
                                                          model_reply(json.dumps(judgement))]) as provider:
            with redirect_stdout(io.StringIO()):
                info = runner.run_benchmark(data_dir=self.data_dir, runs_dir=self.runs_dir,
                                            instances_dir=self.instances_dir)
        self.assertEqual(provider.call_count, 2)
        run_dir = Path(info["run_dir"])
        score = json.loads((run_dir / "scores.jsonl").read_text())
        self.assertEqual(score["inputs"]["question"], query)
        self.assertEqual(score["inputs"]["reference"], reference)
        self.assertEqual(score["inputs"]["agent_response"]["answer"], json.dumps(answer))
        self.assertEqual(score["inputs"]["retrieval"]["passages"], passages)
        self.assertGreaterEqual(score["inputs"]["retrieval"]["elapsed_seconds"], 0)
        self.assertEqual(score["citation_integrity"]["valid_citation_count"], 2)
        self.assertEqual(score["citation_integrity"]["rate"], 1.0)
        self.assertEqual(score["retrieval"]["source_coverage"], 1.0)
        self.assertEqual(score["retrieval"]["fact_coverage"], 1.0)
        self.assertTrue(score["answer_correct"])
        overall = json.loads((run_dir / "summary.json").read_text())["overall"]
        self.assertEqual(overall["citation_integrity"]["rate"], 1.0)
        self.assertEqual(overall["answer_accuracy"], 1.0)
        text = (run_dir / "report.md").read_text()
        self.assertIn("Citation integrity", text)
        self.assertIn("15 minus 10", score["answer_reason"])
        self.assertNotIn("15 minus 10", text)
        self.assertIn("start_char", text)
        self.assertLess(text.index("### Query"), text.index("### Scoring"))
        self.assertNotIn("synthesis", score)

    def test_judge_failure_preserves_deterministic_score_and_stops_without_retry(self):
        """Keep every agent response and the failed score before stopping grading."""
        failure = {"status": "judge_error", "question_type": "inference_query",
                   "retrieval": {"source_coverage": 0.0}, "judge": {"error_type": "JudgeError"}}
        with patch("llm_provider.call_llm", return_value=model_reply()) as provider:
            with self.assertRaisesRegex(RuntimeError, "scoring judge failed"):
                self.run_fixture(score_effect=[failure, AssertionError("Must not retry")])
        self.assertEqual(provider.call_count, 2)
        run_dir = next(self.runs_dir.iterdir())
        info = json.loads((run_dir / "run.json").read_text())
        self.assertEqual((info["status"], info["responses_collected"], info["questions_scored"]),
                         ("failed", 2, 1))
        self.assertEqual(info["failed_question_index"], 1)
        scores = [json.loads(line) for line in (run_dir / "scores.jsonl").read_text().splitlines()]
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0]["retrieval"], failure["retrieval"])
        self.assertEqual(json.loads((run_dir / "summary.json").read_text())["questions_scored"], 1)

    def test_invalid_agent_response_is_recorded_and_scoring_continues(self):
        """A malformed answer is an evaluation failure rather than a judge retry."""
        results = [{"status": status, "question_type": "inference_query", "answer_correct": False}
                   for status in ("invalid_response", "completed")]
        with patch("llm_provider.call_llm", return_value=model_reply()):
            info = self.run_fixture(score_effect=results)
        self.assertEqual((info["status"], info["questions_scored"]), ("completed", 2))

    def test_invalid_questions_are_rejected_before_api_calls_or_run_creation(self):
        """A malformed question file must fail validation before any paid request or ingestion."""
        path = self.data_dir / "MultiHopRAG.json"
        for query in ("", "   ", None, 123):
            with self.subTest(query=query):
                self.raw_questions[1]["query"] = query
                content = json.dumps(self.raw_questions).encode("utf-8")
                path.write_bytes(content)
                manifest_path = self.data_dir / "manifest.json"
                manifest = json.loads(manifest_path.read_bytes())
                manifest["files"][path.name].update(
                    sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                with patch.object(runner, "create_instance") as create, patch("llm_provider.call_llm") as provider:
                    with self.assertRaises(ValueError):
                        self.run_fixture()
                create.assert_not_called()
                provider.assert_not_called()
                self.assertFalse(self.runs_dir.exists())

    def test_failed_request_stops_without_retry_and_retains_earlier_results(self):
        """Keep committed ingestion and earlier replies when a later model request fails."""
        self.write_snapshot(question_count=3)
        with patch("llm_provider.call_llm", side_effect=[model_reply(), RuntimeError("PRIVATE-UPSTREAM-DETAIL")]) as provider:
            with self.assertRaises(RuntimeError):
                self.run_fixture()
        self.assertEqual(provider.call_count, 2)
        run_dir = next(self.runs_dir.iterdir())
        info = json.loads((run_dir / "run.json").read_text())
        self.assertEqual(info["status"], "failed")
        self.assertEqual((info["questions_asked"], info["responses_collected"], info["failed_question_index"]), (2, 1, 2))
        responses = [json.loads(line) for line in (run_dir / "responses.jsonl").read_text().splitlines()]
        self.assertEqual([row["question_index"] for row in responses], [1])
        self.assertIn("finished_at_utc", info)
        self.assertEqual(info["error_type"], "RuntimeError")
        self.assertTrue((run_dir / "report.md").is_file())
        self.assertIn("failed", (run_dir / "report.md").read_text().lower())
        instance_path = self.instances_dir / info["instance_id"]
        with closing(sqlite3.connect(instance_path / "source.sqlite3")) as database:
            self.assertEqual(database.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 2)
            self.assertEqual(database.execute("SELECT COUNT(*) FROM batches").fetchone()[0], 1)
        recorded_text = "\n".join(path.read_text() for path in run_dir.iterdir())
        recorded_text += (instance_path / "logs/events.jsonl").read_text()
        self.assertNotIn("PRIVATE-UPSTREAM-DETAIL", recorded_text)


if __name__ == "__main__":
    unittest.main()
