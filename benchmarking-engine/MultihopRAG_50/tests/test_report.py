"""Verify readable reports from saved records without agent or judge requests."""

import importlib
import json
from pathlib import Path
import tempfile
import unittest

report = importlib.import_module("benchmarking-engine.MultihopRAG_50.report")


def reference(query: str, answer: str, *, null: bool = False) -> dict:
    """Keep reference answers and exact facts visibly distinct across questions."""
    return {"query": query, "answer": answer,
            "question_type": "null_query" if null else "inference_query",
            "evidence_list": [] if null else [{"url": "https://example.com/" + answer,
                                              "fact": answer + " is the exact fact.\nSecond line."}]}


def saved_question(index: int, expected: dict, *, supported: bool = True) -> tuple[dict, dict]:
    """Build public response and score logs, including arbitrary nested source metadata."""
    metadata = {"custom": {"ids": [1, None, {"nested": "kept"}]},
                "other": "A | B\n[link](https://example.com) <script>"}
    response = {"question_index": index, "question": expected["query"], "response": {
        "status": "completed", "answer": json.dumps({"answer": expected["answer"] + ".[1]",
                                                       "citations": {"[1]": metadata}}),
        "context": [{"role": "search", "results": [{"text": "Actual supplied passage.```text\n" + expected["answer"],
                                                       "metadata": metadata}]}],
        "messages": [{"role": "system", "content": "PRIVATE_PROVIDER_PROMPT"}],
        "stats": {"retrieval_elapsed_seconds": 0.012}}}
    score = {"question_index": index, "question": expected["query"],
             "question_type": expected["question_type"], "status": "completed", "answer_correct": True,
             "answer_reason": "The reference matches.", "retrieval": {
                 "source_coverage": 0.5, "evidence_text_coverage": 0.5,
                 "all_labelled_facts_retrieved": False, "retrieval_elapsed_seconds": 0.012,
                 "expected_source_count": 2, "retrieved_expected_source_count": 1,
                 "expected_fact_count": 2, "retrieved_expected_fact_count": 1,
                 "facts": [{"source_url": item["url"], "fact": " ".join(item["fact"].split()),
                            "retrieved": supported} for item in expected["evidence_list"]]},
             "citations": {"integrity_valid": True, "integrity_reason": "Metadata is unchanged.",
                           "claim_count": 1, "citation_claim_pair_count": 1,
                           "supported_citation_claim_pair_count": int(supported),
                           "supported_claim_count": int(supported), "support_rate": float(supported),
                           "supported_claim_coverage": float(supported)},
             "judge": {"status": "completed", "messages": ["PRIVATE_JUDGE_PROMPT"],
                       "result": {"claims": [{"claim": "A | claim\nwith [1]", "supported_by_citations": supported,
                                              "citations": [{"marker": "[1]", "supports_claim": supported}],
                                              "reason": "This is the saved support reason."}]}}}
    return response, score


def summary() -> dict:
    """Use distinctive summary values to prove the renderer never recalculates rates."""
    overall = {"question_count": 2, "questions_scored": 2, "ungraded_question_count": 0,
               "correct_answer_count": 2, "answer_accuracy": 1.0, "invalid_response_count": 0,
               "judge_error_count": 0, "response_format_valid_rate": 1.0,
               "null_question_count": 0, "correct_abstention_count": 0,
               "correct_abstention_rate": None, "answerable_question_count": 2,
               "unnecessary_abstention_count": 0, "unnecessary_abstention_rate": 0.0,
               "retrieval": {"evidence_question_count": 2, "source_coverage": 0.375,
                             "evidence_text_coverage": 0.625, "complete_evidence_rate": 0.5,
                             "timed_question_count": 2, "mean_retrieval_elapsed_seconds": 0.01},
               "citations": {"integrity_question_count": 2, "integrity_valid_rate": 1.0,
                             "support_question_count": 2, "support_rate": 0.5,
                             "supported_claim_coverage": 0.5}}
    return {"overall": overall, "by_question_type": {"inference_query": overall}}


class ReportTests(unittest.TestCase):
    """Keep summaries first and partial, null, and simulated measurements honest."""

    def setUp(self):
        """Create two reversed local question indices like the saved scorer demo."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.references = [reference("Who is first?", "First"), reference("Who is second?", "Second")]
        self.responses, self.scores = zip(*(saved_question(index, self.references[index - 1], supported=index == 2)
                                          for index in (2, 1)))
        self.info = {"benchmark": "MultihopRAG_50", "run_id": "saved-demo", "status": "completed",
                     "measurement": "scorer_simulation", "question_count": 2, "question_indices": [2, 1],
                     "responses_collected": 2, "questions_scored": 2,
                     "dataset": {"files": {"MultiHopRAG.json": {"records": 50}}},
                     "simulation": {"agent_responses": True, "retrieval_results": True,
                                    "retrieval_times": True, "judge_responses": False}}
        self.write("run.json", self.info)
        self.write("summary.json", summary())
        self.write("responses.jsonl", self.responses, lines=True)
        self.write("scores.jsonl", self.scores, lines=True)

    def write(self, name: str, value, *, lines: bool = False):
        """Save fixtures in exactly the runner's JSON and JSONL formats."""
        content = "\n".join(json.dumps(item) for item in value) if lines else json.dumps(value)
        (self.directory / name).write_text(content, encoding="utf-8")

    def render(self, references=None) -> str:
        """Render and return the sole human-facing artifact."""
        path = report.write_report(self.directory, references if references is not None else self.references)
        self.assertEqual(path, self.directory / "report.md")
        return path.read_text(encoding="utf-8")

    def test_summary_precedes_question_overview_and_details_using_saved_rates(self):
        """Whole-run values come first and use summary percentages, never pooled score facts."""
        text = self.render()
        self.assertLess(text.index("## Whole-run statistics"), text.index("## Question overview"))
        self.assertLess(text.index("## Question overview"), text.index("## Question details"))
        overview = text.split("## Question overview")[0]
        self.assertIn("| Source coverage | 37.5% |", overview)
        self.assertIn("| Fact coverage | 62.5% |", overview)
        self.assertIn("2 correct; 0 incorrect; 0 ungraded", overview)
        self.assertIn("average per-question rates", overview)
        self.assertIn("| Mean retrieval time (simulated) | 10.0 ms |", overview)
        self.assertNotIn("0.01", text)
        self.assertIn("[Question 2](#question-1)", text)

    def test_simulation_scope_and_real_judge_are_explicit(self):
        """Two selected fixture answers cannot appear to be a full real-agent benchmark."""
        text = self.render()
        self.assertIn("2 questions in this run, from the 50-question benchmark", text)
        self.assertIn("SCORER SIMULATION / DEMO", text)
        self.assertIn("agent responses: simulated", text)
        self.assertIn("retrieval results: simulated", text)
        self.assertIn("retrieval times: simulated", text)
        self.assertIn("judge responses: real (not simulated)", text)
        self.assertIn("not measure agent performance", text)
        self.assertIn("not a full 50-question benchmark result", text)

    def test_reference_pairing_uses_query_for_full_or_selected_reference_lists(self):
        """Local indices [2, 1] keep the right reference with either allowed reference input."""
        for references in (self.references, list(reversed(self.references)),
                           [*self.references, reference("Third unused query", "Third")]):
            with self.subTest(reference_count=len(references), first=references[0]["answer"]):
                text = self.render(references)
                second, first = text.split("### Question 2")[1].split("### Question 1")
                self.assertIn("**Question:** Who is second?", second)
                self.assertIn("**Reference answer:** Second", second)
                self.assertIn("**Agent answer:** Second.\\[1\\]", second)
                self.assertIn("**Reference answer:** First", first)
                self.assertNotIn("**Reference answer:** Second", first)
        wrong = self.render([reference("An unrelated question", "Wrong"), self.references[0]])
        self.assertIn("N/A — no matching reference.", wrong)
        self.assertNotIn("**Reference answer:** Wrong", wrong)

    def test_null_pending_and_judge_errors_do_not_become_zero_or_perfect_scores(self):
        """Undefined evidence/support and unknown answers stay N/A, including absent summaries."""
        self.info.update(status="failed", question_indices=[1, 2], failed_question_index=2,
                         error_type="RuntimeError")
        self.write("run.json", self.info)
        expected = reference("Unanswerable?", "Insufficient information", null=True)
        response, score = saved_question(1, expected)
        response["response"]["answer"] = '{"answer":null,"citations":{}}'
        score.update(answer_correct=None, answer_reason=None, status="judge_error", citations=None,
                     judge={"status": "error"}, retrieval={"source_coverage": None, "evidence_text_coverage": None,
                     "all_labelled_facts_retrieved": None, "facts": []})
        self.write("responses.jsonl", [response], lines=True)
        self.write("scores.jsonl", [score], lines=True)
        (self.directory / "summary.json").unlink()
        text = self.render([expected, self.references[1]])
        self.assertIn("**Status: FAILED** — results are incomplete.", text)
        self.assertIn("Run failure:** RuntimeError at question 2", text)
        self.assertIn("| Answer accuracy | N/A |", text)
        self.assertIn("| Source coverage | N/A |", text)
        self.assertIn("| Citation support | N/A |", text)
        self.assertIn("Abstained (answer: null).", text)
        self.assertIn("judge error; correctness and support remain unknown", text)
        self.assertIn("Failed before answer", text)
        self.assertNotIn("0.0%", text)
        self.assertNotIn("100.0%", text)

    def test_missing_logs_partial_summary_and_truncated_tail_still_render(self):
        """Early failures and a partly written final score cannot hide existing results."""
        self.info.update(status="interrupted", question_indices=[2, 1])
        self.write("run.json", self.info)
        self.write("summary.json", {"question_count": 2, "questions_scored": 0})
        for name in ("responses.jsonl", "scores.jsonl"):
            (self.directory / name).unlink()
        text = self.render()
        self.assertIn("**Status: INTERRUPTED**", text)
        self.assertIn("0 responses saved; 0 score records saved", text)
        self.assertEqual(text.count("| Not answered |"), 2)
        self.write("responses.jsonl", self.responses, lines=True)
        self.write("scores.jsonl", [self.scores[0]], lines=True)
        with (self.directory / "scores.jsonl").open("a", encoding="utf-8") as handle:
            handle.write('\n{"question_index":')
        self.assertIn("1 score records saved", self.render())

    def test_arbitrary_nested_metadata_and_exact_passages_are_preserved_without_prompts(self):
        """Complete metadata, actual context, reference wording, and claim reasoning remain auditable."""
        text = self.render()
        self.assertIn('"ids": [\n      1,\n      null,', text)
        self.assertIn('"nested": "kept"', text)
        self.assertIn("Actual supplied passage.```text", text)
        self.assertIn("````text", text)
        self.assertIn("> Second is the exact fact.\n> Second line.", text)
        self.assertIn("**Fact 1 — Found.** [example.com]", text)
        self.assertIn("**Fact 1 — Missing.** [example.com]", text)
        self.assertIn("This is the saved support reason.", text)
        self.assertIn("| \\[1\\] | No |", text)
        self.assertNotIn("PRIVATE_PROVIDER_PROMPT", text)
        self.assertNotIn("PRIVATE_JUDGE_PROMPT", text)
        self.assertIn("[scores.jsonl](scores.jsonl)", text)

    def test_markdown_in_table_source_values_cannot_create_cells_or_links(self):
        """Literal facts retain pipes, line breaks, HTML, and citation-like text safely."""
        values = summary()
        group = values["by_question_type"].pop("inference_query")
        values["by_question_type"]["A | B\n[link](target) <b> *bold* `code`"] = group
        self.write("summary.json", values)
        text = self.render()
        self.assertIn("A &#124; B<br>\\[link\\](target) &lt;b&gt; \\*bold\\* \\`code\\`", text)
        table_line = next(line for line in text.splitlines() if "A &#124; B<br>" in line)
        self.assertEqual(table_line.count("|"), 7)

    def test_report_is_the_only_file_mutation_and_can_be_regenerated(self):
        """Rendering does not change saved measurements or create derived score files."""
        before = {path.name: path.read_bytes() for path in self.directory.iterdir()}
        first = self.render()
        self.assertEqual(set(path.name for path in self.directory.iterdir()), {*before, "report.md"})
        self.assertEqual({name: (self.directory / name).read_bytes() for name in before}, before)
        self.assertEqual(self.render(), first)


if __name__ == "__main__":
    unittest.main()
