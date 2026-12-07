"""Check the scoring/usage report layout and preserve complete scorer inputs."""

from copy import deepcopy
import hashlib
import importlib
import json
import re
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

report = importlib.import_module("benchmarking-engine.MultihopRAG_50.report")


def reference(query: str, answer: str, *, null: bool = False) -> dict:
    """Build distinguishable gold answers and source facts without provider calls."""
    return {"query": query, "answer": answer, "question_type": "null_query" if null else "inference_query",
            "evidence_list": [] if null else [{"title": answer + " source", "url": "https://example.test/" + answer,
                                               "author": None, "source": "Test publisher", "published_at": "2026-01-02",
                                               "category": "science", "fact": answer + " is the labelled fact."}]}


def saved_question(index: int, expected: dict) -> tuple[dict, dict]:
    """Save the exact inputs consumed by the scorer alongside independent result fields."""
    text = "Exact supplied text: café / 東京.\n" + "Long source content. " * 300 + "\n```text\n<script>literal input</script>"
    metadata = {"source": {"title": expected["answer"] + " source", "url": "https://example.test/" + expected["answer"],
                            "arbitrary": {"values": [None, 7, {"source": "nested"}]}},
                "location": {"document_sha256": "a" * 64, "start_char": 24, "end_char": 24 + len(text)}}
    passage = {"text": text, "metadata": metadata}
    raw = json.dumps({"answer": expected["answer"] + ".[1]", "citations": {"[1]": metadata}}, ensure_ascii=False)
    response = {"question_index": index, "question": expected["query"], "response": {
        "status": "completed", "answer": raw, "context": [{"role": "search", "results": [passage]}],
        "stats": {"retrieval_elapsed_seconds": .012, "input_tokens": 1111, "output_tokens": 2222}}}
    score = {"question_index": index, "question": expected["query"], "question_type": expected["question_type"],
             "status": "completed", "response_format_valid": True, "abstained": False,
             "input_tokens": 1111,
             "inputs": {"question": expected["query"], "reference": deepcopy(expected),
                        "agent_response": {"status": "completed", "answer": raw},
                        "retrieval": {"passages": [passage], "elapsed_seconds": .012}},
             "retrieval": {"expected_source_count": 2, "retrieved_expected_source_count": 1, "source_coverage": .5,
                           "expected_fact_count": 2, "retrieved_expected_fact_count": 1, "fact_coverage": .5,
                           "retrieval_elapsed_seconds": .012,
                           "sources": [{"source_url": expected["evidence_list"][0]["url"], "retrieved": True}],
                           "facts": [{"source_url": expected["evidence_list"][0]["url"], "fact": expected["evidence_list"][0]["fact"], "retrieved": True}],
                           "passage_checks": [{"index": 1, "valid": True, "reason": "Exact source slice."}]},
             "citation_integrity": {"valid_citation_count": 1, "citation_count": 1, "rate": 1.,
                                    "checks": [{"marker": "[1]", "valid": True, "used": True, "reason": "Matches supplied passage."}],
                                    "reason": "Every citation maps to a supplied source range."},
             "answer_correct": True, "answer_reason": "Meaning matches the reference.",
             "judge": {"status": "completed", "messages": [{"role": "user", "content": "Exact correctness request"}],
                       "raw_response": '{"answer_correct":true,"answer_reason":"Equivalent meaning."}',
                       "result": {"answer_correct": True, "answer_reason": "Equivalent meaning."}}}
    return response, score


def summary() -> dict:
    """Use distinctive saved means to ensure the renderer never recomputes measurements."""
    group = {"question_count": 2, "questions_scored": 2, "ungraded_question_count": 0,
             "correct_answer_count": 2, "answer_accuracy": 1., "invalid_response_count": 0, "judge_error_count": 0,
             "null_question_count": 0, "answerable_question_count": 2,
             "input_tokens": {"measured_question_count": 2, "mean": 1234.5},
             "retrieval": {"evidence_question_count": 2, "source_coverage": .375, "fact_coverage": .625,
                           "timed_question_count": 2, "mean_retrieval_elapsed_seconds": .01},
             "citation_integrity": {"assessed_question_count": 2, "rate": .75}}
    return {"overall": group, "by_question_type": {"inference_query": group}}


class ReportTests(unittest.TestCase):
    """Keep inputs before results, usage explicit, and historical evidence intact."""

    def setUp(self):
        """Create reversed scheduled indices so question pairing cannot rely on row position."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.references = [reference("Who is first?", "First"), reference("Who is second?", "Second")]
        self.responses, self.scores = map(list, zip(*(saved_question(i, self.references[i - 1]) for i in (2, 1))))
        self.info = {"benchmark": "Fixture benchmark", "run_id": "fixture", "status": "completed",
                     "question_count": 2, "question_indices": [2, 1],
                     "dataset": {"files": {"MultiHopRAG.json": {"records": 50},
                                            "corpus.json": {"sha256": "shared-source-fingerprint"}}},
                     "retrieval": {"method": "bm25", "document_count": 609, "passage_count": 4976,
                                   "preparation_elapsed_seconds": .25, "settings": {"passage_words": 256, "top_k": 8}}}
        self.write("run.json", self.info)
        self.write("summary.json", summary())
        self.write("responses.jsonl", self.responses, lines=True)
        self.write("scores.jsonl", self.scores, lines=True)

    def write(self, name, value, *, lines=False):
        """Write fixtures in the benchmark's saved JSON/JSONL formats."""
        text = "\n".join(json.dumps(row, ensure_ascii=False) for row in value) if lines else json.dumps(value, ensure_ascii=False)
        (self.directory / name).write_text(text, encoding="utf-8")

    def render(self, references=None):
        """Return the one generated artifact without invoking any model."""
        path = report.write_report(self.directory, self.references if references is None else references)
        self.assertEqual(path, self.directory / "report.md")
        return path.read_text(encoding="utf-8")

    def sections(self, text):
        """Return the two scheduled question sections without whole-run details."""
        second, first = text.split("## Question 2", 1)[1].split("## Question 1", 1)
        return second, first.split("## Saved records", 1)[0]

    def blocks(self, section):
        """Decode raw JSON expansions rather than inspecting reformatted summaries."""
        chunks = re.findall(r"<details>\s*<summary>(.*?)</summary>\s*\n(.*?)\n</details>", section, re.S)
        decoded = {}
        for title, content in chunks:
            lines = content.strip().splitlines()
            self.assertRegex(lines[0], r"^`{3,}json$")
            self.assertEqual(lines[-1], lines[0][:-4])
            decoded[title] = json.loads("\n".join(lines[1:-1]))
        self.assertEqual(len(chunks), len(decoded))
        return decoded

    def test_overall_statistics_then_query_three_collapsed_inputs_and_scoring(self):
        """Each question has exactly the layout the user requested."""
        text = self.render()
        top = text.split("## Whole-run statistics", 1)[1].split("### Question-wise results", 1)[0]
        for name in ("Retrieval time", "Average input tokens", "Source coverage", "Fact coverage", "Citation integrity", "Answer accuracy"):
            self.assertIn("| " + name + " |", top)
        self.assertEqual(sum(line.startswith("| ") for line in top.splitlines()), 10)
        self.assertLess(text.index("## Whole-run statistics"), text.index("## Question 2"))
        for section, score in zip(self.sections(text), self.scores):
            order = ["### Query", "<summary>Benchmark solution</summary>",
                     "<summary>Retrieved info</summary>", "<summary>Agent response</summary>", "### Scoring"]
            positions = [section.index(label) for label in order]
            self.assertEqual(positions, sorted(positions))
            self.assertTrue(all(section.count(label) == 1 for label in order))
            blocks = self.blocks(section)
            self.assertEqual(list(blocks), ["Benchmark solution", "Retrieved info", "Agent response"])
            self.assertEqual(blocks["Benchmark solution"], score["inputs"]["reference"])
            self.assertEqual(blocks["Retrieved info"], score["inputs"]["retrieval"])
            self.assertEqual(blocks["Agent response"]["status"], score["inputs"]["agent_response"]["status"])
            self.assertEqual(blocks["Agent response"]["answer"],
                             json.loads(score["inputs"]["agent_response"]["answer"]))
            self.assertIn(score["inputs"]["question"], section)
            results = section.split("### Scoring", 1)[1]
            self.assertEqual(sum(line.startswith("| ") for line in results.splitlines()), 9)
            for absent in ("Expected answer:", "Agent answer:", "Scoring details", "Labelled-source checks",
                           "Labelled-fact checks", "Reference source metadata", "Meaning matches the reference.",
                           "Exact correctness request"):
                self.assertNotIn(absent, section)

    def test_agent_response_json_is_indented_without_changing_saved_input(self):
        """Nested JSON displays as an object instead of an escaped, unreadable string."""
        before = deepcopy(self.scores)
        text = self.render()
        section = self.sections(text)[0]
        agent_text = section.split("<summary>Agent response</summary>", 1)[1].split("</details>", 1)[0]
        displayed = self.blocks(section)["Agent response"]
        expected = json.loads(self.scores[0]["inputs"]["agent_response"]["answer"])
        self.assertEqual(displayed["answer"], expected)
        self.assertIn('  "answer": {\n    "answer": "Second.[1]",', agent_text)
        self.assertNotIn('\\"citations\\"', agent_text)
        self.assertEqual(self.scores, before)
        saved = json.loads((self.directory / "scores.jsonl").read_text().splitlines()[0])
        self.assertIsInstance(saved["inputs"]["agent_response"]["answer"], str)

    def test_malformed_nonobject_and_nonfinite_response_text_is_not_rewritten(self):
        """Pretty printing must not invent a usable response from invalid output."""
        values = ('{"answer":"unfinished', '[1, 2]', '42', 'null',
                  '{"answer":"Name","citations":{"[1]":{"bad":NaN}}}',
                  '{"answer":"Name","citations":{"[1]":{"bad":1e999}}}')
        for raw in values:
            with self.subTest(raw=raw):
                original = {"status": "completed", "answer": raw}
                before = deepcopy(original)
                self.assertEqual(report._readable_agent_response(original), original)
                self.assertEqual(original, before)

    def test_question_wise_table_uses_saved_results_in_scheduled_order(self):
        """Rows follow the details and retain individual values rather than whole-run means."""
        scores = deepcopy(self.scores)
        scores[1]["retrieval"].update(retrieval_elapsed_seconds=.025, source_coverage=.25,
                                      fact_coverage=0.)
        scores[1]["citation_integrity"]["rate"] = .5
        scores[1]["answer_correct"] = False
        self.write("scores.jsonl", scores, lines=True)
        text = self.render()
        overview, remaining = text.split("### Question-wise results", 1)
        table = remaining.split("<details>", 1)[0]
        rows = [line for line in table.splitlines() if line.startswith("| ")]
        self.assertEqual(rows[0], "| Question | Retrieval time | Input tokens | Source coverage | Fact coverage | Citation integrity | Cited documents | Answer correctness |")
        self.assertEqual(len(rows), 4)
        cells = [[cell.strip() for cell in row.split("|")[1:-1]] for row in rows[2:]]
        self.assertRegex(cells[0][0], r"2")
        self.assertRegex(cells[1][0], r"1")
        self.assertEqual(cells[0][1:], ["12.0 ms", "1111", "50.0%", "50.0%", "100.0%", "N/A", "Correct"])
        self.assertEqual(cells[1][1:], ["25.0 ms", "1111", "25.0%", "0.0%", "50.0%", "N/A", "Incorrect"])
        self.assertIn("37.5%", overview)
        self.assertIn("62.5%", overview)
        self.assertIn("75.0%", overview)
        self.assertLess(text.index("### Question-wise results"), text.index("## Question 2"))

    def test_cited_document_count_uses_saved_question_values_and_summary(self):
        """Counts appear in the headline, question table and details without recomputation."""
        scores = deepcopy(self.scores)
        scores[0]["citation_integrity"]["distinct_cited_document_count"] = 2
        scores[1]["citation_integrity"]["distinct_cited_document_count"] = 1
        saved = summary()
        saved["overall"]["cited_documents"] = {
            "assessed_answer_count": 2, "mean": 1.5, "at_least_two_count": 1}
        self.write("scores.jsonl", scores, lines=True)
        self.write("summary.json", saved)
        text = self.render()
        self.assertIn("| Distinct cited documents | 1.5 |", text)
        self.assertIn("| Answers citing at least two documents | 1 / 2 |", text)
        second, first = self.sections(text)
        self.assertIn("| Distinct cited documents | 2 |", second)
        self.assertIn("| Distinct cited documents | 1 |", first)

    def test_full_raw_inputs_survive_unicode_long_text_nested_metadata_and_fences(self):
        """Decoded input blocks preserve the complete saved objects, not interpretations."""
        text = self.render()
        for section, score in zip(self.sections(text), self.scores):
            blocks = self.blocks(section)
            self.assertEqual(blocks["Retrieved info"]["passages"][0]["text"],
                             score["inputs"]["retrieval"]["passages"][0]["text"])
            self.assertEqual(blocks["Retrieved info"]["passages"][0]["metadata"],
                             score["inputs"]["retrieval"]["passages"][0]["metadata"])
            self.assertEqual(blocks["Agent response"]["answer"],
                             json.loads(score["inputs"]["agent_response"]["answer"]))
            self.assertEqual(blocks["Benchmark solution"]["evidence_list"],
                             score["inputs"]["reference"]["evidence_list"])
            self.assertIn("````json", section)
        self.assertIn("12.0 ms", text)

    def test_run_settings_and_diagnostics_stay_in_saved_records(self):
        """Keep the report focused without deleting the underlying run information."""
        before = (self.directory / "run.json").read_bytes()
        text = self.render()
        for absent in ("Diagnostics:", "Run settings and shared source corpus", "Corpus SHA-256",
                       "shared-source-fingerprint", "not duplicated", "Initial preparation",
                       "0.250 s", "Rendered from saved records only"):
            self.assertNotIn(absent, text)
        self.assertEqual((self.directory / "run.json").read_bytes(), before)
        self.assertIn("[run.json](run.json)", text)

    def test_saved_scorer_inputs_take_precedence_over_other_response_copies(self):
        """Only the object actually consumed by scoring appears in the raw block."""
        altered = deepcopy(self.responses)
        altered[0]["response"]["answer"] = '{"answer":"Wrong copy","citations":{}}'
        self.write("responses.jsonl", altered, lines=True)
        text = self.render()
        self.assertNotIn("Wrong copy", text)
        self.assertEqual(self.blocks(self.sections(text)[0])["Agent response"]["answer"],
                         json.loads(self.scores[0]["inputs"]["agent_response"]["answer"]))

    def test_saved_means_are_not_recomputed_and_only_answer_input_usage_is_shown(self):
        """Display saved means without importing output tokens or judge usage."""
        text = self.render()
        for value in ("37.5%", "62.5%", "75.0%", "2 applicable responses", "2 / 2 correct"):
            self.assertIn(value, text)
        self.assertIn("| Average input tokens | 1,234.5 | 2 answering calls; excludes judge calls |", text)
        self.assertIn("| Input tokens | 1111 |", text)
        self.assertNotIn("2222", text)

    def test_missing_historical_usage_is_unknown_and_not_inferred_from_responses(self):
        """Old scores stay N/A even when another saved response includes token usage."""
        scores = deepcopy(self.scores)
        for score in scores:
            score.pop("input_tokens")
        saved = summary()
        saved["overall"].pop("input_tokens")
        self.write("scores.jsonl", scores, lines=True)
        self.write("summary.json", saved)
        text = self.render()
        self.assertIn("| Average input tokens | N/A | N/A answering calls; excludes judge calls |", text)
        for section in self.sections(text):
            self.assertIn("| Input tokens | N/A |", section)
        self.assertNotIn("1111", text)

    def test_zero_input_tokens_remain_a_measured_value(self):
        """A provider-reported zero must not be hidden as missing usage."""
        scores = deepcopy(self.scores)
        for score in scores:
            score["input_tokens"] = 0
        saved = summary()
        saved["overall"]["input_tokens"] = {"measured_question_count": 2, "mean": 0}
        self.write("scores.jsonl", scores, lines=True)
        self.write("summary.json", saved)
        text = self.render()
        self.assertIn("| Average input tokens | 0.0 | 2 answering calls; excludes judge calls |", text)
        for section in self.sections(text):
            self.assertIn("| Input tokens | 0 |", section)

    def test_partial_run_keeps_unknown_scores_and_pairs_pending_reference_by_index(self):
        """Pending inputs remain raw and get the correct reference, even in reversed order."""
        scores = deepcopy(self.scores[:1])
        scores[0].update(status="judge_error", answer_correct=None, answer_reason="Judge request failed.",
                         judge={"status": "error", "reason": "Safe failure details."})
        self.write("scores.jsonl", scores, lines=True)
        self.write("responses.jsonl", self.responses[:1], lines=True)
        self.info.update(status="failed", error_type="RuntimeError")
        self.write("run.json", self.info)
        saved = summary()
        saved["overall"].update(answer_accuracy=None, ungraded_question_count=2, judge_error_count=1)
        self.write("summary.json", saved)
        text = self.render()
        second, first = self.sections(text)
        self.assertIn("results are incomplete", text)
        self.assertIn("Not graded", text)
        self.assertIn("50.0%", text)
        question_table = text.split("### Question-wise results", 1)[1].split("<details>", 1)[0]
        rows = [line for line in question_table.splitlines() if line.startswith("| ")][2:]
        pending = [cell.strip() for cell in rows[1].split("|")[1:-1]]
        self.assertEqual(pending[1:], ["N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "Not graded"])
        self.assertEqual(self.blocks(second)["Agent response"]["answer"],
                         json.loads(scores[0]["inputs"]["agent_response"]["answer"]))
        self.assertEqual(self.blocks(first)["Benchmark solution"], self.references[0])
        self.assertNotIn("Safe failure details.", text)
        self.assertNotIn("Judge request failed.", text)

    def test_null_response_stays_raw_with_inapplicable_citation_integrity(self):
        """Do not replace the model's null value with an explanatory answer summary."""
        scores = deepcopy(self.scores)
        expected = reference("Unanswerable?", "Insufficient information.", null=True)
        row = scores[0]
        row["inputs"]["question"] = row["question"] = expected["query"]
        row["inputs"]["reference"] = expected
        row["inputs"]["agent_response"]["answer"] = '{"answer":null,"citations":{}}'
        row["retrieval"].update(source_coverage=None, fact_coverage=None, expected_source_count=0,
                                retrieved_expected_source_count=0, expected_fact_count=0,
                                retrieved_expected_fact_count=0, sources=[], facts=[])
        row["citation_integrity"].update(rate=None, citation_count=0, valid_citation_count=0,
                                         checks=[], reason="No citations required for an abstention.")
        self.write("scores.jsonl", scores, lines=True)
        text = self.render()
        block = self.blocks(self.sections(text)[0])["Agent response"]
        self.assertEqual(block["status"], row["inputs"]["agent_response"]["status"])
        self.assertEqual(block["answer"], {"answer": None, "citations": {}})
        self.assertIsNone(block["answer"]["answer"])
        self.assertIn("| Citation integrity | N/A |", text)
        self.assertNotIn("Abstained (", text)
        self.assertNotIn("No citations required for an abstention.", text)

    def test_malformed_response_is_not_parsed_repaired_or_summarized(self):
        """Invalid raw output remains verbatim inside the agent-response object."""
        scores = deepcopy(self.scores)
        scores[0]["inputs"]["agent_response"]["answer"] = '{"answer":"unfinished'
        scores[0].update(status="invalid_response", response_format_valid=False, answer_correct=False,
                         answer_reason="Invalid structured output.")
        scores[0]["citation_integrity"].update(rate=None)
        self.write("scores.jsonl", scores, lines=True)
        text = self.render()
        self.assertEqual(self.blocks(self.sections(text)[0])["Agent response"],
                         scores[0]["inputs"]["agent_response"])
        self.assertIn("Incorrect", text)
        self.assertIn("50.0%", text)
        self.assertNotIn("invalid structured response", text)
        self.assertNotIn("Invalid structured output.", text)

    def test_saved_diagnostics_do_not_add_interpretations_to_question_blocks(self):
        """Diagnostic prose remains in saved score records, not the requested report layout."""
        scores = deepcopy(self.scores)
        scores[0]["retrieval"]["passage_checks"] = [
            {"index": 1, "valid": False, "reason": "Text does not match the stated character range."}]
        scores[0]["retrieval"].update(source_coverage=0., fact_coverage=0.,
                                        retrieved_expected_source_count=0, retrieved_expected_fact_count=0)
        self.write("scores.jsonl", scores, lines=True)
        text = self.render()
        self.assertIn("| Fact coverage | 0.0% | 0 / 2 |", text)
        self.assertNotIn("Invalid retrieved passages", text)
        self.assertNotIn("Text does not match the stated character range.", text)

    def test_missing_reference_does_not_attach_unrelated_solution(self):
        """Without saved scorer inputs, query pairing still takes priority over position."""
        scores = deepcopy(self.scores)
        for score in scores:
            score.pop("inputs")
        self.write("scores.jsonl", scores, lines=True)
        text = self.render([reference("Unrelated question", "Wrong")])
        second, first = self.sections(text)
        self.assertEqual(self.blocks(second)["Benchmark solution"], {})
        self.assertEqual(self.blocks(first)["Benchmark solution"], {})

    def test_simulated_preview_is_still_clearly_marked(self):
        """Identify simulated data in the title without adding report boilerplate."""
        self.info.update(measurement="scorer_simulation", simulation={"agent_responses": True, "retrieval_times": True})
        self.write("run.json", self.info)
        before = (self.directory / "run.json").read_bytes()
        text = self.render()
        self.assertEqual(text.splitlines()[0], "# Simulated preview — Fixture benchmark — run report")
        for absent in ("SIMULATED SCORER DEMO", "not agent performance", "Simulation declarations",
                       '"retrieval_times": true'):
            self.assertNotIn(absent, text)
        self.assertEqual((self.directory / "run.json").read_bytes(), before)

        self.info["benchmark"] = "Scorer report preview — four simulated cases"
        self.write("run.json", self.info)
        text = self.render()
        self.assertEqual(text.splitlines()[0], "# Scorer report preview — four simulated cases — run report")
        self.assertNotIn("Simulated preview — ", text)

    def test_untrusted_header_is_escaped_and_untrusted_input_remains_fenced_data(self):
        """No source text can close its JSON fence or become active report markup."""
        self.info["benchmark"] = "<script>bad()</script> [click](javascript:bad)"
        self.write("run.json", self.info)
        text = self.render()
        self.assertIn("&lt;script&gt;bad()&lt;/script&gt;", text)
        self.assertIn("\\[click\\]", text)
        self.assertNotIn("# <script>", text)
        raw = self.blocks(self.sections(text)[0])["Retrieved info"]["passages"][0]["text"]
        self.assertIn("<script>literal input</script>", raw)
        self.assertIn("```text", raw)

    def test_report_is_deterministic_and_only_report_file_changes(self):
        """Rendering never invokes a provider or modifies saved scorer inputs/results."""
        files = list(self.directory.iterdir())
        before = {path.name: path.read_bytes() for path in files}
        with patch("llm_provider.call_llm", side_effect=AssertionError("Unexpected provider request")):
            first = self.render()
            second = self.render()
        self.assertEqual(first, second)
        self.assertEqual(before, {path.name: path.read_bytes() for path in files})
        self.assertEqual({path.name for path in self.directory.iterdir()} - set(before), {"report.md"})

    def test_pinned_reference_snapshot_rejects_evidence_edits_before_overwriting_report(self):
        """Even unchanged question wording cannot hide revised reference evidence."""
        raw = (json.dumps(self.references, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        self.info["dataset"]["files"]["MultiHopRAG.json"]["sha256"] = hashlib.sha256(raw).hexdigest()
        self.write("run.json", self.info)
        self.render()
        path = self.directory / "report.md"
        original = path.read_bytes()
        altered = deepcopy(self.references)
        altered[0]["evidence_list"][0]["fact"] += " Changed label."
        with self.assertRaisesRegex(ValueError, "Reference snapshot differs"):
            self.render(altered)
        self.assertEqual(path.read_bytes(), original)

    def test_real_packaged_snapshot_passes_without_assuming_json_whitespace(self):
        """The public file and selected file can use different JSON formatting."""
        path = Path(report.__file__).resolve().parent / "data" / "MultiHopRAG.json"
        raw = path.read_bytes()
        info = {"dataset": {"files": {"MultiHopRAG.json": {"sha256": hashlib.sha256(raw).hexdigest()}}}}
        references = json.loads(raw)
        # Check identity directly, without rendering thousands of questions.
        report._verify_reference_snapshot(info, references)
        changed = deepcopy(references)
        changed[0]["answer"] += " Wrong snapshot."
        with self.assertRaisesRegex(ValueError, "Reference snapshot differs"):
            report._verify_reference_snapshot(info, changed)

    def test_historical_metrics_cannot_be_silently_rendered_as_the_new_scorecard(self):
        """Keep old reports intact rather than deriving new measurements from old judgement fields."""
        path = self.directory / "report.md"
        path.write_text("Original historical report.\n")
        old = deepcopy(self.scores)
        old[0]["synthesis"] = {"demonstrated": True}
        self.write("scores.jsonl", old, lines=True)
        with self.assertRaisesRegex(ValueError, "historical scoring format"):
            self.render()
        self.assertEqual(path.read_text(), "Original historical report.\n")


if __name__ == "__main__":
    unittest.main()
