"""Check the five agreed measurements without a network or model request."""

from copy import deepcopy
import importlib
import json
import math
import unittest
from unittest.mock import patch

from agent.answering.retrieval import make_passage

scoring = importlib.import_module("benchmarking-engine.MultihopRAG_50.scoring")


def reference(*, null=False, query="When was the launch?"):
    """Keep labelled facts distinct from the final reference answer."""
    return {"query": query, "answer": "Insufficient information." if null else "Tuesday",
            "question_type": "null_query" if null else "inference_query",
            "evidence_list": [] if null else [
                {"url": "https://example.test/a", "fact": "The launch happened on Tuesday."},
                {"url": "https://example.test/b", "fact": "It happened after Monday."}]}


def response(passages, *, answer="Tuesday.[1]", citations=None, elapsed=0.02):
    """Supply the same raw JSON, search context and retrieval timing as the agent."""
    if citations is None:
        citations = {"[1]": passages[0]["metadata"]} if passages and answer is not None else {}
    return {"status": "completed", "answer": json.dumps({"answer": answer, "citations": citations}),
            "context": [{"role": "user", "content": "When was the launch?"},
                        {"role": "search", "results": passages}],
            "stats": {"retrieval_elapsed_seconds": elapsed, "input_tokens": 999}}


def judgement(correct=True):
    """Return only the correctness decision supplied by the simplified judge."""
    return {"result": {"answer_correct": correct, "answer_reason": "Meaning checked against the reference."},
            "provider": "fixture", "messages": [], "raw_response": "fixture judgement"}


class ScoringTests(unittest.TestCase):
    """Separate retrieval, citation pointers and answer meaning in every result."""

    def setUp(self):
        """Use real source slices while replacing the single correctness-judge boundary."""
        self.documents = [
            {"body": "First fact. The launch happened on Tuesday. Last line.",
             "metadata": {"url": "https://example.test/a", "title": "First source", "extra": None}},
            {"body": "Second fact. It happened after Monday.",
             "metadata": {"url": "https://example.test/b", "title": "Second source", "extra": None}},
        ]
        mock = patch.object(scoring, "judge_response", return_value=judgement())
        self.judge = mock.start()
        self.addCleanup(mock.stop)

    def passage(self, index, text=None):
        """Build an actual exact-source passage with independently verifiable offsets."""
        document = self.documents[index]
        text = document["body"] if text is None else text
        start = document["body"].index(text)
        return make_passage(document["body"], document["metadata"], start, start + len(text))

    def score(self, saved, expected=None):
        """Use the public scorer exactly as the benchmark runner does."""
        expected = reference() if expected is None else expected
        return scoring.score_response(expected["query"], saved, expected, self.documents)

    def test_retrieval_is_independent_of_answer_correctness(self):
        """A wrong conclusion does not erase evidence successfully passed to the model."""
        self.judge.return_value = judgement(False)
        result = self.score(response([self.passage(0), self.passage(1)], answer="Wednesday.[1]"))
        self.assertFalse(result["answer_correct"])
        self.assertEqual(result["retrieval"]["source_coverage"], 1)
        self.assertEqual(result["retrieval"]["fact_coverage"], 1)
        self.assertEqual(result["retrieval"]["retrieval_elapsed_seconds"], 0.02)
        self.assertEqual(result["input_tokens"], 999)
        self.assertNotIn("all_labelled_facts_retrieved", result["retrieval"])
        self.assertNotIn("synthesis", result)

    def test_exact_scoring_inputs_are_saved_as_independent_copies(self):
        """The question, reference, raw response, passages and timing stay inspectable."""
        expected = reference()
        saved = response([self.passage(0)])
        original = deepcopy(saved)
        result = self.score(saved, expected)
        self.assertEqual(result["inputs"]["question"], expected["query"])
        self.assertEqual(result["inputs"]["reference"], expected)
        self.assertEqual(result["inputs"]["agent_response"], {"status": "completed", "answer": saved["answer"]})
        self.assertEqual(result["inputs"]["retrieval"], {"passages": saved["context"][1]["results"], "elapsed_seconds": 0.02})
        self.assertEqual(saved, original)
        expected["evidence_list"][0]["fact"] = "Changed after scoring"
        saved["context"][1]["results"][0]["text"] = "Changed after scoring"
        self.assertNotIn("Changed after scoring", json.dumps(result["inputs"]))
        self.judge.assert_called_once_with("When was the launch?", "Tuesday.[1]", "Tuesday")

    def test_source_coverage_can_exceed_fact_coverage(self):
        """The right article's wrong paragraph earns source credit, not fact credit."""
        result = self.score(response([self.passage(0, "First fact."), self.passage(1)]))
        self.assertEqual(result["retrieval"]["source_coverage"], 1)
        self.assertEqual(result["retrieval"]["fact_coverage"], 0.5)

    def test_duplicates_do_not_add_credit_and_wrong_source_text_does_not_match(self):
        """Facts are source/text pairs, not a bag of words from any article."""
        self.documents[1]["body"] += " The launch happened on Tuesday."
        first = self.passage(0, "First fact.")
        wrong_source = self.passage(1, "The launch happened on Tuesday.")
        result = self.score(response([first, first, wrong_source]))
        self.assertEqual(result["retrieval"]["retrieved_expected_source_count"], 2)
        self.assertEqual(result["retrieval"]["retrieved_expected_fact_count"], 0)

    def test_invalid_passage_location_has_no_evidence_credit(self):
        """Altered bounds cannot earn source, fact or citation credit."""
        passage = self.passage(0)
        passage["metadata"]["location"]["end_char"] -= 1
        result = self.score(response([passage]))
        self.assertEqual(result["retrieval"]["source_coverage"], 0)
        self.assertEqual(result["retrieval"]["fact_coverage"], 0)
        self.assertFalse(result["retrieval"]["passage_checks"][0]["valid"])
        self.assertEqual(result["citation_integrity"]["rate"], 0)

    def test_adjacent_unicode_passages_can_jointly_cover_a_fact(self):
        """Whitespace normalization may join supplied spans without losing Unicode offsets."""
        self.documents[0]["body"] = "Café launch\r\nhappened on Tuesday."
        expected = reference()
        expected["evidence_list"] = [{"url": "https://example.test/a", "fact": "Café launch happened on Tuesday."}]
        parts = [self.passage(0, "Café launch"), self.passage(0, "happened on Tuesday.")]
        result = self.score(response(parts), expected)
        self.assertEqual(result["retrieval"]["fact_coverage"], 1)

    def test_unseen_words_are_not_borrowed_between_disjoint_passages(self):
        """The source body verifies gaps but cannot become extra model-visible evidence."""
        expected = reference()
        expected["evidence_list"] = [{"url": "https://example.test/a", "fact": self.documents[0]["body"]}]
        result = self.score(response([self.passage(0, "First fact."), self.passage(0, "Last line.")]), expected)
        self.assertEqual(result["retrieval"]["fact_coverage"], 0)

    def test_case_and_punctuation_are_not_semantic_fact_matches(self):
        """Only whitespace is normalized by the deterministic fact check."""
        expected = reference()
        expected["evidence_list"] = [{"url": "https://example.test/a", "fact": "the launch happened on Tuesday!"}]
        result = self.score(response([self.passage(0)]), expected)
        self.assertEqual(result["retrieval"]["fact_coverage"], 0)

    def test_integrity_counts_missing_unused_and_wrong_mappings_once(self):
        """Citation integrity is a per-question percentage over distinct markers."""
        passage = self.passage(0)
        wrong = deepcopy(passage["metadata"])
        wrong["location"]["end_char"] -= 1
        saved = response([passage], answer="Tuesday.[1][2][4] Again.[1]",
                         citations={"[1]": passage["metadata"], "[3]": passage["metadata"], "[4]": wrong})
        result = self.score(saved)["citation_integrity"]
        self.assertEqual((result["valid_citation_count"], result["citation_count"], result["rate"]), (1, 4, .25))
        checks = {item["marker"]: item for item in result["checks"]}
        self.assertIn("no citation entry", checks["[2]"]["reason"])
        self.assertIn("not used", checks["[3]"]["reason"])

    def test_document_count_uses_only_valid_used_citations_and_unique_article_urls(self):
        """Two cited passages or versions of one article still count as one document."""
        first, second = self.passage(0), self.passage(1)
        other_region = self.passage(0, "First fact.")
        revised = {"body": "An updated article.", "metadata": deepcopy(self.documents[0]["metadata"])}
        self.documents.append(revised)
        version = self.passage(2)
        forged = deepcopy(second["metadata"])
        forged["location"]["document_sha256"] = "not-an-original-source"
        saved = response([first, second, other_region, version],
                         answer="Tuesday.[1][2][3][4][5]",
                         citations={"[1]": first["metadata"], "[2]": other_region["metadata"],
                                    "[3]": version["metadata"], "[4]": forged,
                                    "[6]": second["metadata"]})
        original = deepcopy(saved)
        result = self.score(saved)["citation_integrity"]
        self.assertEqual(result["distinct_cited_document_count"], 1)
        self.assertEqual(result["valid_citation_count"], 3)
        self.assertEqual(saved, original)
        saved["answer"] = json.dumps({"answer": "Tuesday.[1][2]",
                                     "citations": {"[1]": first["metadata"], "[2]": second["metadata"]}})
        self.assertEqual(self.score(saved)["citation_integrity"]["distinct_cited_document_count"], 2)

    def test_document_count_separates_zero_unknown_and_abstention(self):
        """Missing citations measure zero; malformed answers stay unknown and nulls are separate."""
        no_citations = self.score(response([self.passage(0)], answer="Tuesday", citations={}))
        abstention = self.score(response([], answer=None), reference(null=True))
        invalid = response([])
        invalid["answer"] = "malformed JSON"
        malformed = self.score(invalid)
        self.assertEqual(no_citations["citation_integrity"]["distinct_cited_document_count"], 0)
        self.assertEqual(abstention["citation_integrity"]["distinct_cited_document_count"], 0)
        self.assertIsNone(malformed["citation_integrity"]["distinct_cited_document_count"])
        # Historical records remain unknown instead of becoming measured zeros.
        old = deepcopy(no_citations)
        old["citation_integrity"].pop("distinct_cited_document_count")
        group = scoring.summarize_scores([no_citations, abstention, malformed, old],
                                         [reference(), reference(null=True), reference(), reference()])["overall"]
        self.assertEqual(group["cited_documents"],
                         {"assessed_answer_count": 1, "mean": 0, "at_least_two_count": 0})

    def test_invalid_marker_or_metadata_is_citation_failure_not_answer_failure(self):
        """Malformed individual pointers do not invoke semantic citation judging."""
        for marker, value in (("[x]", self.passage(0)["metadata"]), ("[1]", "not metadata")):
            with self.subTest(marker=marker, value=value):
                result = self.score(response([self.passage(0)], answer="Tuesday." + marker, citations={marker: value}))
                self.assertTrue(result["answer_correct"])
                self.assertTrue(result["response_format_valid"])
                self.assertEqual(result["citation_integrity"]["rate"], 0)

    def test_unrelated_but_exact_citation_is_mechanically_valid(self):
        """Integrity checks the pointer, not whether its text proves the answer."""
        result = self.score(response([self.passage(0, "First fact.")]))
        self.assertEqual(result["citation_integrity"]["rate"], 1)
        self.assertTrue(result["answer_correct"])
        self.assertNotIn("citations", result)

    def test_substantive_answer_without_citations_gets_zero(self):
        """Missing all citations is a failure, not an inapplicable denominator."""
        result = self.score(response([self.passage(0)], answer="Tuesday", citations={}))
        self.assertTrue(result["answer_correct"])
        self.assertEqual(result["citation_integrity"]["rate"], 0)
        self.assertEqual(result["citation_integrity"]["citation_count"], 0)

    def test_null_reference_and_agent_abstention_need_no_judge(self):
        """Known abstention outcomes are deterministic and do not spend model calls."""
        correct = self.score(response([], answer=None), reference(null=True))
        self.assertTrue(correct["answer_correct"])
        self.assertIsNone(correct["retrieval"]["source_coverage"])
        self.assertIsNone(correct["retrieval"]["fact_coverage"])
        self.assertIsNone(correct["citation_integrity"]["rate"])
        incorrect = self.score(response([], answer="An unsupported answer"), reference(null=True))
        self.assertFalse(incorrect["answer_correct"])
        missing = self.score(response([], answer=None))
        self.assertFalse(missing["answer_correct"])
        self.judge.assert_not_called()

    def test_citations_on_an_abstention_are_unused_entries(self):
        """A correct null answer does not excuse invented or unused citations."""
        passage = self.passage(0)
        result = self.score(response([passage], answer=None, citations={"[1]": passage["metadata"]}), reference(null=True))
        self.assertTrue(result["answer_correct"])
        self.assertEqual(result["citation_integrity"]["rate"], 0)
        self.judge.assert_not_called()

    def test_invalid_output_preserves_retrieval_and_skips_the_judge(self):
        """Malformed/truncated output is a scored failure, without automatic repair."""
        for raw, status in (("not JSON", "completed"), ('{"answer":"Tuesday","citations":{}}', "truncated"),
                            ('{"answer":"Tuesday","citations":{},"extra":1}', "completed"),
                            ('{"answer":"Tuesday","citations":{"[1]":{"bad":NaN}}}', "completed")):
            with self.subTest(raw=raw, status=status):
                saved = response([self.passage(0)])
                saved.update(answer=raw, status=status)
                result = self.score(saved)
                self.assertEqual(result["status"], "invalid_response")
                self.assertEqual(result["input_tokens"], 999)
                self.assertFalse(result["answer_correct"])
                self.assertEqual(result["retrieval"]["source_coverage"], .5)
                self.assertEqual(result["inputs"]["agent_response"]["answer"], raw)
                self.assertIsNone(result["citation_integrity"]["rate"])
        self.judge.assert_not_called()

    def test_judge_error_leaves_answer_unknown_without_losing_deterministic_results(self):
        """A grading failure differs from an incorrect model answer."""
        self.judge.side_effect = scoring.JudgeError("invalid_json", {"raw_response": "broken judge JSON"})
        result = self.score(response([self.passage(0)]))
        self.assertEqual(result["status"], "judge_error")
        self.assertEqual(result["input_tokens"], 999)
        self.assertIsNone(result["answer_correct"])
        self.assertEqual(result["citation_integrity"]["rate"], 1)
        self.assertEqual(result["retrieval"]["fact_coverage"], .5)
        total = scoring.summarize_scores([result], [reference()])["overall"]
        self.assertIsNone(total["answer_accuracy"])
        self.assertEqual(total["judge_error_count"], 1)
        self.assertEqual(total["ungraded_question_count"], 1)

    def test_unexpected_judge_exception_does_not_leak_provider_text(self):
        """Preserve only a safe exception type when a library fails unexpectedly."""
        self.judge.side_effect = RuntimeError("PRIVATE-TOKEN-MUST-NOT-APPEAR")
        result = self.score(response([self.passage(0)]))
        self.assertNotIn("PRIVATE-TOKEN", json.dumps(result))
        self.assertEqual(result["status"], "judge_error")

    def test_missing_trace_mismatched_query_or_invalid_timing_is_a_measurement_error(self):
        """Broken instrumentation should stop the run rather than fabricate a model score."""
        for bad in ({}, {"context": []}, {"context": [{"role": "search", "results": "bad"}]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.score(bad)
        with self.assertRaises(ValueError):
            scoring.score_response("Different question", response([]), reference(), self.documents)
        for elapsed in (-1, float('nan'), True):
            with self.subTest(elapsed=elapsed), self.assertRaises(ValueError):
                self.score(response([], elapsed=elapsed))
        self.judge.assert_not_called()
        result = self.score(response([], answer=None, elapsed=None))
        self.assertIsNone(result["retrieval"]["retrieval_elapsed_seconds"])

    def test_summary_averages_question_rates_instead_of_pooling_citations_or_facts(self):
        """Different denominators must not make verbose answers dominate the summary."""
        first_ref = reference(query="First?")
        first_ref["evidence_list"] = first_ref["evidence_list"][:1]
        passage = self.passage(0)
        first = self.score(response([passage], elapsed=.1), first_ref)
        second_ref = reference(query="Second?")
        second = self.score(response([passage], answer="Tuesday.[1][2][4]",
                                     citations={"[1]": passage["metadata"], "[3]": passage["metadata"]}, elapsed=.3), second_ref)
        null_ref = reference(null=True)
        null = self.score(response([], answer=None, elapsed=.2), null_ref)
        summary = scoring.summarize_scores([first, second, null], [first_ref, second_ref, null_ref])
        total = summary["overall"]
        self.assertEqual(total["answer_accuracy"], 1)
        self.assertEqual(total["retrieval"]["source_coverage"], .75)
        self.assertEqual(total["retrieval"]["fact_coverage"], .75)
        self.assertAlmostEqual(total["retrieval"]["mean_retrieval_elapsed_seconds"], .2)
        self.assertEqual(total["citation_integrity"], {"assessed_question_count": 2, "rate": .625})
        self.assertEqual(total["retrieval"]["evidence_question_count"], 2)
        self.assertEqual(summary["by_question_type"]["null_query"]["answer_accuracy"], 1)
        partial = scoring.summarize_scores([first], [first_ref, second_ref])["overall"]
        self.assertIsNone(partial["answer_accuracy"])
        self.assertEqual(partial["ungraded_question_count"], 1)
        self.assertIsNone(scoring.summarize_scores([], [])['overall']['answer_accuracy'])

    def test_input_tokens_keep_unknown_and_zero_distinct_and_exclude_judge_usage(self):
        """Only the answering provider's reported count belongs in this measurement."""
        self.judge.return_value = {**judgement(), "input_tokens": 1000000}
        measured = self.score(response([self.passage(0)]))
        self.assertEqual(measured["input_tokens"], 999)
        zero = response([], answer=None)
        zero["stats"]["input_tokens"] = 0
        self.assertEqual(self.score(zero)["input_tokens"], 0)
        for explicit in (False, True):
            saved = response([], answer=None)
            if explicit:
                saved["stats"]["input_tokens"] = None
            else:
                saved["stats"].pop("input_tokens")
            self.assertIsNone(self.score(saved)["input_tokens"])

    def test_invalid_input_token_counts_fail_before_any_judge_request(self):
        """Broken usage instrumentation must not fabricate consumption or spend on grading."""
        for value in (True, False, -1, 1.5, float("nan"), float("inf"), "123", {}):
            with self.subTest(value=value):
                saved = response([self.passage(0)])
                saved["stats"]["input_tokens"] = value
                with self.assertRaisesRegex(ValueError, "input tokens"):
                    self.score(saved)
        self.judge.assert_not_called()

    def test_input_token_summary_uses_measured_questions_including_partial_and_old_runs(self):
        """Unknown, historical and pending records never dilute an actual usage average."""
        references = [reference(query=f"Question {i}", null=i == 2) for i in range(6)]
        scores = []
        for expected, value in zip(references, (0, 300, 900, None, None)):
            saved = response([], answer=None)
            saved["stats"]["input_tokens"] = value
            scores.append(self.score(saved, expected))
        # Historical scores remain readable without modifying their files.
        scores[-1].pop("input_tokens")
        summary = scoring.summarize_scores(scores, references)
        self.assertEqual(summary["overall"]["input_tokens"],
                         {"measured_question_count": 3, "mean": 400})
        self.assertEqual(summary["by_question_type"]["inference_query"]["input_tokens"],
                         {"measured_question_count": 2, "mean": 150})
        self.assertEqual(summary["by_question_type"]["null_query"]["input_tokens"],
                         {"measured_question_count": 1, "mean": 900})
        self.assertEqual(scoring.summarize_scores([], references)["overall"]["input_tokens"],
                         {"measured_question_count": 0, "mean": None})
        self.assertIsNone(summary["overall"]["answer_accuracy"])
        self.judge.assert_not_called()


if __name__ == "__main__":
    unittest.main()
