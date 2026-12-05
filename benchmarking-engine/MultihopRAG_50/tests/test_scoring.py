"""Exercise deterministic retrieval scoring and semantic-score bookkeeping offline.

The judge boundary is replaced; tests cannot contact a provider. Small source
articles make passage boundaries and intentionally missing evidence explicit.
"""

import copy
import importlib
import json
import unittest
from unittest.mock import patch

scoring = importlib.import_module("benchmarking-engine.MultihopRAG_50.scoring")


def reference(*, kind: str = "inference_query", evidence: list | None = None) -> dict:
    """Build a reference with two independent sources, unless evidence is supplied."""
    if evidence is None:
        evidence = [{"url": "https://example.com/a", "fact": "The launch happened on Tuesday."},
                    {"url": "https://example.com/b", "fact": "The update confirmed Tuesday."}]
    return {"query": "When was the launch?", "answer": "Tuesday", "question_type": kind,
            "evidence_list": evidence}


def response(passages: list | None = None, *, answer="Tuesday.[1]", citations=None) -> dict:
    """Provide the same saved question/search context and raw reply as the public API."""
    return {
        "answer": json.dumps({"answer": answer, "citations": citations or {}}),
        "status": "completed",
        "context": [{"role": "user", "content": "When was the launch?"},
                    {"role": "search", "results": passages or []}],
        "stats": {"retrieval_elapsed_seconds": 0.125},
    }


def judgement(*, correct: bool = True, claims: list | None = None) -> dict:
    """Return a judge record with explicit semantics and no provider dependencies."""
    if claims is None:
        claims = [{"claim": "The launch happened on Tuesday.",
                   "citations": [{"marker": "[1]", "supports_claim": True}],
                   "supported_by_citations": True, "reason": "The cited passage says so."}]
    result = {"answer_correct": correct, "answer_reason": "Compared with the reference.",
              "citation_integrity_valid": True, "citation_integrity_reason": "Metadata matches.",
              "claims": claims}
    return {"result": result, "messages": [], "raw_response": json.dumps(result),
            "provider": "fixture", "requested_model": "fixture-model", "model": "fixture-model",
            "response_id": "fixture-response"}


class ScoringTests(unittest.TestCase):
    """Keep retrieval, correctness, support, and missing measurements distinct."""

    def setUp(self):
        """Create short source articles and replace the judge function for every test."""
        self.documents = [
            {"body": "The launch happened on Tuesday. The room was blue.",
             "metadata": {"url": "https://example.com/a"}},
            {"body": "The update confirmed Tuesday. Other news followed.",
             "metadata": {"url": "https://example.com/b"}},
        ]
        judge = patch.object(scoring, "judge_response", return_value=judgement())
        self.judge = judge.start()
        self.addCleanup(judge.stop)

    def score(self, agent_response, expected=None):
        """Use the public scoring function with the same query and reference record."""
        expected = reference() if expected is None else expected
        return scoring.score_response(expected["query"], agent_response, expected, self.documents)

    def test_source_coverage_does_not_mistake_the_wrong_paragraph_for_evidence(self):
        """Both source URLs can be found while only one labelled fact is supplied."""
        passages = [{"text": "The room was blue.", "metadata": self.documents[0]["metadata"]},
                    {"text": "The update confirmed Tuesday.", "metadata": self.documents[1]["metadata"]}]
        result = self.score(response(passages))
        metrics = result["retrieval"]
        self.assertEqual((metrics["expected_source_count"], metrics["retrieved_expected_source_count"]), (2, 2))
        self.assertEqual(metrics["source_coverage"], 1.0)
        self.assertEqual(metrics["evidence_text_coverage"], 0.5)
        self.assertFalse(metrics["all_labelled_facts_retrieved"])
        self.assertEqual(metrics["retrieval_elapsed_seconds"], 0.125)
        self.judge.assert_called_once()

    def test_exact_fact_from_another_source_does_not_match_the_labelled_article(self):
        """Identical wording under a different URL is not the labelled-source evidence."""
        result = self.score(response([{"text": self.documents[0]["body"],
                                       "metadata": {"url": "https://example.com/wrong"}}]))
        self.assertEqual(result["retrieval"]["source_coverage"], 0)
        self.assertEqual(result["retrieval"]["evidence_text_coverage"], 0)

    def test_duplicate_passages_and_labels_do_not_inflate_coverage(self):
        """Coverage denominators count unique sources and unique source/fact pairs."""
        expected = reference(evidence=[reference()["evidence_list"][0]] * 2)
        passage = {"text": "The launch happened\n on Tuesday.", "metadata": self.documents[0]["metadata"]}
        result = self.score(response([passage, passage]), expected)
        self.assertEqual(result["retrieval"]["expected_source_count"], 1)
        self.assertEqual(result["retrieval"]["expected_fact_count"], 1)
        self.assertEqual(result["retrieval"]["evidence_text_coverage"], 1)
        self.assertTrue(result["retrieval"]["all_labelled_facts_retrieved"])

    def test_split_fact_is_found_using_original_positions_even_in_reverse_search_order(self):
        """Two touching passage spans recover the fact without relying on search order."""
        expected = reference(evidence=[reference()["evidence_list"][0]])
        passages = [{"text": "on Tuesday.", "metadata": self.documents[0]["metadata"]},
                    {"text": "The launch happened", "metadata": self.documents[0]["metadata"]}]
        result = self.score(response(passages), expected)
        self.assertEqual(result["retrieval"]["evidence_text_coverage"], 1)

    def test_nonadjacent_passages_are_not_concatenated_into_false_evidence(self):
        """Search-order concatenation would invent a sentence across missing source words."""
        self.documents[0]["body"] = ("The launch happened on Tuesday. Later, the report said: "
                                     "The launch happened with delays on Tuesday.")
        passages = [{"text": "Later, the report said: The launch happened", "metadata": self.documents[0]["metadata"]},
                    {"text": "on Tuesday.", "metadata": self.documents[0]["metadata"]}]
        expected = reference(evidence=[reference()["evidence_list"][0]])
        self.assertEqual(self.score(response(passages), expected)["retrieval"]["evidence_text_coverage"], 0)

    def test_null_questions_have_undefined_retrieval_and_support_rates(self):
        """An abstention is judged once without receiving perfect empty-set retrieval scores."""
        expected = reference(kind="null_query", evidence=[])
        self.judge.return_value = judgement(claims=[])
        result = self.score(response(answer=None), expected)
        self.assertIsNone(result["retrieval"]["source_coverage"])
        self.assertIsNone(result["retrieval"]["evidence_text_coverage"])
        self.assertIsNone(result["retrieval"]["all_labelled_facts_retrieved"])
        self.assertIsNone(result["citations"]["support_rate"])
        self.assertIsNone(result["citations"]["supported_claim_coverage"])
        self.assertTrue(result["abstained"])
        self.judge.assert_called_once()

    def test_citation_rates_distinguish_individual_support_from_joint_claim_coverage(self):
        """A useful cited premise may still leave an entire multi-source claim unsupported."""
        self.judge.return_value = judgement(claims=[
            {"claim": "A compound conclusion.",
             "citations": [{"marker": "[1]", "supports_claim": True},
                           {"marker": "[2]", "supports_claim": False}],
             "supported_by_citations": False, "reason": "A second premise is missing."},
            {"claim": "An uncited assertion.", "citations": [],
             "supported_by_citations": False, "reason": "No citation."},
        ])
        result = self.score(response())
        self.assertTrue(result["answer_correct"])
        self.assertEqual(result["citations"]["support_rate"], 0.5)
        self.assertEqual(result["citations"]["supported_claim_coverage"], 0)

    def test_invalid_agent_output_preserves_retrieval_but_skips_the_judge(self):
        """Malformed, wrong-shaped, non-JSON, and truncated replies are explicit failures."""
        for text, status in (("Not JSON", "completed"), ('{"answer":"Tuesday"}', "completed"),
                             ('{"answer":null,"citations":{}}', "truncated"),
                             ('{"answer":null,"citations":{"[1]":{"x":NaN}}}', "completed")):
            with self.subTest(text=text, status=status):
                actual = response()
                actual.update(answer=text, status=status)
                result = self.score(actual)
                self.assertEqual(result["status"], "invalid_response")
                self.assertFalse(result["answer_correct"])
                self.assertEqual(result["retrieval"]["evidence_text_coverage"], 0)
                self.assertEqual(result["retrieval"]["retrieval_elapsed_seconds"], 0.125)
        self.judge.assert_not_called()

    def test_judge_failure_is_ungraded_and_preserves_safe_diagnostics(self):
        """A failed evaluator must not erase deterministic results or become a wrong answer."""
        record = {"messages": [{"role": "user", "content": "Saved judgement input"}],
                  "raw_response": "{", "error": {"code": "invalid_judge_response"}}
        self.judge.side_effect = scoring.JudgeError("invalid_judge_response", record)
        result = self.score(response())
        self.assertEqual(result["status"], "judge_error")
        self.assertIsNone(result["answer_correct"])
        self.assertEqual(result["judge"]["messages"], record["messages"])
        self.assertEqual(result["judge"]["raw_response"], "{")
        self.assertEqual(result["retrieval"]["source_coverage"], 0)
        self.assertEqual(self.judge.call_count, 1)

    def test_bad_measurement_inputs_are_not_silently_scored_as_empty_retrieval(self):
        """Missing traces, malformed traces, invalid timing, and mismatched pairs are errors."""
        for context in (None, [], [{"role": "search", "results": None}],
                        [{"role": "search", "results": [{"text": "missing metadata"}]}]):
            with self.subTest(context=context), self.assertRaises(ValueError):
                actual = response()
                actual["context"] = context
                self.score(actual)
        for elapsed in (-1, float("nan"), float("inf"), True):
            with self.subTest(elapsed=elapsed), self.assertRaises(ValueError):
                actual = response()
                actual["stats"]["retrieval_elapsed_seconds"] = elapsed
                self.score(actual)
        with self.assertRaises(ValueError):
            scoring.score_response("Different question", response(), reference(), self.documents)
        self.judge.assert_not_called()

    def test_summary_keeps_all_denominators_and_excludes_undefined_metrics(self):
        """Null cases do not inflate retrieval, and missing grading does not disappear."""
        expected = [reference(), reference(kind="null_query", evidence=[])]
        missing = scoring.summarize_scores([], expected)
        self.assertEqual(missing["overall"]["ungraded_question_count"], 2)
        self.assertIsNone(missing["overall"]["answer_accuracy"])
        self.assertEqual(set(missing["by_question_type"]), {"inference_query", "null_query"})

        answer_score = self.score(response())
        self.judge.return_value = judgement(claims=[])
        null_score = self.score(response(answer=None), expected[1])
        summary = scoring.summarize_scores([answer_score, null_score], expected)["overall"]
        self.assertEqual(summary["answer_accuracy"], 1)
        self.assertEqual(summary["retrieval"]["evidence_question_count"], 1)
        self.assertEqual(summary["retrieval"]["source_coverage"], 0)
        self.assertEqual(summary["retrieval"]["mean_retrieval_elapsed_seconds"], 0.125)
        self.assertEqual(summary["correct_abstention_rate"], 1)
        self.assertEqual(summary["unnecessary_abstention_rate"], 0)
        self.assertEqual(summary["citations"]["support_question_count"], 1)

        ungraded = copy.deepcopy(answer_score)
        ungraded.update(status="judge_error", answer_correct=None, citations=None)
        partial = scoring.summarize_scores([ungraded, null_score], expected)["overall"]
        self.assertEqual(partial["ungraded_question_count"], 1)
        self.assertEqual(partial["judge_error_count"], 1)
        self.assertIsNone(partial["answer_accuracy"])
        self.assertEqual(partial["retrieval"]["evidence_question_count"], 1)

    def test_invalid_json_counts_as_citation_integrity_failure_without_inventing_claim_metrics(self):
        """Malformed replies cannot disappear from integrity rates or look fully supported."""
        valid = self.score(response())
        malformed = response()
        malformed["answer"] = "Not JSON"
        invalid = self.score(malformed)
        summary = scoring.summarize_scores([valid, invalid], [reference(), reference()])["overall"]
        self.assertEqual(summary["answer_accuracy"], 0.5)
        self.assertEqual(summary["citations"]["integrity_valid_rate"], 0.5)
        self.assertEqual(summary["citations"]["integrity_question_count"], 2)
        self.assertEqual(summary["citations"]["judged_question_count"], 1)
        self.assertEqual(summary["citations"]["support_question_count"], 1)
        self.assertIsNone(invalid["citations"]["support_rate"])
        self.assertIsNone(invalid["citations"]["supported_claim_coverage"])


if __name__ == "__main__":
    unittest.main()
