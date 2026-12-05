"""Exercise the judge boundary using simulated replies and no model credits."""

from copy import deepcopy
import importlib
import json
import unittest
from unittest.mock import patch

from llm_provider import LLMError, LLMResponse

judge = importlib.import_module("benchmarking-engine.MultihopRAG_50.judge")


def judgement() -> dict:
    """Provide a valid one-claim judgement that tests can alter deliberately."""
    return {"answer_correct": True, "answer_reason": "The entity matches the reference.",
            "citation_integrity_valid": True, "citation_integrity_reason": "The metadata matches.",
            "claims": [{"claim": "Mira led the launch.",
                        "citations": [{"marker": "[1]", "supports_claim": True}],
                        "supported_by_citations": True, "reason": "The supplied passage says so."}]}


def provider_reply(value: object, *, status: str = "completed") -> LLMResponse:
    """Return a normalized common-provider reply without making a request."""
    text = value if isinstance(value, str) else json.dumps(value)
    return LLMResponse(text=text, provider="openai", requested_model="judge-model",
                       model="judge-version", input_tokens=100, output_tokens=50,
                       status=status, finish_reason="stop" if status == "completed" else "length",
                       response_id="judge-response", elapsed_seconds=0.1)


class JudgeTests(unittest.TestCase):
    """Verify evaluation inputs, schema checks, and safe one-call failures."""

    def setUp(self):
        """Build arbitrary nested source metadata and an exact original model request."""
        self.metadata = {"custom": {"locations": [None, {"page": 3}]}, "owner": None}
        self.context = [{"role": "user", "content": "Who led the launch?"},
                        {"role": "search", "results": [
                            {"text": "Mira led the launch.", "metadata": self.metadata}]}]
        self.agent = {
            "messages": [{"role": "system", "content": "ORIGINAL-AGENT-INSTRUCTIONS"},
                         {"role": "user", "content": json.dumps(self.context)}],
            "answer": json.dumps({"answer": "Mira.[1]", "citations": {"[1]": self.metadata}}),
        }
        self.reference = {"query": "Who led the launch?", "answer": "Mira",
                          "question_type": "inference_query",
                          "evidence_list": [{"fact": "REFERENCE-ONLY-FACT", "url": "reference-url"}]}

    def test_judge_quotes_exact_agent_prompt_reply_and_complete_reference(self):
        """Original system roles and arbitrary metadata stay data, separate from the rubric."""
        original = deepcopy(self.agent)
        with patch("llm_provider.call_llm", return_value=provider_reply(judgement())) as model:
            result = judge.judge_response(self.agent, self.reference)
        model.assert_called_once()
        messages = model.call_args.args[0]
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], judge.JUDGE_PROMPT)
        self.assertNotIn("ORIGINAL-AGENT-INSTRUCTIONS", messages[0]["content"])
        data = json.loads(messages[1]["content"])
        self.assertEqual(data, {"agent_prompt": original["messages"],
                                "agent_response": original["answer"], "reference": self.reference})
        supplied = json.loads(data["agent_prompt"][1]["content"])[1]["results"][0]
        self.assertEqual(supplied["metadata"], self.metadata)
        self.assertEqual(self.agent, original)
        self.assertEqual(result["messages"], messages)
        self.assertEqual(result["result"], judgement())
        self.assertEqual(json.loads(result["raw_response"]), judgement())
        self.assertEqual((result["provider"], result["requested_model"], result["model"],
                          result["response_id"]),
                         ("openai", "judge-model", "judge-version", "judge-response"))

    def test_correctness_and_support_can_disagree(self):
        """A reference-matching conclusion does not automatically earn grounding credit."""
        value = judgement()
        value["claims"][0]["citations"][0]["supports_claim"] = False
        value["claims"][0]["supported_by_citations"] = False
        with patch("llm_provider.call_llm", return_value=provider_reply(value)):
            result = judge.judge_response(self.agent, self.reference)["result"]
        self.assertTrue(result["answer_correct"])
        self.assertFalse(result["claims"][0]["supported_by_citations"])

    def test_null_answer_has_no_fabricated_claims_or_support(self):
        """An abstention can be correct without requiring a factual claim or citation."""
        self.agent["answer"] = json.dumps({"answer": None, "citations": {}})
        self.reference.update(answer="Insufficient information.", question_type="null_query", evidence_list=[])
        value = judgement()
        value["claims"] = []
        with patch("llm_provider.call_llm", return_value=provider_reply(value)):
            self.assertEqual(judge.judge_response(self.agent, self.reference)["result"]["claims"], [])

    def test_invalid_or_truncated_judgements_are_retained_and_rejected_without_retry(self):
        """Malformed decisions cannot silently become a score or spend another request."""
        wrong_boolean = judgement()
        wrong_boolean["answer_correct"] = "true"
        duplicate_marker = judgement()
        duplicate_marker["claims"][0]["citations"] *= 2
        invented_marker = judgement()
        invented_marker["claims"][0]["citations"][0]["marker"] = "[2]"
        unsupported_joint = judgement()
        unsupported_joint["claims"][0]["citations"] = []
        extra_field = judgement()
        extra_field["unrequested"] = True
        missing_reason = judgement()
        missing_reason["claims"][0]["reason"] = "   "
        for value, status in [("not JSON", "completed"), (wrong_boolean, "completed"),
                              (duplicate_marker, "completed"), (invented_marker, "completed"),
                              (unsupported_joint, "completed"), (extra_field, "completed"),
                              (missing_reason, "completed"), (judgement(), "truncated")]:
            with self.subTest(value=value, status=status):
                reply = provider_reply(value, status=status)
                with patch("llm_provider.call_llm", return_value=reply) as model:
                    with self.assertRaises(judge.JudgeError) as caught:
                        judge.judge_response(self.agent, self.reference)
                model.assert_called_once()
                record = caught.exception.record
                self.assertEqual(record["raw_response"], reply.text)
                self.assertEqual(record["model"], "judge-version")
                self.assertEqual(record["messages"][0]["content"], judge.JUDGE_PROMPT)
                self.assertIn(record["error"]["code"],
                              {"invalid_judge_response", "truncated_judge_response"})

    def test_provider_failure_keeps_safe_diagnostics_without_exception_text(self):
        """Save known error fields or the error type, never a provider's raw error body."""
        for error in (LLMError("http_error", stage="inference", http_status=401),
                      RuntimeError("PRIVATE-PROVIDER-ERROR")):
            with self.subTest(error=type(error).__name__):
                with patch("llm_provider.call_llm", side_effect=error) as model:
                    with self.assertRaises(judge.JudgeError) as caught:
                        judge.judge_response(self.agent, self.reference)
                model.assert_called_once()
                record = caught.exception.record
                self.assertIsNone(record["raw_response"])
                self.assertNotIn("PRIVATE-PROVIDER-ERROR", str(caught.exception) + json.dumps(record))
                if isinstance(error, LLMError):
                    self.assertEqual(record["error"], {"code": "http_error", "stage": "inference",
                                                       "http_status": 401})
                else:
                    self.assertEqual(record["error"]["error_type"], "RuntimeError")


if __name__ == "__main__":
    unittest.main()
