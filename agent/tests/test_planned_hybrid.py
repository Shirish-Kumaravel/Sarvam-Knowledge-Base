"""Check planned parallel retrieval without network calls or real model weights.

Planner tests validate quoted question/source spans and safe one-call fallback.
Retrieval tests retain real temporary source and search stores while replacing
the encoder with small deterministic vectors. No benchmark references are used.
"""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent import create_instance
from agent.answering.retrieval import (
    bm25_capped_128, dense_qwen, hybrid_bm25_mlateon,
    late_interaction_mlateon, planned_hybrid as method,
)
from agent.answering.retrieval.planned_hybrid import planning, search
from agent.instances.storage import document_hash
from agent.tests.test_late_interaction_mlateon import FakeEncoder
from llm_provider import LLMError, LLMResponse


QUESTION = "Does News A report a bonus and does News B report a bonus?"
PUBLISHERS = ["News A", "News B"]


def valid_requirements():
    """Represent two independently required source accounts of the same subject."""
    return [{"question_span": f"News {letter} report a bonus", "search_query": "bonus",
             "source": f"News {letter}", "source_span": f"News {letter}"}
            for letter in ("A", "B")]


def planner_reply(text: str, *, status="completed") -> LLMResponse:
    """Supply the normalized shared-provider reply without contacting Cisco."""
    return LLMResponse(
        text=text, provider="cisco", requested_model="test-model", model="test-snapshot",
        input_tokens=100, output_tokens=40, status=status,
        finish_reason="stop" if status == "completed" else "length", response_id="test-plan",
        elapsed_seconds=.05,
    )


class QuestionPlanningTests(unittest.TestCase):
    """Check the question-only planning boundary and deterministic output validation."""

    def test_valid_plan_keeps_independent_source_requirements_and_verbatim_spans(self):
        """Identical evidence topics from different named publishers remain separate needs."""
        expected = valid_requirements()
        self.assertEqual(planning.parse_plan(json.dumps({"requirements": expected}), QUESTION, PUBLISHERS),
                         expected)
        unscoped = {"question_span": QUESTION, "search_query": "bonus reports",
                    "source": None, "source_span": None}
        self.assertEqual(planning.parse_plan(json.dumps({"requirements": [unscoped]}), QUESTION, PUBLISHERS),
                         [unscoped])

    def test_unknown_publishers_unquoted_spans_extra_fields_and_excess_needs_are_rejected(self):
        """Invalid plans cannot quietly turn into an invented publisher filter."""
        cases = []
        for changes in ({"source": "Invented Publisher"}, {"source_span": "Invented mention"},
                        {"question_span": "A claim absent from the question"},
                        {"source": None, "source_span": "News A"}, {"extra": "not allowed"}):
            requirements = valid_requirements()
            requirements[0].update(changes)
            cases.append({"requirements": requirements})
        cases.extend([{"requirements": []}, {"requirements": valid_requirements() * 4},
                      {"requirements": valid_requirements(), "answer": "not allowed"}])
        for payload in cases:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                planning.parse_plan(json.dumps(payload), QUESTION, PUBLISHERS)

    def test_planner_makes_one_request_containing_question_and_publisher_names_only(self):
        """The planner receives no source bodies, retrieved text, answers or evidence labels."""
        raw = json.dumps({"requirements": valid_requirements()})
        with patch("llm_provider.call_llm", return_value=planner_reply(raw)) as provider:
            result = planning.plan_question(QUESTION, PUBLISHERS)
        provider.assert_called_once()
        messages = provider.call_args.args[0]
        payload = json.loads(messages[1]["content"])
        self.assertEqual(len(payload), 2)
        self.assertIn(QUESTION, payload.values())
        self.assertIn(PUBLISHERS, payload.values())
        self.assertEqual(result["requirements"], valid_requirements())
        self.assertIsNone(result["fallback_reason"])
        self.assertEqual(result["planning"]["messages"], messages)
        self.assertEqual(result["planning"]["raw_response"], raw)
        self.assertEqual(result["planning"]["stats"]["model_calls"], 1)

    def test_invalid_truncated_and_provider_error_responses_fall_back_without_retry(self):
        """A failed question plan never triggers a second generation attempt."""
        cases = [(planner_reply("not JSON"), "invalid_plan"),
                 (planner_reply('{"requirements":[', status="truncated"), "planner_incomplete"),
                 (LLMError("http_error", http_status=429), "planner_error")]
        for reply, expected in cases:
            with self.subTest(expected=expected):
                options = {"side_effect": reply} if isinstance(reply, Exception) else {"return_value": reply}
                with patch("llm_provider.call_llm", **options) as provider:
                    result = planning.plan_question(QUESTION, PUBLISHERS)
                provider.assert_called_once()
                self.assertEqual(result["requirements"], [])
                self.assertEqual(result["fallback_reason"], expected)
                self.assertEqual(result["planning"]["stats"]["model_calls"], 1)


class ParallelQueueTests(unittest.TestCase):
    """Check bounded allocation independently of models and search scoring."""

    def test_original_queue_starts_and_each_requirement_then_gets_a_turn(self):
        """One source's repeated passages cannot collapse another source's requirement."""
        a, repeated, extra, b = ("a", 0, 5), ("a", 5, 10), ("a", 10, 15), ("b", 0, 5)
        result = search.select_rows([[a, repeated], [a, extra], [b]], top_k=4)
        self.assertEqual(result, [a, extra, b, repeated])

    def test_original_only_keeps_saved_order_and_sixteen_six_limits(self):
        """An absent usable plan retains the original selection policy exactly."""
        crowded = [("crowded", i * 10, i * 10 + 5) for i in range(20)]
        others = [(f"other-{i:02}", 0, 5) for i in range(12)]
        result = search.select_rows([crowded + others, [], []])
        self.assertEqual(result, crowded[:6] + others[:10])
        self.assertEqual(len(result), 16)
        self.assertEqual(max(Counter(row[0] for row in result).values()), 6)


class PlannedRetrievalTests(unittest.TestCase):
    """Keep source/baseline indexes real and isolate all network/GPU boundaries."""

    def setUp(self):
        """Create an isolated instance, a fake local encoder and a valid default planner."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        replacement = patch.object(late_interaction_mlateon, "_get_encoder", return_value=self.encoder)
        replacement.start()
        self.addCleanup(replacement.stop)
        blocked = patch.object(dense_qwen, "_get_encoder", side_effect=AssertionError("Unexpected Qwen model"))
        blocked.start()
        self.addCleanup(blocked.stop)
        provider = patch("llm_provider.call_llm",
                         return_value=planner_reply(json.dumps({"requirements": valid_requirements()})))
        self.provider = provider.start()
        self.addCleanup(provider.stop)
        late_interaction_mlateon._load_index.cache_clear()
        self.addCleanup(late_interaction_mlateon._load_index.cache_clear)
        hybrid_bm25_mlateon._check_alignment.cache_clear()
        self.addCleanup(hybrid_bm25_mlateon._check_alignment.cache_clear)
        search._load_catalogue.cache_clear()
        self.addCleanup(search._load_catalogue.cache_clear)

    def _prepare(self, documents):
        """Build tiny pre-existing baseline files with deterministic vectors only."""
        self.agent.ingest(documents)
        bm25_capped_128.prepare(self.agent.path)
        late_interaction_mlateon.prepare(self.agent.path)
        return method.prepare(self.agent.path)

    def _snapshot(self):
        """Detect writes to source storage and either existing component representation."""
        paths = [self.agent.path / "source.sqlite3"]
        paths += [p for name in ("bm25_capped_128", "late_interaction_mlateon")
                  for p in (self.agent.path / "retrieval" / name).rglob("*") if p.is_file()]
        return {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}

    def _assert_original_passages(self, passages, documents):
        """Verify original arbitrary metadata, Unicode text, hashes and exact source ranges."""
        originals = {document["metadata"]["url"]: document for document in documents}
        for passage in passages:
            metadata = passage["metadata"]["source"]
            document = originals[metadata["url"]]
            location = passage["metadata"]["location"]
            self.assertEqual(metadata, document["metadata"])
            self.assertEqual(passage["text"], document["body"][location["start_char"]:location["end_char"]])
            self.assertEqual(location["document_sha256"], document_hash(document["body"], metadata))

    def test_identical_facts_from_distinct_publishers_remain_independent_original_evidence(self):
        """Source binding adds both reports even though their bodies say the same thing."""
        documents = [{"body": "The bonus is confirmed. Café தமிழ்.",
                      "metadata": {"url": f"source-{letter}", "source": f"News {letter}",
                                   "nested": {"values": [None, 7]}}} for letter in ("A", "B")]
        prepared = self._prepare(documents)
        self.assertEqual(prepared["method"], "planned_hybrid")
        self.provider.assert_not_called()
        before = self._snapshot()
        passage_calls = deepcopy(self.encoder.passage_calls)
        passages = method.retrieve(QUESTION, self.agent.path)
        self.assertEqual({p["metadata"]["source"]["source"] for p in passages}, set(PUBLISHERS))
        self.assertEqual(len(passages), 2)
        self.provider.assert_called_once()
        self._assert_original_passages(passages, documents)
        self.assertEqual(self._snapshot(), before)
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        payload = json.loads(self.provider.call_args.args[0][1]["content"])
        self.assertEqual(len(payload), 2)
        self.assertNotIn("Café", json.dumps(payload, ensure_ascii=False))

    def test_bad_plan_truncation_and_provider_error_use_original_queue_exactly(self):
        """Planner failures add no extra searches or changes to the saved hybrid order."""
        documents = [{"body": "comet " * 300, "metadata": {"url": "a", "source": "News A"}},
                     {"body": "stone", "metadata": {"url": "b", "source": "News B"}}]
        self._prepare(documents)
        expected = hybrid_bm25_mlateon.retrieve(QUESTION, self.agent.path)
        for reply in (planner_reply("invalid JSON"), planner_reply("{}", status="truncated"),
                      LLMError("http_error", http_status=429)):
            with self.subTest(reply_type=type(reply).__name__):
                self.provider.reset_mock()
                self.encoder.query_calls.clear()
                self.provider.side_effect = reply if isinstance(reply, Exception) else None
                if not isinstance(reply, Exception):
                    self.provider.return_value = reply
                with patch.object(search, "rank_requirement", side_effect=AssertionError("Unexpected planned search")):
                    actual = method.retrieve(QUESTION, self.agent.path)
                self.assertEqual(actual, expected)
                self.provider.assert_called_once()
                self.assertEqual(self.encoder.query_calls, [QUESTION])

    def test_both_search_branches_apply_publisher_scope_before_their_top_hundred_limit(self):
        """A required source below one hundred distractors remains searchable in both routes."""
        documents = [{"body": "comet " * 128,
                      "metadata": {"url": f"distractor-{i}", "source": "Other News"}}
                     for i in range(101)]
        documents.append({"body": "comet " * 128,
                          "metadata": {"url": "required", "source": "Required News"}})
        self._prepare(documents)
        metadata = search.catalogue(self.agent.path)
        allowed = {docid for docid, fields in metadata["documents"].items()
                   if fields["url"] == "required"}
        self.assertEqual(len(allowed), 1)
        # Identical body vectors/scores put the last-ingested source beyond
        # both global top-100 lists. Post-filtering those lists would lose it.
        self.assertTrue(all(row[0] not in allowed for row in
                            hybrid_bm25_mlateon._rank_bm25("comet", self.agent.path)))
        self.assertTrue(all(row[0] not in allowed for row in
                            hybrid_bm25_mlateon._rank_mlateon("comet", self.agent.path)))
        for ranker in (search._rank_word, search._rank_semantic):
            scoped = ranker("comet", self.agent.path, allowed)
            self.assertTrue(scoped)
            self.assertEqual({row[0] for row in scoped}, allowed)
        requirement = {"question_span": "Required News comet", "search_query": "comet",
                       "source": "Required News", "source_span": "Required News"}
        scoped = search.rank_requirement(requirement, self.agent.path, metadata)
        self.assertEqual({row[0] for row in scoped}, allowed)
        self.provider.assert_not_called()

    def test_source_catalogue_drives_exact_scopes_and_null_does_not_infer_a_filter(self):
        """Unknown publishers fail explicitly; a null source searches the full collection."""
        documents = [{"body": "comet report", "metadata": {"url": "a", "source": "News A"}},
                     {"body": "comet report", "metadata": {"url": "b", "source": "News B"}},
                     {"body": "comet report", "metadata": {"url": "unknown", "source": None}}]
        self._prepare(documents)
        metadata = search.catalogue(self.agent.path)
        self.assertEqual(metadata["publishers"], PUBLISHERS)
        self.assertEqual(len(metadata["documents"]), 3)
        requirement = {"question_span": "comet report", "search_query": "comet",
                       "source": None, "source_span": None}
        self.assertEqual(search.rank_requirement(requirement, self.agent.path, metadata),
                         search.rank_original("comet", self.agent.path))
        for source in ("Invented Publisher", "news a"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                search.rank_requirement({**requirement, "source": source}, self.agent.path, metadata)
        self.provider.assert_not_called()

    def test_invalid_question_stops_before_planner_or_encoder(self):
        """Bad input cannot spend a planning request or start a search."""
        self.assertEqual(method.retrieve(" \n ", self.agent.path), [])
        for question in (None, 42, ["question"]):
            with self.subTest(question=question), self.assertRaises(ValueError):
                method.retrieve(question, self.agent.path)
        self.provider.assert_not_called()
        self.assertEqual(self.encoder.query_calls, [])


if __name__ == "__main__":
    unittest.main()
