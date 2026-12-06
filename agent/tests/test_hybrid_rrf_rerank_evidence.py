"""Check the evidence-instruction-only experiment without learned model calls.

Earlier tests cover index reuse, finite scores and final selection. These focused
checks protect this variant's single policy change and its question/passage inputs.
"""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent.answering.retrieval import hybrid_rrf_rerank as base
from agent.answering.retrieval import hybrid_rrf_rerank_100 as previous
from agent.answering.retrieval import hybrid_rrf_rerank_evidence as evidence
from agent.answering.retrieval.hybrid_rrf_rerank.reranker import DEFAULT_INSTRUCTION
from agent.answering.retrieval.passages import make_passage


class EvidenceInstructionTests(unittest.TestCase):
    """Keep custom relevance instructions local to the new retrieval method."""

    def test_only_instruction_differs_from_the_hundred_candidate_method(self):
        """Candidate budget, numerical settings and source representation remain fixed."""
        expected = deepcopy(previous.SETTINGS)
        expected["reranker_instruction"] = evidence.EVIDENCE_INSTRUCTION
        self.assertEqual(evidence.SETTINGS, expected)
        self.assertNotEqual(evidence.EVIDENCE_INSTRUCTION, DEFAULT_INSTRUCTION)
        self.assertEqual(previous.SETTINGS["reranker_instruction"], DEFAULT_INSTRUCTION)
        self.assertEqual(base.SETTINGS["reranker_instruction"], DEFAULT_INSTRUCTION)
        self.assertIsNot(evidence.SETTINGS["weights"], previous.SETTINGS["weights"])

    def test_preparation_records_new_identity_without_relabelling_the_previous_method(self):
        """Preparation changes only the copied method identity/settings and own timer."""
        record = {"method": "hybrid_rrf_rerank_100", "settings": deepcopy(previous.SETTINGS),
                  "reused": True, "passage_count": 11168,
                  "reranker": {"model": "fake", "default_instruction": DEFAULT_INSTRUCTION}}
        before = deepcopy(record)
        path = Path("unused-instance")
        with patch.object(previous, "prepare", return_value=record) as preparation:
            prepared = evidence.prepare(path)
        preparation.assert_called_once_with(path)
        self.assertEqual(prepared["method"], "hybrid_rrf_rerank_evidence")
        self.assertEqual(prepared["settings"], evidence.SETTINGS)
        self.assertEqual(prepared["reranker"], before["reranker"])
        self.assertTrue(prepared["reused"])
        prepared["settings"]["weights"]["bm25"] = 99
        prepared["reranker"]["default_instruction"] = "changed"
        self.assertEqual(record, before)
        self.assertEqual(previous.SETTINGS["weights"]["bm25"], 2.0)
        self.assertEqual(evidence.SETTINGS["weights"]["bm25"], 2.0)

    def test_retrieval_passes_custom_instruction_and_the_complete_original_question(self):
        """The new instruction must not rewrite questions, prepend metadata or mutate shared prompts."""
        question = "Did Publisher A report Condition X before Publisher B reported Condition Y?"
        candidates = [make_passage(f"unchanged body {i}",
                                   {"url": str(i), "publisher": "metadata-only-marker"},
                                   0, len(f"unchanged body {i}")) for i in range(100)]
        before = deepcopy(candidates)
        values = np.arange(100, dtype=np.float32)
        prompts = {"query": DEFAULT_INSTRUCTION}
        scorer = SimpleNamespace(model=SimpleNamespace(prompts=prompts))

        def score(full_question, texts, *, instruction):
            """Observe prompt state during scoring, not merely after retrieval finishes."""
            self.assertEqual(full_question, question)
            self.assertEqual(texts, [p["text"] for p in candidates])
            self.assertEqual(instruction, evidence.EVIDENCE_INSTRUCTION)
            self.assertEqual(prompts, {"query": DEFAULT_INSTRUCTION})
            return values

        scorer.score = Mock(side_effect=score)
        base_settings, previous_settings = deepcopy(base.SETTINGS), deepcopy(previous.SETTINGS)
        path = Path("unused-instance")
        with patch.object(evidence, "prepare", return_value={"passage_count": 11168}), \
                patch.object(base, "get_candidates", return_value=candidates) as shortlist, \
                patch.object(base, "_get_reranker", return_value=scorer), \
                patch.object(base, "select_passages", wraps=base.select_passages) as selection, \
                patch("llm_provider.call_llm", side_effect=AssertionError("Unexpected paid call")):
            hits = evidence.retrieve(question, path)

        shortlist.assert_called_once_with(question, path, limit=100)
        scorer.score.assert_called_once()
        self.assertEqual(len(scorer.score.call_args.args[1]), 100)
        selection.assert_called_once()
        self.assertIs(selection.call_args.args[0], candidates)
        np.testing.assert_array_equal(selection.call_args.args[1], values)
        self.assertEqual(selection.call_args.kwargs,
                         {"top_k": 16, "max_passages_per_article": 6})
        self.assertEqual(len(hits), 16)
        self.assertIs(hits[0], candidates[-1])
        self.assertEqual(candidates, before)
        self.assertEqual(base.SETTINGS, base_settings)
        self.assertEqual(previous.SETTINGS, previous_settings)
        self.assertEqual(prompts, {"query": DEFAULT_INSTRUCTION})


if __name__ == "__main__":
    unittest.main()
