"""Protect the candidate-depth-only reranking experiment without model calls.

The shared 50-candidate method already tests real index/source preservation.
These checks verify that the separate wrapper changes only the candidate count,
scores the full larger shortlist, and reuses the same final selection contract.
"""

from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent.answering.retrieval import hybrid_rrf_rerank as base
from agent.answering.retrieval import hybrid_rrf_rerank_100 as expanded
from agent.answering.retrieval.passages import make_passage


class LargerShortlistTests(unittest.TestCase):
    """Check wrapper wiring while preserving the already-running reference method."""

    def test_only_candidate_limit_differs_from_the_fifty_candidate_method(self):
        """The additional experiment does not change ranking, prompts or final allowance."""
        expected = deepcopy(base.SETTINGS)
        expected["rerank_candidates"] = 100
        self.assertEqual(expanded.SETTINGS, expected)
        self.assertEqual(base.SETTINGS["rerank_candidates"], 50)
        self.assertIsNot(expanded.SETTINGS["weights"], base.SETTINGS["weights"])

    def test_preparation_copies_existing_provenance_without_mutation(self):
        """Changing the displayed experiment identity must not relabel its base record."""
        record = {"method": "hybrid_rrf_rerank", "settings": deepcopy(base.SETTINGS),
                  "reused": True, "passage_count": 11168,
                  "reranker": {"model": "fake", "files_sha256": {"config": "hash"}}}
        before = deepcopy(record)
        path = Path("unused-instance")
        with patch.object(base, "prepare", return_value=record) as preparation:
            result = expanded.prepare(path)
        preparation.assert_called_once_with(path)
        self.assertEqual(result["method"], "hybrid_rrf_rerank_100")
        self.assertEqual(result["settings"], expanded.SETTINGS)
        self.assertTrue(result["reused"])
        result["settings"]["weights"]["bm25"] = 99
        result["reranker"]["files_sha256"]["config"] = "changed"
        self.assertEqual(record, before)
        self.assertEqual(base.SETTINGS["weights"]["bm25"], 2.0)
        self.assertEqual(expanded.SETTINGS["weights"]["bm25"], 2.0)

    def test_all_hundred_candidates_are_scored_before_final_article_cap(self):
        """A late candidate can win while six-per-source limits apply only to the final set."""
        body = "crowded article text " * 100
        candidates = [make_passage(body, {"url": "crowded"}, i, i + 20) for i in range(80)]
        candidates += [make_passage(f"distinct passage {i}", {"url": str(i)}, 0,
                                    len(f"distinct passage {i}")) for i in range(20)]
        before = deepcopy(candidates)
        values = np.zeros(100, dtype=np.float32)
        values[-1] = 2.0
        scorer = SimpleNamespace(score=Mock(return_value=values))
        path = Path("unused-instance")
        base_settings = deepcopy(base.SETTINGS)
        with patch.object(expanded, "prepare", return_value={"passage_count": 11168}), \
                patch.object(base, "get_candidates", return_value=candidates) as shortlist, \
                patch.object(base, "_get_reranker", return_value=scorer), \
                patch.object(base, "select_passages", wraps=base.select_passages) as selection, \
                patch("llm_provider.call_llm", side_effect=AssertionError("Unexpected paid call")):
            hits = expanded.retrieve("original question", path)

        shortlist.assert_called_once_with("original question", path, limit=100)
        scorer.score.assert_called_once_with(
            "original question", [p["text"] for p in candidates],
            instruction=base.SETTINGS["reranker_instruction"],
        )
        selection.assert_called_once()
        self.assertIs(selection.call_args.args[0], candidates)
        np.testing.assert_array_equal(selection.call_args.args[1], values)
        self.assertEqual(selection.call_args.kwargs,
                         {"top_k": 16, "max_passages_per_article": 6})
        self.assertIs(hits[0], candidates[-1])
        self.assertEqual(len(hits), 16)
        counts = Counter(p["metadata"]["location"]["document_sha256"] for p in hits)
        self.assertEqual(max(counts.values()), 6)
        self.assertEqual(candidates, before)
        self.assertEqual(base.SETTINGS, base_settings)
        self.assertEqual(len(scorer.score.call_args.args[1]), 100)

    def test_empty_and_invalid_inputs_stop_before_unneeded_work(self):
        """Validation and empty sources do not trigger candidate searches or scoring."""
        path = Path("unused-instance")
        with patch.object(expanded, "prepare", side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(expanded.retrieve(" \n ", path), [])
            for question in (None, 1, ["question"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    expanded.retrieve(question, path)
        with patch.object(expanded, "prepare", return_value={"passage_count": 0}), \
                patch.object(base, "get_candidates", side_effect=AssertionError("Unexpected search")), \
                patch.object(base, "_get_reranker", side_effect=AssertionError("Unexpected scorer")):
            self.assertEqual(expanded.retrieve("question", path), [])
        with patch.object(expanded, "prepare", return_value={"passage_count": 2}), \
                patch.object(base, "get_candidates", return_value=[]), \
                patch.object(base, "_get_reranker", side_effect=AssertionError("Unexpected scorer")):
            self.assertEqual(expanded.retrieve("question", path), [])


if __name__ == "__main__":
    unittest.main()
