"""Exercise hierarchy ranking and source selection without any model or network.

The fixtures supply completed global rankings, real source strings and nested
metadata. Token counters inspect the shared fully serialized answering request,
so the tests catch budgets that accidentally count only evidence body text.
"""

from copy import deepcopy
import json
import unittest

from agent.answering.context import build_context
from agent.answering.prompts import build_messages
from agent.answering.retrieval.hierarchical.search import (
    fused_ranking, rank_articles, select_evidence,
)
from agent.instances.storage import document_hash


def character_tokens(messages: list[dict]) -> int:
    """Use serialized characters as deterministic stand-in tokens in unit tests."""
    return sum(len(message["content"]) for message in messages)


def request_tokens(question: str, passages: list[dict]) -> int:
    """Count a fixture request through the same shared public prompt builders."""
    return character_tokens(build_messages(build_context(question, passages)))


class HierarchyRankingTests(unittest.TestCase):
    """Check fusion and two independent article nominations from supplied ranks."""

    def test_weighted_fusion_counts_duplicates_once_and_breaks_ties(self):
        """First occurrences supply rank, while equal scores use rank then ID."""
        self.assertEqual(fused_ranking(["a", "a", "b"], ["b", "c", "c"]),
                         ["b", "a", "c"])
        self.assertEqual(fused_ranking(["z"], ["a"], word_weight=1), ["a", "z"])
        word = [f"word-{i:02}" for i in range(12)]
        ranked = fused_ranking(word, ["semantic"])
        self.assertLess(ranked.index("semantic"), ranked.index(word[-1]))
        self.assertEqual(fused_ranking([], ["semantic"]), ["semantic"])

    def test_strong_section_rescues_article_below_directory_nomination_cutoff(self):
        """The section route can nominate an article absent from directory top eight."""
        directory = [f"article-{i:02}" for i in range(20)] + ["buried"]
        parents = {"buried-section": "buried"}
        ranked = rank_articles(directory, ["buried-section"], parents)
        self.assertIn("buried", ranked)
        self.assertEqual(ranked[0], "buried")
        self.assertEqual(len(ranked), 6)

    def test_repeated_sections_cannot_give_a_long_article_extra_votes(self):
        """Adding matching siblings never accumulates article-level evidence votes."""
        parents = {"a1": "a", "a2": "a", "a3": "a", "b1": "b", "c1": "c"}
        expected = rank_articles(["c", "b", "a"], ["a1", "b1", "c1"], parents)
        repeated = rank_articles(["c", "b", "a"],
                                 ["a1", "a2", "a1", "a3", "b1", "c1"], parents)
        self.assertEqual(repeated, expected)
        self.assertEqual(len(set(repeated)), len(repeated))

    def test_route_cutoffs_only_nominate_and_full_ranks_still_contribute(self):
        """A parent gets its other-route vote even beyond that route's top eight."""
        directory = [f"a{i}" for i in range(8)] + ["rescued"]
        section_articles = ["rescued"] + [f"a{i}" for i in range(7)] + ["outside"]
        parents = {f"s{i}": docid for i, docid in enumerate(section_articles)}
        result = rank_articles(directory, list(parents), parents, max_articles=20)
        expected = fused_ranking(directory, section_articles, word_weight=1,
                                 semantic_weight=1)
        nominated = set(directory[:8]) | set(section_articles[:8])
        self.assertEqual(result, [docid for docid in expected if docid in nominated])
        self.assertNotIn("outside", result)
        self.assertEqual(result[0], "a0")

    def test_missing_parents_and_invalid_selection_limits_fail(self):
        """Invalid preparation references or bounds cannot silently alter the beam."""
        with self.assertRaisesRegex(ValueError, "no parent"):
            rank_articles([], ["missing"], {})
        for settings in ({"max_articles": 0}, {"articles_per_route": True},
                         {"rrf_k": -1}):
            with self.assertRaises(ValueError):
                rank_articles([], [], {}, **settings)


class HierarchyEvidenceTests(unittest.TestCase):
    """Verify two-pass section allocation and exact whole-request token limits."""

    def setUp(self):
        """Create original bodies whose individual section spans are easy to inspect."""
        self.question = "Which original facts support this?"
        self.articles = {
            "a": {"body": "α one.\nβ two.\nγ three.\nδ four.\nε five.\nζ six.",
                  "metadata": {"title": "café", "nested": {"values": [None, 7]},
                               "source": "publisher"}},
            "b": {"body": "Other original article.",
                  "metadata": {"title": "Other", "url": "https://example.invalid/b"}},
            "unselected": {"body": "Excluded article.", "metadata": {}},
        }
        self.sections = {}
        start = 0
        for index, line in enumerate(self.articles["a"]["body"].splitlines(keepends=True), 1):
            self.sections[f"a{index}"] = {
                "docid": "a", "start_char": start, "end_char": start + len(line),
                "label": "generated label", "description": "Never answer from this text",
            }
            start += len(line)
        self.sections["b1"] = {"docid": "b", "start_char": 0, "end_char": 23}
        self.sections["u1"] = {"docid": "unselected", "start_char": 0, "end_char": 17}

    def select(self, articles=None, sections=None, **settings):
        """Run only deterministic selection with a generous default test budget."""
        return select_evidence(
            self.question, articles if articles is not None else ["a", "b"],
            sections if sections is not None else list(self.sections),
            self.sections, self.articles, character_tokens,
            max_input_tokens=settings.pop("max_input_tokens", 100_000), **settings,
        )

    def test_first_pass_respects_article_order_then_returns_to_global_section_order(self):
        """Each parent's best section goes first, without locally recomputing ranks."""
        global_order = ["a2", "a1", "a3", "u1", "b1"]
        result = self.select(articles=["b", "a"], sections=global_order)
        self.assertEqual([passage["text"] for passage in result],
                         [self.articles["b"]["body"], "β two.\n", "α one.\n", "γ three.\n"])

    def test_fifth_section_is_accepted_and_sixth_rejected(self):
        """The agreed per-article allowance is five accepted sections, not two."""
        result = self.select(articles=["a"])
        self.assertEqual(len(result), 5)
        self.assertEqual([passage["text"] for passage in result],
                         self.articles["a"]["body"].splitlines(keepends=True)[:5])

    def test_output_preserves_exact_original_spans_and_arbitrary_metadata(self):
        """Generated labels and descriptions never become evidence or source fields."""
        before = deepcopy((self.articles, self.sections))
        result = self.select(articles=["a"], sections=["a2"])
        self.assertEqual(result, [{
            "text": "β two.\n",
            "metadata": {
                "source": self.articles["a"]["metadata"],
                "location": {
                    "document_sha256": document_hash(self.articles["a"]["body"],
                                                     self.articles["a"]["metadata"]),
                    "start_char": 7, "end_char": 14,
                },
            },
        }])
        self.assertEqual((self.articles, self.sections), before)
        result[0]["metadata"]["source"]["nested"]["values"].append("changed")
        self.assertEqual((self.articles, self.sections), before)

    def test_duplicate_and_overlapping_ranges_are_skipped_but_touching_is_allowed(self):
        """A second section identity cannot repeat already selected source characters."""
        self.sections["duplicate"] = dict(self.sections["a1"])
        self.sections["overlap"] = {"docid": "a", "start_char": 3, "end_char": 10}
        result = self.select(articles=["a"],
                             sections=["a1", "a1", "duplicate", "overlap", "a2"])
        self.assertEqual([passage["text"] for passage in result], ["α one.\n", "β two.\n"])

    def test_budget_includes_prompt_question_metadata_and_serialization_wrappers(self):
        """An exact full-message budget accepts a section; one token less rejects it."""
        evidence = self.select(articles=["a"], sections=["a1"])
        exact = request_tokens(self.question, evidence)
        seen = []

        def record_count(messages):
            """Record the real shared messages rather than a body-only approximation."""
            seen.append(deepcopy(messages))
            return character_tokens(messages)

        result = select_evidence(self.question, ["a"], ["a1"], self.sections,
                                 self.articles, record_count, max_input_tokens=exact)
        self.assertEqual(result, evidence)
        self.assertEqual(seen[-1], build_messages(build_context(self.question, evidence)))
        serialized = json.loads(seen[-1][1]["content"])
        self.assertEqual(serialized[0]["content"], self.question)
        self.assertEqual(serialized[1]["results"][0]["metadata"]["source"],
                         self.articles["a"]["metadata"])
        self.assertTrue(seen[-1][0]["content"].startswith("You answer independent questions"))
        self.assertEqual(self.select(articles=["a"], sections=["a1"],
                                     max_input_tokens=exact - 1), [])

    def test_oversized_section_is_skipped_whole_and_later_smaller_section_can_fit(self):
        """A failed large candidate consumes neither tokens nor its parent's quota."""
        self.sections["large"] = {"docid": "a", "start_char": 0,
                                  "end_char": len(self.articles["a"]["body"])}
        smaller = self.select(articles=["a"], sections=["a6"])
        limit = request_tokens(self.question, smaller)
        result = self.select(articles=["a"], sections=["large", "a6"],
                             max_sections_per_article=1, max_input_tokens=limit)
        self.assertEqual(result, smaller)
        self.assertEqual(result[0]["text"], "ζ six.")

    def test_empty_evidence_still_checks_base_prompt_budget(self):
        """Oversized question/prompt requests fail even if no sections are available."""
        base = request_tokens(self.question, [])
        self.assertEqual(self.select(articles=[], sections=[], max_input_tokens=base), [])
        with self.assertRaisesRegex(ValueError, "prompt and question"):
            self.select(articles=[], sections=[], max_input_tokens=base - 1)

    def test_unknown_article_or_section_fails_instead_of_hiding_broken_references(self):
        """Prepared hierarchy identity errors remain visible to the caller."""
        with self.assertRaisesRegex(ValueError, "article is missing"):
            self.select(articles=["missing"], sections=[])
        with self.assertRaisesRegex(ValueError, "section is missing"):
            self.select(articles=[], sections=["missing"])


if __name__ == "__main__":
    unittest.main()
