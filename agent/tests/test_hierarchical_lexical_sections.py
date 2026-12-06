"""Check deterministic parent sections using original text and no model dependencies.

These tests target coverage, layout boundaries and word budgets. They do not
claim to recover semantic topics from plain short lines or optimize retrieval.
"""

import unittest

from agent.answering.retrieval.hierarchical_lexical.sections import section_ranges


class HierarchicalLexicalSectionTests(unittest.TestCase):
    """Verify exact source spans across text layouts used by news articles and lists."""

    def assert_partition(self, body, *, target=512, maximum=768):
        """Require every original Unicode character once and each section under its cap."""
        ranges = section_ranges(body, target_words=target, max_words=maximum)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], len(body))
        self.assertEqual("".join(body[start:end] for start, end in ranges), body)
        for i, (start, end) in enumerate(ranges):
            self.assertLess(start, end)
            self.assertLessEqual(len(body[start:end].split()), maximum)
            if i:
                self.assertEqual(ranges[i - 1][1], start)
        return ranges

    def test_unicode_crlf_and_surrounding_whitespace_remain_exact(self):
        """Offsets count original Unicode characters rather than encoded byte positions."""
        body = " \r\n\r\nதமிழ் café 第一.\r\n\r\nA second paragraph.\n\n尾巴 😀 end.\r\n \t"
        ranges = self.assert_partition(body, target=5, maximum=9)
        self.assertEqual(ranges, section_ranges(body, target_words=5, max_words=9))
        self.assertTrue(any("தமிழ்" in body[start:end] for start, end in ranges))

    def test_neighbors_pack_near_target_and_paragraphs_under_ceiling_stay_whole(self):
        """Prefer whole paragraphs to an exact target-sized cut through source text."""
        paragraphs = ["a " * 300, "b " * 300, "c " * 600]
        body = "\n\n".join(paragraphs)
        ranges = self.assert_partition(body)
        self.assertEqual([len(body[start:end].split()) for start, end in ranges], [600, 600])

    def test_hard_ceiling_wins_when_two_paragraphs_cannot_fit_together(self):
        """The word target cannot make neighboring source units exceed the maximum."""
        body = "one " * 450 + "\n\n" + "two " * 450
        ranges = self.assert_partition(body)
        self.assertEqual([len(body[start:end].split()) for start, end in ranges], [450, 450])

    def test_oversized_paragraph_uses_sentence_boundaries_near_the_target(self):
        """A source sentence end supplies a natural split inside an overlong paragraph."""
        body = "first " * 499 + "ends. " + "second " * 899 + "finishes."
        ranges = self.assert_partition(body)
        self.assertEqual(ranges[0][1], body.index("second"))
        self.assertEqual(len(body[ranges[0][0]:ranges[0][1]].split()), 500)

    def test_oversized_sentence_falls_back_to_complete_word_boundaries(self):
        """A single long sentence remains completely represented without cap violations."""
        body = "\t" + " ".join(f"word{i}" for i in range(2100)) + "  \n"
        ranges = self.assert_partition(body)
        self.assertEqual(len(body[ranges[0][0]:ranges[0][1]].split()), 512)
        for _, end in ranges[:-1]:
            self.assertTrue(body[end:].startswith("word"))

    def test_short_standalone_block_moves_with_next_paragraph_before_ceiling(self):
        """A possible label is carried without deciding that it names a company or topic."""
        lead = "intro " * 500
        label = "A short standalone label"
        following = "details " * 400
        body = lead + "\n\n" + label + "\n\n" + following
        ranges = self.assert_partition(body)
        self.assertEqual(len(ranges), 2)
        self.assertTrue(body[ranges[1][0]:ranges[1][1]].startswith(label))
        self.assertNotIn(label, body[ranges[0][0]:ranges[0][1]])

    def test_short_block_moves_when_reaching_target_would_otherwise_orphan_it(self):
        """The same carry rule applies when a label itself reaches the target count."""
        body = "intro " * 510 + "\n\nShort label\n\n" + "details " * 300
        ranges = self.assert_partition(body)
        self.assertEqual([len(body[start:end].split()) for start, end in ranges], [510, 302])
        self.assertTrue(body[ranges[1][0]:ranges[1][1]].startswith("Short label"))

    def test_tiny_list_entries_keep_all_labels_and_descriptions(self):
        """Packing a long list requires neither entity-specific rules nor dropped entries."""
        body = "\n\n".join(f"Entry {i}\n\nA small description for item {i}." for i in range(140))
        ranges = self.assert_partition(body, target=50, maximum=80)
        self.assertGreater(len(ranges), 10)
        for start, end in ranges[:-1]:
            self.assertFalse(body[start:end].rstrip().split("\n\n")[-1].startswith("Entry "))

    def test_markdown_headings_and_rules_can_start_sections_without_blank_lines(self):
        """Only explicit source markers create structural boundaries inside paragraphs."""
        body = "Opening paragraph.\r\n## First topic\r\nA first account.\r\n---\r\nA second account.\n# Last topic\nFinal account."
        ranges = self.assert_partition(body, target=100, maximum=150)
        pieces = [body[start:end] for start, end in ranges]
        self.assertEqual(len(pieces), 4)
        self.assertTrue(pieces[1].startswith("## First topic"))
        self.assertTrue(pieces[2].startswith("---"))
        self.assertTrue(pieces[3].startswith("# Last topic"))
        self.assertIn("A first account.", pieces[1])

    def test_plain_short_lines_are_not_automatically_structural_headings(self):
        """Quotes, scorelines, plain labels and dates remain ordinary layout units."""
        body = "Opening account.\n\nPlain label\n\n31 24 Final score\n\nA concluding account."
        self.assertEqual(self.assert_partition(body), [(0, len(body))])

    def test_blank_sources_and_invalid_inputs_have_explicit_behavior(self):
        """No topics are invented for blanks, and malformed limits fail before processing."""
        for body in ("", " \r\n\t\n"):
            self.assertEqual(section_ranges(body), [])
        for body in (None, 123, ["text"]):
            with self.subTest(body=body), self.assertRaises(TypeError):
                section_ranges(body)
        for target, maximum in ((0, 10), (10, 0), (11, 10), (True, 10), (5, 10.0)):
            with self.subTest(target=target, maximum=maximum), self.assertRaises(ValueError):
                section_ranges("source", target_words=target, max_words=maximum)


if __name__ == "__main__":
    unittest.main()
