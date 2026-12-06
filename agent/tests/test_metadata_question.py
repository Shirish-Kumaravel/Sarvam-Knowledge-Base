"""Check conservative source-clause planning without models, labels or API calls."""

import unittest

from agent.answering.retrieval.metadata_aware.question import plan_question, publisher_key


class MetadataQuestionTests(unittest.TestCase):
    """Exercise meaningful source-scope, temporal and negation edge cases."""

    def test_normalization_changes_search_keys_not_original_names(self):
        """Case, Unicode width and punctuation have consistent lookup keys."""
        self.assertEqual(publisher_key('  Ｔｈｅ Verge! '), 'the verge')
        self.assertEqual(publisher_key('CBSSports.com'), 'cbssports com')
        self.assertEqual(publisher_key(None), '')

    def test_three_reporting_clauses_and_trailing_ordering(self):
        """Source-linked facts split while the date relationship is never assumed true."""
        text = ("Does The Verge describe a founder's trustworthy public image, while Fortune reports "
                "the prosecutor's allegation that the company was built on lies and TechCrunch reports "
                "a personal-gain fraud allegation—and was the Verge article originally published after both reports?")
        plan = plan_question(text, ['The Verge', 'Fortune', 'TechCrunch'])
        self.assertEqual([b['publisher'] for b in plan['blocks']], ['The Verge', 'Fortune', 'TechCrunch'])
        self.assertIn('trustworthy', plan['blocks'][0]['text'])
        self.assertNotIn('built on lies', plan['blocks'][0]['text'])
        self.assertIn('built on lies', plan['blocks'][1]['text'])
        self.assertIn('personal-gain', plan['blocks'][2]['text'])
        self.assertNotIn('published after', plan['blocks'][2]['text'])
        self.assertTrue(all(b['publication_date'] is None for b in plan['blocks']))
        for block in plan['blocks']:
            self.assertEqual(text[slice(*block['span'])], block['text'])

    def test_postposed_attributions_link_to_the_preceding_facts(self):
        """'According to X' attaches to the fact before it, not the next clause."""
        text = ("Which person inflated an apartment value, according to 'Fortune', and is also accused "
                "of changing a valuation to mask a loss, as reported by 'The Age'?")
        blocks = plan_question(text, ['Fortune', 'The Age'])['blocks']
        self.assertEqual([b['publisher'] for b in blocks], ['Fortune', 'The Age'])
        self.assertIn('inflated', blocks[0]['text'])
        self.assertNotIn('mask a loss', blocks[0]['text'])
        self.assertIn('mask a loss', blocks[1]['text'])

    def test_one_publisher_can_keep_a_broad_coordinated_claim(self):
        """Commas and conjunctions alone do not manufacture multiple semantic requirements."""
        text = ('Which entity was reported by TechCrunch as working with a retailer, facilitating '
                'a dialogue, and planning a future office?')
        blocks = plan_question(text, ['TechCrunch'])['blocks']
        self.assertEqual(len(blocks), 1)
        self.assertIn('retailer, facilitating a dialogue, and planning', blocks[0]['text'])

    def test_publisher_lists_never_invent_fact_to_source_assignments(self):
        """A list of publishers followed by a list of clues has no safe one-to-one mapping."""
        text = ('Which quarterback, featured in articles from Sporting News, Sportskeeda, and '
                'CBSSports.com, threw four touchdowns and had an undefeated start?')
        self.assertEqual(plan_question(text, ['Sporting News', 'Sportskeeda', 'CBSSports.com'])['blocks'], [])

    def test_same_publisher_in_different_clauses_stays_separate(self):
        """Two reports from one publisher must not be collapsed to a single requirement."""
        text = ('Does TechCrunch claim the executive ordered debt repayment, while Fortune reports '
                'a recruitment account, and does the second TechCrunch article allege personal gain?')
        blocks = plan_question(text, ['TechCrunch', 'Fortune'])['blocks']
        self.assertEqual([b['publisher'] for b in blocks], ['TechCrunch', 'Fortune', 'TechCrunch'])
        self.assertIn('repayment', blocks[0]['text'])
        self.assertIn('personal gain', blocks[2]['text'])

    def test_closing_attribution_preserves_all_coordinated_facts(self):
        """One final publisher attribution does not erase earlier facts in its clause."""
        text = ('Which service changes prices, can refund cancellations, profits from fees, '
                'and adjusts forecasts, as reported by Sporting News?')
        blocks = plan_question(text, ['Sporting News'])['blocks']
        self.assertEqual(len(blocks), 1)
        for fact in ('changes prices', 'refund cancellations', 'profits from fees', 'adjusts forecasts'):
            self.assertIn(fact, blocks[0]['text'])

    def test_postposed_report_by_does_not_attach_the_following_claim(self):
        """Generic 'according to another report by' belongs to its preceding clause."""
        text = ('Which company lost a case as reported by TechCrunch, also experienced crunch '
                'as described by Polygon, and cut staff according to another report by TechCrunch, '
                'while casting itself as an underdog as covered by The Verge?')
        blocks = plan_question(text, ['TechCrunch', 'Polygon', 'The Verge'])['blocks']
        self.assertEqual([b['publisher'] for b in blocks],
                         ['TechCrunch', 'Polygon', 'TechCrunch', 'The Verge'])
        for block, clue in zip(blocks, ('lost a case', 'experienced crunch', 'cut staff', 'underdog')):
            self.assertIn(clue, block['text'])

    def test_plural_article_descriptor_can_introduce_a_new_source_clause(self):
        """A quantity before a publisher is structural text, not part of another claim."""
        text = ('Does Fortune report a market-risk allegation, while the two Verge reports '
                'describe a confession and a nominal executive role?')
        blocks = plan_question(text, ['Fortune', 'The Verge'])['blocks']
        self.assertEqual([b['publisher'] for b in blocks], ['Fortune', 'The Verge'])
        self.assertIn('confession', blocks[1]['text'])

    def test_negation_and_failed_goal_wording_are_preserved(self):
        """Search blocks retain the user's claims rather than silently correcting them."""
        text = ('Does The Age article not report cheering, while Sporting News describes an athlete '
                'trying to fail to reach a seasonal goal?')
        blocks = plan_question(text, ['The Age', 'Sporting News'])['blocks']
        self.assertIn('not report cheering', blocks[0]['text'])
        self.assertIn('fail to reach', blocks[1]['text'])

    def test_only_explicit_publication_dates_become_filters(self):
        """Publication days are recognized; event dates and relative comparisons remain text."""
        cases = [
            ('Does Fortune article published on September 26, 2023 report a lawsuit?', '2023-09-26'),
            ('Does Fortune article published on 2023-09-26 report a lawsuit?', '2023-09-26'),
            ('Does Fortune report a lawsuit filed on September 26, 2023?', None),
            ('Does Fortune article published before September 26, 2023 report a lawsuit?', None),
            ('Does Fortune article published on 2023-99-26 report a lawsuit?', None),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                blocks = plan_question(text, ['Fortune'])['blocks']
                self.assertEqual(len(blocks), 1)
                self.assertEqual(blocks[0]['publication_date'], expected)

    def test_ambiguous_derived_alias_does_not_choose_a_publisher(self):
        """A shared display-name prefix is not resolved using benchmark answers."""
        names = ['Daily News | Sports', 'Daily News | Business']
        self.assertEqual(plan_question('Does Daily News report an acquisition?', names)['blocks'], [])
        self.assertEqual(plan_question('Does Unknown News report an acquisition?', names)['blocks'], [])

    def test_absent_publishers_do_not_make_mixed_source_clauses_look_unambiguous(self):
        """An unknown report source is a reason to abstain from assigning the entire query."""
        cases = [
            'Which company did Fortune discuss alongside an Atlas Times article about its lawsuit?',
            'Considering a Fortune article about launches and a Mercury Post report about market share, what month is common?',
            'Considering an article by Fortune and another by The Harbor Journal about a founder, which initial is shared?',
            'Compare an article from Fortune about a software release with a separate article from PolarWorld about security updates.',
        ]
        for text in cases:
            with self.subTest(text=text):
                plan = plan_question(text, ['Fortune'])
                self.assertEqual(plan['blocks'], [])

    def test_recognized_article_descriptions_are_not_treated_as_unknown_sources(self):
        """The ambiguity guard must not reject ordinary corpus-derived publisher names."""
        text = 'Does the article from Fortune describe a launch, while TechCrunch reports an acquisition?'
        blocks = plan_question(text, ['Fortune', 'TechCrunch'])['blocks']
        self.assertEqual([block['publisher'] for block in blocks], ['Fortune', 'TechCrunch'])

    def test_unambiguous_display_alias_and_quotes_are_supported(self):
        """A corpus-derived short display name can identify its single owner."""
        blocks = plan_question("Does 'CNBC' report a company update?", ['Cnbc | World Business News Leader'])['blocks']
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]['publisher'], 'Cnbc | World Business News Leader')

    def test_unknown_answer_entities_are_never_inserted(self):
        """Planning copies question substrings instead of discovering or guessing an answer."""
        text = 'Which company does Fortune report as cutting its workforce?'
        blocks = plan_question(text, ['Fortune'])['blocks']
        self.assertEqual(len(blocks), 1)
        self.assertTrue(all(block['text'] in text for block in blocks))

    def test_empty_and_invalid_inputs_are_explicit(self):
        """Basic validation prevents accidental interpretation of arbitrary objects."""
        self.assertEqual(plan_question('  ', ['Fortune'])['blocks'], [])
        with self.assertRaises(ValueError):
            plan_question(None, ['Fortune'])
        with self.assertRaises(ValueError):
            plan_question('question', 'Fortune')


if __name__ == '__main__':
    unittest.main()
