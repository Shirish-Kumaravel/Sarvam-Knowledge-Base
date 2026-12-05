"""Protect the audited development set and its relationship to the public data.

These checks use only this benchmark's packaged files. They verify that every
edited record is documented, every evidence quotation belongs to its stated
source, and the repairs do not restore the specific ambiguities found in review.
No provider calls, sibling benchmark imports, or downloads are needed.
"""

from copy import deepcopy
from datetime import datetime
import hashlib
import importlib
import json
import unittest


dataset = importlib.import_module("benchmarking-engine.MultihopRAG_50.dataset")
ORIGINAL_QUESTIONS_SHA256 = "4921bb6a16900017ee664c86658e662c823f7555d47643768a352ff0862544fa"
ORIGINAL_CANONICAL_SHA256 = "cea758fa3924161eb8d0e6398bb5d118647a057d1325c8dbbc7de866bb4e1ddc"
PUBLIC_POSITIONS = [
    1, 2, 11, 14, 16, 50, 69, 90, 136, 166, 188, 225, 245, 267, 279, 292,
    313, 322, 323, 336, 386, 391, 399, 415, 499, 560, 579, 630, 688, 704,
    893, 962, 1086, 1297, 1333, 1352, 1376, 1473, 1601, 1630, 1673,
    1717, 1864, 2172, 2198, 2246, 2253, 2317, 2384, 2395,
]
METADATA_FIELDS = ("title", "author", "source", "published_at", "category", "url")


class AuditedDatasetTests(unittest.TestCase):
    """Verify source fidelity, complete edit provenance, and concrete audit repairs."""

    @classmethod
    def setUpClass(cls):
        """Read the local audited snapshot once without invoking the agent or judge."""
        cls.questions = json.loads((dataset.DATA_DIR / "MultiHopRAG.json").read_bytes())
        cls.articles = {
            article["url"]: article
            for article in json.loads((dataset.DATA_DIR / "corpus.json").read_bytes())
        }
        cls.repairs = json.loads((dataset.DATA_DIR / "repairs.json").read_bytes())

    def test_changelog_accounts_for_every_edit_and_reconstructs_original_records(self):
        """Recover the previous public records independently of JSON object ordering or indentation."""
        self.assertEqual(self.repairs["original_questions_sha256"], ORIGINAL_QUESTIONS_SHA256)
        self.assertEqual(self.repairs["original_questions_canonical_sha256"], ORIGINAL_CANONICAL_SHA256)
        self.assertEqual(len(self.questions), len(PUBLIC_POSITIONS))
        changes = self.repairs["changes"]
        self.assertTrue(changes)
        # A saved run includes the manifest, so it must identify both the
        # edited questions and the before/after record explaining their edits.
        manifest = json.loads((dataset.DATA_DIR / "manifest.json").read_bytes())
        repair_bytes = (dataset.DATA_DIR / "repairs.json").read_bytes()
        repair_pin = manifest["files"]["repairs.json"]
        self.assertEqual(repair_pin["sha256"], hashlib.sha256(repair_bytes).hexdigest())
        self.assertEqual(repair_pin["bytes"], len(repair_bytes))
        self.assertEqual(repair_pin["records"], len(changes))
        indices = [change["question_index"] for change in changes]
        self.assertEqual(indices, sorted(set(indices)))
        original = deepcopy(self.questions)
        for change in changes:
            index = change["question_index"]
            with self.subTest(question=index):
                self.assertTrue(1 <= index <= len(self.questions))
                self.assertEqual(change["original_dataset_position"], PUBLIC_POSITIONS[index - 1])
                self.assertEqual(change["after"], self.questions[index - 1])
                self.assertNotEqual(change["before"], change["after"])
                self.assertTrue(change["reasons"])
                # The audit repaired evidence and wording, without speculative
                # reference-answer flips or changes to the selected cases.
                self.assertEqual(change["before"]["answer"], change["after"]["answer"])
                original[index - 1] = change["before"]
        encoded = json.dumps(original, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(encoded).hexdigest(), ORIGINAL_CANONICAL_SHA256)

    def test_every_evidence_fact_is_verbatim_and_has_the_original_source_metadata(self):
        """Reject paraphrased targets, mismatched publishers, and duplicate fact credit."""
        for index, question in enumerate(self.questions, 1):
            seen = set()
            for evidence in question["evidence_list"]:
                with self.subTest(question=index, source=evidence["url"]):
                    article = self.articles[evidence["url"]]
                    self.assertEqual(set(evidence), set(METADATA_FIELDS) | {"fact"})
                    self.assertEqual(
                        {field: evidence[field] for field in METADATA_FIELDS},
                        {field: article[field] for field in METADATA_FIELDS},
                    )
                    self.assertTrue(evidence["fact"].strip())
                    self.assertIn(evidence["fact"], article["body"])
                    key = (evidence["url"], " ".join(evidence["fact"].split()))
                    self.assertNotIn(key, seen)
                    seen.add(key)

    def test_repaired_temporal_queries_use_original_publication_not_update_time(self):
        """Date comparisons must identify their time basis, especially for the rolling trial page."""
        for index in (26, 32, 33, 35, 44, 49):
            question = self.questions[index - 1]
            with self.subTest(question=index):
                self.assertEqual(question["question_type"], "temporal_query")
                self.assertRegex(question["query"].lower(),
                                 r"original[\s-]+publication|originally\s+published")
                dates = {
                    evidence["url"]: datetime.fromisoformat(evidence["published_at"])
                    for evidence in question["evidence_list"]
                }
                self.assertEqual(len(dates), 3)
                self.assertEqual(len(set(dates.values())), 3)
        trial_page = next(
            evidence for evidence in self.questions[25]["evidence_list"]
            if "latest updates" in evidence["title"].lower()
        )
        # This is the known trap: later text exists under the earlier initial
        # publication timestamp. The query must not date that testimony by it.
        self.assertIn("2023-10-06", trial_page["published_at"])
        self.assertIn("October 20", self.articles[trial_page["url"]]["body"])

    def test_clear_question_repairs_preserve_uncertainty_and_attribution(self):
        """Keep plans, commentary, historical transitions, and disputed allegations correctly scoped."""
        staffing = self.questions[4]["query"].lower()
        self.assertIn("plan", staffing)
        self.assertNotIn("deploying staff within its ai office", staffing)
        chelsea = self.questions[19]["query"].lower()
        self.assertTrue(any(word in chelsea for word in ("could", "would", "sensible")))
        self.assertNotIn("is expanding", chelsea)
        hipgnosis = self.questions[37]["query"].lower()
        self.assertNotIn("currently", hipgnosis)
        google = self.questions[43]["query"].lower()
        self.assertIn("gray", google)
        self.assertTrue("disputed" in google or "allegation" in google)

    def test_negative_comparisons_retain_the_intentional_false_clauses(self):
        """Avoid turning valid negative tests into positive assertions while repairing evidence."""
        changes = {change["question_index"]: change for change in self.repairs["changes"]}
        for index in (13, 36, 37, 45):
            question = self.questions[index - 1]
            with self.subTest(question=index):
                self.assertEqual(question["answer"].lower(), "no")
                if index in changes:
                    self.assertEqual(question["query"], changes[index]["before"]["query"])
        self.assertIn("fail to reach", self.questions[12]["query"])
        self.assertIn("discontinuation", self.questions[35]["query"])
        self.assertIn("the same", self.questions[36]["query"])
        self.assertIn("booing", self.questions[44]["query"])
        self.assertTrue(any("No. 87" in evidence["fact"]
                            for evidence in self.questions[44]["evidence_list"]))

    def test_repeated_bluetooth_targets_and_formal_probe_anchor_are_unambiguous(self):
        """Keep shared labels consistent and distinguish the X probe from earlier information requests."""
        def xbox_fact(index):
            """Find the same Xbox passage in the positive and inverse date-order cases."""
            return next(evidence["fact"] for evidence in self.questions[index - 1]["evidence_list"]
                        if "best controllers" in evidence["title"].lower())

        forward, reverse = xbox_fact(31), xbox_fact(40)
        self.assertEqual(forward, reverse)
        self.assertIn("Xbox controller", forward)
        self.assertIn("Bluetooth", forward)
        probe = next(evidence["fact"] for evidence in self.questions[31]["evidence_list"]
                     if "first DSA probe" in evidence["title"])
        self.assertIn("European Commission", probe)
        self.assertIn("formal proceeding", probe)
        self.assertIn("content moderation", probe)


if __name__ == "__main__":
    unittest.main()
