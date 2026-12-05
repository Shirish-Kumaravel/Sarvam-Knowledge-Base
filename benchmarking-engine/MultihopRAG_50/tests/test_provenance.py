"""Check exact source locations and citation mappings without models or databases."""

from copy import deepcopy
import importlib
import unittest

provenance = importlib.import_module("benchmarking-engine.MultihopRAG_50.provenance")


class ProvenanceTests(unittest.TestCase):
    """Keep source versions, character offsets, and original metadata verifiable."""

    def setUp(self):
        """Use Unicode, original CRLF, and metadata keys that could otherwise collide."""
        self.document = {"body": "Intro 😀.\r\nCafé opened Tuesday. Closing paragraph.",
                         "metadata": {"url": "https://example.com/article", "source": "Publisher",
                                      "location": {"custom": [None, {"page": 3}]}}}
        self.start = self.document["body"].index("Café")
        self.end = self.document["body"].index(" Closing")
        self.passage = {"text": self.document["body"][self.start:self.end],
                        "metadata": {"source": deepcopy(self.document["metadata"]),
                                     "location": {"document_sha256": provenance.document_fingerprint(self.document),
                                                  "start_char": self.start, "end_char": self.end}}}

    def check(self, passage=None, citations=None):
        """Validate one retrieved passage and its copied citation against the original record."""
        passage = self.passage if passage is None else passage
        citations = {"[1]": deepcopy(passage["metadata"])} if citations is None else citations
        return provenance.check_locations([passage], citations, [self.document])

    def test_unicode_character_bounds_and_arbitrary_original_metadata_are_preserved(self):
        """Offsets count original Unicode characters, and nested source fields remain untouched."""
        before = deepcopy((self.document, self.passage))
        result = self.check()
        self.assertEqual(result["valid_passage_count"], 1)
        self.assertEqual(result["valid_citation_count"], 1)
        self.assertEqual(result["citation_location_valid_rate"], 1)
        self.assertEqual(result["passages"][0]["location"]["start_char"], self.start)
        self.assertEqual((self.document, self.passage), before)

    def test_wrong_bounds_changed_text_and_unknown_versions_fail(self):
        """A plausible article URL cannot substitute for exact version and slice equality."""
        for change in ("offset", "bounds", "boolean", "version", "text", "source"):
            with self.subTest(change=change):
                passage = deepcopy(self.passage)
                location = passage["metadata"]["location"]
                if change == "offset":
                    location["start_char"] += 1
                elif change == "bounds":
                    location["end_char"] = len(self.document["body"]) + 1
                elif change == "boolean":
                    location["start_char"] = True
                elif change == "version":
                    location["document_sha256"] = "0" * 64
                elif change == "text":
                    passage["text"] = passage["text"].replace("Café", "Cafe")
                else:
                    passage["metadata"]["source"]["location"]["custom"] = []
                result = self.check(passage)
                self.assertEqual(result["valid_passage_count"], 0)
                self.assertEqual(result["valid_citation_count"], 0)

    def test_valid_location_that_was_not_retrieved_cannot_be_cited(self):
        """The judge cannot borrow another passage from the same article."""
        not_retrieved = deepcopy(self.passage["metadata"])
        not_retrieved["location"].update(start_char=0, end_char=self.start)
        result = self.check(citations={"[1]": not_retrieved})
        self.assertEqual(result["valid_passage_count"], 1)
        self.assertEqual(result["valid_citation_count"], 0)
        self.assertIn("retrieved", result["citations"][0]["reason"])

    def test_missing_locations_and_dangling_markers_are_explicit_failures(self):
        """Historical article-only mappings do not gain passage-level validity retroactively."""
        flat = {"text": self.passage["text"], "metadata": self.document["metadata"]}
        result = self.check(flat)
        self.assertEqual(result["valid_passage_count"], 0)
        self.assertEqual(result["valid_citation_count"], 0)
        dangling = self.check(citations={"[1]": None, "[0]": self.passage["metadata"]})
        self.assertEqual(dangling["citation_count"], 2)
        self.assertEqual(dangling["valid_citation_count"], 0)

    def test_json_type_changes_do_not_match_original_source_metadata(self):
        """A changed true versus 1 value must not pass Python dictionary-equality shortcuts."""
        self.document["metadata"]["version"] = 1
        passage = deepcopy(self.passage)
        passage["metadata"]["source"] = deepcopy(self.document["metadata"])
        passage["metadata"]["location"]["document_sha256"] = provenance.document_fingerprint(self.document)
        passage["metadata"]["source"]["version"] = True
        self.assertEqual(self.check(passage)["valid_passage_count"], 0)

    def test_empty_retrieval_has_no_invented_perfect_citation_rate(self):
        """An abstention has no locations to validate, rather than a 100% empty-set score."""
        result = provenance.check_locations([], {}, [self.document])
        self.assertEqual(result["passage_count"], 0)
        self.assertIsNone(result["citation_location_valid_rate"])


if __name__ == "__main__":
    unittest.main()
