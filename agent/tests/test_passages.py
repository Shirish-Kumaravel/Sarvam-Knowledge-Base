"""Check exact source locations and metadata preservation without model calls."""

from copy import deepcopy
import unittest

from agent.answering.retrieval import make_passage
from agent.instances.storage import document_hash


class PassageTests(unittest.TestCase):
    """Located retrieval records must identify unchanged source text and metadata."""

    def test_unicode_and_original_line_endings_use_character_offsets(self):
        """Ranges refer to the stored string, rather than UTF-8 bytes or normalized text."""
        body = "Intro\r\nதமிழ் café 🚀: Tuesday.\r\nEnd"
        metadata = {"url": "https://example.com/a", "author": None}
        start = body.index("தமிழ்")
        end = body.index("\r\nEnd")
        passage = make_passage(body, metadata, start, end)
        self.assertEqual(passage["text"], "தமிழ் café 🚀: Tuesday.")
        self.assertEqual(passage["metadata"]["location"], {
            "document_sha256": document_hash(body, metadata), "start_char": start, "end_char": end,
        })
        self.assertEqual(body[start:end], passage["text"])

    def test_arbitrary_source_metadata_is_preserved_without_collisions_or_mutation(self):
        """Derived locations cannot overwrite identically named original metadata keys."""
        metadata = {"source": "Publisher", "location": {"shelf": [None, "A"]}, "custom": {"x": 1}}
        original = deepcopy(metadata)
        original_hash = document_hash("First. Second.", metadata)
        passage = make_passage("First. Second.", metadata, 0, 6)
        self.assertEqual(passage["metadata"]["source"], original)
        self.assertEqual(metadata, original)
        self.assertEqual(document_hash("First. Second.", metadata), original_hash)
        metadata["location"]["shelf"].append("B")
        self.assertEqual(passage["metadata"]["source"], original)

    def test_different_passages_share_a_document_version_but_not_a_location(self):
        """Two regions of one article remain distinguishable citation targets."""
        first = make_passage("First. Second.", {"url": "same"}, 0, 6)
        second = make_passage("First. Second.", {"url": "same"}, 7, 14)
        self.assertNotEqual(first["metadata"], second["metadata"])
        self.assertEqual(first["metadata"]["location"]["document_sha256"],
                         second["metadata"]["location"]["document_sha256"])
        changed = make_passage("First. Revised.", {"url": "same"}, 0, 6)
        self.assertNotEqual(first["metadata"]["location"]["document_sha256"],
                            changed["metadata"]["location"]["document_sha256"])

    def test_invalid_ranges_and_metadata_are_rejected(self):
        """Do not publish empty, out-of-bounds, or coerced passage locations."""
        for start, end in ((-1, 2), (0, 0), (2, 1), (0, 5), (True, 2), (0, 1.5)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                make_passage("text", {}, start, end)
        with self.assertRaises(ValueError):
            make_passage(None, {}, 0, 1)
        with self.assertRaises(ValueError):
            make_passage("text", {"invalid": float("nan")}, 0, 1)


if __name__ == "__main__":
    unittest.main()
