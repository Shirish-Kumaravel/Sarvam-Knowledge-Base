"""Check the lexical hierarchy with real source/index files and no model access.

These tests exercise explicit preparation, word matching, parent expansion and
bounded original-source evidence. All generation and embedding entry points
are forbidden. A tiny local token counter replaces tokenizer-file loading so
the suite needs neither downloaded model assets nor a graphics processor.
"""

from collections import Counter
from pathlib import Path
import json
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent import create_instance
from agent.answering import workflow
from agent.answering.context import build_context
from agent.answering.prompts import build_messages
from agent.answering.retrieval import (
    bm25_capped_128,
    hierarchical_lexical as method,
)
from agent.instances.storage import document_hash


class WordTokenizer:
    """Count request words deterministically without opening any model assets."""

    def encode(self, text):
        """Expose the same encode(...).ids boundary as the selected local tokenizer."""
        return SimpleNamespace(ids=list(range(len(re.findall(r"\S+", text)))))


class LexicalHierarchyTests(unittest.TestCase):
    """Exercise a separately prepared lexical surface through the common retrieval API."""

    def setUp(self):
        """Use an isolated instance and fail immediately on any model/provider access."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.tokenizer = WordTokenizer()
        tokenizer_patch = patch.object(method, "_get_tokenizer", return_value=self.tokenizer)
        tokenizer_patch.start()
        self.addCleanup(tokenizer_patch.stop)
        for target in ("llm_provider.call_llm",
                       "agent.answering.retrieval.late_interaction_mlateon._get_encoder",
                       "agent.answering.retrieval.dense_qwen._get_encoder"):
            blocked = patch(target, side_effect=AssertionError("Lexical retrieval must not call a model"))
            blocked.start()
            self.addCleanup(blocked.stop)
        self.index_dir = self.agent.path / "retrieval/hierarchical_lexical"
        self.index_path = self.index_dir / "index.sqlite3"

    def _snapshot(self, directory):
        """Detect rewritten bytes, timestamps or additional persisted artifacts."""
        return {str(path.relative_to(directory)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in directory.rglob("*") if path.is_file()}

    def _request_tokens(self, question, passages):
        """Count the complete shared answering request, including instructions and metadata."""
        messages = build_messages(build_context(question, passages))
        return len(self.tokenizer.encode(json.dumps(messages, ensure_ascii=False)).ids)

    def _assert_original_passages(self, passages, originals):
        """Verify exact Unicode offsets, untouched metadata and nonrepeated source characters."""
        documents = {document["metadata"]["url"]: document for document in originals}
        ranges = {}
        for passage in passages:
            source = passage["metadata"]["source"]
            location = passage["metadata"]["location"]
            document = documents[source["url"]]
            self.assertEqual(source, document["metadata"])
            start, end = location["start_char"], location["end_char"]
            self.assertEqual(passage["text"], document["body"][start:end])
            self.assertTrue(passage["text"])
            self.assertEqual(location["document_sha256"],
                             document_hash(document["body"], document["metadata"]))
            previous = ranges.setdefault(location["document_sha256"], [])
            self.assertFalse(any(start < old_end and old_start < end
                                 for old_start, old_end in previous))
            previous.append((start, end))

    def _many_sections(self, article_count=8):
        """Provide long articles whose repeated matches would exceed unbounded context."""
        return [
            {"body": "\n\n".join(
                f"quasaranchor article{article} section{section}. " + "evidence " * 547
                for section in range(8)),
             "metadata": {"url": f"https://example.test/article-{article}",
                          "title": f"Article {article}", "source": "Fixture News"}}
            for article in range(article_count)
        ]

    def test_preparation_reuses_index_and_returns_full_parent_with_exact_unicode_metadata(self):
        """A matching small leaf supplies its coherent parent without source rewriting."""
        body = "\r\n café தமிழ் 😀 " + "ordinary " * 220 + "quasaranchor is confirmed.\r\n"
        document = {"body": body,
                    "metadata": {"url": "https://example.test/unicode", "title": "Source",
                                 "author": None, "nested": {"items": [None, 7, "தமிழ்"]}}}
        self.agent.ingest([document])
        source_before = (self.agent.path / "source.sqlite3").read_bytes()
        prepared = method.prepare(self.agent.path)
        self.assertEqual(prepared["method"], "hierarchical_lexical")
        self.assertFalse(prepared["reused"])
        self.assertEqual(prepared["document_count"], 1)
        self.assertEqual(prepared["corpus_fingerprint"], self.agent.corpus_fingerprint)
        self.assertTrue(self.index_path.is_file())
        before = self._snapshot(self.index_dir)
        hits = method.retrieve("quasaranchor", self.agent.path)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["text"], body)
        self._assert_original_passages(hits, [document])
        self.assertTrue(method.prepare(self.agent.path)["reused"])
        self.assertEqual(self._snapshot(self.index_dir), before)
        self.assertEqual((self.agent.path / "source.sqlite3").read_bytes(), source_before)

    def test_late_matching_region_is_searchable_without_returning_document_beginning(self):
        """A distinctive clue far into a long article retrieves that region and its context."""
        sections = [f"Opening section {number}. " + "background " * 550
                    for number in range(10)]
        sections.append("The late quasaranchor discovery confirms the measurement. " + "detail " * 300)
        document = {"body": "\n\n".join(sections),
                    "metadata": {"url": "https://example.test/long"}}
        self.agent.ingest([document])
        method.prepare(self.agent.path)
        hits = method.retrieve("quasaranchor", self.agent.path)
        self.assertTrue(hits)
        self.assertTrue(any("late quasaranchor discovery" in hit["text"] for hit in hits))
        self.assertFalse(any("Opening section 0" in hit["text"] for hit in hits))
        self.assertGreater(hits[0]["metadata"]["location"]["start_char"], 1000)
        self._assert_original_passages(hits, [document])

    def test_missing_and_stale_index_require_explicit_preparation(self):
        """Questions never silently rebuild search data, including after later ingestion."""
        first = {"body": "quasaranchor original report", "metadata": {"url": "first"}}
        self.agent.ingest([first])
        with self.assertRaises((ValueError, FileNotFoundError)):
            method.retrieve("quasaranchor", self.agent.path)
        self.assertFalse(self.index_path.exists())
        method.prepare(self.agent.path)
        before = self._snapshot(self.index_dir)
        second = {"body": "quasaranchor new discovery", "metadata": {"url": "second"}}
        self.agent.ingest([second])
        with self.assertRaises(ValueError):
            method.retrieve("quasaranchor", self.agent.path)
        self.assertEqual(self._snapshot(self.index_dir), before)
        refreshed = method.prepare(self.agent.path)
        self.assertFalse(refreshed["reused"])
        self.assertEqual(refreshed["document_count"], 2)
        hits = method.retrieve("quasaranchor", self.agent.path)
        self.assertEqual({hit["metadata"]["source"]["url"] for hit in hits}, {"first", "second"})
        self._assert_original_passages(hits, [first, second])

    def test_repeated_ingestion_does_not_rebuild_unchanged_representation(self):
        """New batch history does not invalidate an unchanged body/metadata collection."""
        document = {"body": "quasaranchor observation", "metadata": {"url": "repeated"}}
        self.agent.ingest([document])
        method.prepare(self.agent.path)
        before = self._snapshot(self.index_dir)
        self.agent.ingest([document])
        self.assertTrue(method.prepare(self.agent.path)["reused"])
        self.assertEqual(self._snapshot(self.index_dir), before)
        self.assertEqual(len(method.retrieve("quasaranchor", self.agent.path)), 1)

    def test_query_allowances_reuse_index_while_enforcing_article_and_section_limits(self):
        """Changing retrieval budgets changes selection without rebuilding the hierarchy."""
        documents = self._many_sections()
        self.agent.ingest(documents)
        method.prepare(self.agent.path)
        before = self._snapshot(self.index_dir)
        with patch.dict(method.SETTINGS, {"max_articles": 2, "max_sections_per_article": 3}):
            self.assertTrue(method.prepare(self.agent.path)["reused"])
            hits = method.retrieve("quasaranchor", self.agent.path)
        self.assertTrue(hits)
        counts = Counter(hit["metadata"]["location"]["document_sha256"] for hit in hits)
        self.assertEqual(len(counts), 2)
        self.assertEqual(set(counts.values()), {3})
        self.assertEqual(self._snapshot(self.index_dir), before)
        self._assert_original_passages(hits, documents)

    def test_full_request_budget_deduplication_and_six_article_allowance(self):
        """Repeated leaf hits cannot duplicate parent text or exceed the declared request budget."""
        documents = self._many_sections()
        self.agent.ingest(documents)
        method.prepare(self.agent.path)
        hits = method.retrieve("quasaranchor", self.agent.path)
        self.assertTrue(hits)
        counts = Counter(hit["metadata"]["location"]["document_sha256"] for hit in hits)
        self.assertEqual(len(counts), 6)
        self.assertLessEqual(max(counts.values()), 5)
        self.assertLessEqual(self._request_tokens("quasaranchor", hits),
                             method.SETTINGS["max_input_tokens"])
        self.assertLess(len(hits), 6 * 5)
        self._assert_original_passages(hits, documents)

    def test_standalone_method_preserves_default_and_existing_search_artifacts(self):
        """The lexical experiment neither switches normal answering nor touches old indexes."""
        document = {"body": "quasaranchor observation", "metadata": {"url": "existing"}}
        self.agent.ingest([document])
        bm25_capped_128.prepare(self.agent.path)
        vector_dir = self.agent.path / "retrieval/late_interaction_mlateon"
        vector_dir.mkdir()
        # Treat this opaque pre-existing artifact as immutable. The new method
        # must not even need to interpret another method's vector-file format.
        (vector_dir / "index.npz").write_bytes(b"previous-baseline-artifact")
        previous = {name: self._snapshot(self.agent.path / "retrieval" / name)
                    for name in ("bm25_capped_128", "late_interaction_mlateon")}
        selected = workflow.retrieve
        method.prepare(self.agent.path)
        self.assertTrue(method.retrieve("quasaranchor", self.agent.path))
        self.assertIs(workflow.retrieve, selected)
        self.assertEqual(selected.__module__,
                         "agent.answering.retrieval.hybrid_bm25_mlateon")
        self.assertEqual(previous, {name: self._snapshot(self.agent.path / "retrieval" / name)
                                   for name in previous})

    def test_empty_and_blank_sources_cannot_crowd_out_real_evidence(self):
        """Metadata-only articles stay stored but do not consume the six evidence slots."""
        self.assertEqual(method.prepare(self.agent.path)["document_count"], 0)
        self.assertEqual(method.retrieve("quasaranchor", self.agent.path), [])
        blanks = [{"body": "" if number % 2 == 0 else "\n\t \n",
                   "metadata": {"url": f"blank-{number}", "title": "quasaranchor"}}
                  for number in range(40)]
        self.agent.ingest(blanks)
        method.prepare(self.agent.path)
        self.assertEqual(method.retrieve("quasaranchor", self.agent.path), [])
        documents = [{"body": "quasaranchor evidence is confirmed.\n",
                      "metadata": {"url": f"real-{number}", "title": "Archive"}}
                     for number in range(6)]
        self.agent.ingest(documents)
        method.prepare(self.agent.path)
        hits = method.retrieve("quasaranchor", self.agent.path)
        self.assertEqual({hit["metadata"]["source"]["url"] for hit in hits},
                         {document["metadata"]["url"] for document in documents})
        self._assert_original_passages(hits, documents)


if __name__ == "__main__":
    unittest.main()
