"""Exercise standalone hierarchical retrieval without model or provider access.

The source database, hierarchy index, lexical search and final citation spans
are real temporary artifacts. A deterministic section-preparation fixture and
tiny token encoder replace the expensive preparation/model boundaries. These
checks protect explicit preparation, source freshness and unchanged baselines.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import re
import sqlite3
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
    hierarchical as method,
    late_interaction_mlateon,
)
from agent.instances.storage import document_hash, source_summary
from agent.tests.test_late_interaction_mlateon import FakeEncoder


class WordTokenizer:
    """Provide predictable local token counts without loading a real tokenizer."""

    def encode(self, text):
        """Keep the same encode(...).ids boundary as the production tokenizer."""
        return SimpleNamespace(ids=list(range(len(re.findall(r"\S+", text)))))


class HierarchicalMethodTests(unittest.TestCase):
    """Verify a separately prepared hierarchy through its public retrieval API."""

    def setUp(self):
        """Create an isolated source store and forbid all provider/model loading."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        self.tokenizer = WordTokenizer()
        encoder_patch = patch.object(late_interaction_mlateon, "_get_encoder",
                                     return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)
        tokenizer_patch = patch.object(method, "_get_tokenizer", return_value=self.tokenizer)
        tokenizer_patch.start()
        self.addCleanup(tokenizer_patch.stop)
        provider_patch = patch("llm_provider.call_llm",
                               side_effect=AssertionError("Unexpected provider call"))
        self.provider = provider_patch.start()
        self.addCleanup(provider_patch.stop)
        section_patch = patch.object(method.preparation, "prepare_sections",
                                     side_effect=self._prepared_sources)
        self.preparer = section_patch.start()
        self.addCleanup(section_patch.stop)
        late_interaction_mlateon._load_index.cache_clear()
        self.addCleanup(late_interaction_mlateon._load_index.cache_clear)
        self.index_path = self.agent.path / "retrieval/hierarchical/index.sqlite3"

    def _prepared_sources(self, instance_path, *, settings):
        """Return exact paragraph sections from current sources without reading labels."""
        source_path = Path(instance_path) / "source.sqlite3"
        with closing(sqlite3.connect(source_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            summary = source_summary(db)
            articles = []
            for document in db.execute(
                    "SELECT docid,document_sha256,body,metadata FROM documents ORDER BY docid"):
                body = document["body"]
                sections = []
                # This fixture makes boundaries obvious; production generation
                # and its source-grounding checks have their own focused tests.
                matches = re.finditer(r"[^\n]+(?:\n|$)", body) if body.strip() else []
                for number, match in enumerate(matches, 1):
                    sections.append({
                        "section_id": f"{document['docid']}/section-{number:06d}",
                        "label": f"Section {number}",
                        "description": "GENERATED-DESCRIPTION-ONLY " +
                                       " ".join(match.group().split()[:12]),
                        "start_char": match.start(), "end_char": match.end(),
                    })
                articles.append({
                    "docid": document["docid"], "document_sha256": document["document_sha256"],
                    "body": body, "metadata": json.loads(document["metadata"]),
                    "sections": sections,
                })
        return {
            **summary, "articles": articles,
            "preparation": {
                "model_calls": 0, "input_tokens": 0, "output_tokens": 0,
                "unknown_input_usage_calls": 0, "unknown_output_usage_calls": 0,
                "elapsed_seconds": 0.0, "reused_work_units": 0,
                "prepared_work_units": len(articles),
            },
        }

    def _snapshot(self, directory):
        """Detect changed bytes, timestamps or additional published artifacts."""
        return {str(path.relative_to(directory)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in directory.rglob("*") if path.is_file()}

    def _ingest_examples(self):
        """Use two articles with visibly different text and arbitrary source metadata."""
        documents = [
            {"body": "comet observations are confirmed.\nstone catalog is updated.\n",
             "metadata": {"url": "https://example.test/first", "title": "Observations",
                          "source": "Publisher A", "nested": {"values": [None, 7]}}},
            {"body": "A laboratory acquired a stone sample.\ncomet measurements continue.\n",
             "metadata": {"url": "https://example.test/second", "title": "Laboratory",
                          "published_at": "2023-11-01", "author": None}},
        ]
        self.agent.ingest(documents)
        return documents

    def test_explicit_preparation_reuses_complete_index_without_regenerating_sections(self):
        """Repeated preparation and queries reuse source-derived files and section vectors."""
        documents = self._ingest_examples()
        source_before = (self.agent.path / "source.sqlite3").read_bytes()
        prepared = method.prepare(self.agent.path)
        self.assertEqual(prepared["method"], "hierarchical")
        self.assertFalse(prepared["reused"])
        self.assertEqual(prepared["document_count"], 2)
        self.assertTrue(self.index_path.is_file())
        self.assertEqual(prepared["corpus_fingerprint"], self.agent.corpus_fingerprint)
        before = self._snapshot(self.index_path.parent)
        passage_calls = deepcopy(self.encoder.passage_calls)
        with patch.object(method.preparation, "prepare_sections",
                          side_effect=AssertionError("Unexpected regeneration")):
            self.assertTrue(method.prepare(self.agent.path)["reused"])
            hits = method.retrieve("comet", self.agent.path)
        self.assertTrue(hits)
        originals = {item["metadata"]["url"]: item for item in documents}
        for hit in hits:
            source = hit["metadata"]["source"]
            location = hit["metadata"]["location"]
            original = originals[source["url"]]
            self.assertEqual(source, original["metadata"])
            self.assertEqual(hit["text"], original["body"][location["start_char"]:location["end_char"]])
            self.assertEqual(location["document_sha256"],
                             document_hash(original["body"], original["metadata"]))
            self.assertNotIn("GENERATED-DESCRIPTION-ONLY", hit["text"])
        self.assertEqual(self._snapshot(self.index_path.parent), before)
        self.assertEqual((self.agent.path / "source.sqlite3").read_bytes(), source_before)
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.provider.assert_not_called()

    def test_retrieve_requires_preparation_and_refuses_changed_sources(self):
        """Retrieval never silently builds representations, including after new ingestion."""
        self._ingest_examples()
        with self.assertRaises((ValueError, FileNotFoundError)):
            method.retrieve("comet", self.agent.path)
        self.preparer.assert_not_called()
        method.prepare(self.agent.path)
        before_index = self._snapshot(self.index_path.parent)
        before_calls = deepcopy(self.encoder.passage_calls)
        self.agent.ingest([{"body": "A new comet discovery.", "metadata": {"url": "new"}}])
        with self.assertRaises(ValueError):
            method.retrieve("comet", self.agent.path)
        self.assertEqual(self._snapshot(self.index_path.parent), before_index)
        self.assertEqual(self.encoder.passage_calls, before_calls)
        self.assertEqual(self.encoder.query_calls, [])
        refreshed = method.prepare(self.agent.path)
        self.assertFalse(refreshed["reused"])
        self.assertEqual(refreshed["document_count"], 3)
        self.assertTrue(method.retrieve("comet", self.agent.path))
        self.provider.assert_not_called()

    def test_new_method_does_not_change_selected_default_or_existing_component_indexes(self):
        """An experimental preparation cannot switch ordinary agents or rewrite baselines."""
        self._ingest_examples()
        selected = workflow.retrieve
        default_record = self.agent.prepare_search()
        baseline_paths = [self.agent.path / "retrieval/bm25_capped_128",
                          self.agent.path / "retrieval/late_interaction_mlateon"]
        before = [self._snapshot(path) for path in baseline_paths]
        method.prepare(self.agent.path)
        with patch.object(bm25_capped_128, "retrieve", side_effect=AssertionError("Unexpected BM25 query")), \
                patch.object(late_interaction_mlateon, "retrieve",
                             side_effect=AssertionError("Unexpected passage-retriever query")):
            self.assertTrue(method.retrieve("comet", self.agent.path))
        self.assertEqual([self._snapshot(path) for path in baseline_paths], before)
        self.assertIs(workflow.retrieve, selected)
        self.assertEqual(self.agent.prepare_search()["method"], default_record["method"])
        self.assertEqual([self._snapshot(path) for path in baseline_paths], before)

    def test_model_identity_changes_are_rejected_before_query_encoding(self):
        """A completed hierarchy cannot be searched with incompatible token vectors."""
        self._ingest_examples()
        method.prepare(self.agent.path)
        before = self._snapshot(self.index_path.parent)
        self.encoder.identity = {**self.encoder.identity, "revision": "different-model"}
        with self.assertRaises(ValueError):
            method.retrieve("comet", self.agent.path)
        self.assertEqual(self.encoder.query_calls, [])
        self.assertEqual(self._snapshot(self.index_path.parent), before)
        self.provider.assert_not_called()

    def test_sources_changed_during_preparation_do_not_replace_previous_index(self):
        """An unstable source snapshot leaves the previous completed artifact untouched."""
        self._ingest_examples()
        method.prepare(self.agent.path)
        before = (self.index_path.read_bytes(), self.index_path.stat().st_mtime_ns)
        self.agent.ingest([{"body": "first new article", "metadata": {"url": "first-new"}}])

        def prepare_then_change_sources(instance_path, *, settings):
            """Simulate ingestion completing while descriptions are being prepared."""
            prepared = self._prepared_sources(instance_path, settings=settings)
            self.agent.ingest([{"body": "later new article", "metadata": {"url": "later-new"}}])
            return prepared

        self.preparer.side_effect = prepare_then_change_sources
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.assertEqual((self.index_path.read_bytes(), self.index_path.stat().st_mtime_ns), before)
        self.assertEqual(list(self.index_path.parent.glob(".index-*")), [])
        self.provider.assert_not_called()

    def test_tampered_section_ranges_never_return_clipped_or_invented_source_text(self):
        """A saved section extending past its source body fails before an answer call."""
        self._ingest_examples()
        method.prepare(self.agent.path)
        source_before = (self.agent.path / "source.sqlite3").read_bytes()
        with closing(sqlite3.connect(self.index_path)) as database:
            with database:
                database.execute("UPDATE sections SET end_char = 999999")
        with self.assertRaises(ValueError):
            method.retrieve("comet", self.agent.path)
        self.assertEqual((self.agent.path / "source.sqlite3").read_bytes(), source_before)
        self.provider.assert_not_called()

    def test_output_limits_apply_to_unique_original_sections_across_articles(self):
        """Many matching sections retain the declared article/section/context allowances."""
        documents = [{"body": "".join(f"comet article {article} section {section}.\n"
                                     for section in range(12)),
                      "metadata": {"url": f"article-{article}", "title": f"Article {article}"}}
                     for article in range(10)]
        self.agent.ingest(documents)
        method.prepare(self.agent.path)
        hits = method.retrieve("comet", self.agent.path)
        self.assertTrue(hits)
        counts = Counter(hit["metadata"]["location"]["document_sha256"] for hit in hits)
        self.assertLessEqual(len(counts), 6)
        self.assertLessEqual(max(counts.values()), 5)
        identities = [(hit["metadata"]["location"]["document_sha256"],
                       hit["metadata"]["location"]["start_char"],
                       hit["metadata"]["location"]["end_char"]) for hit in hits]
        self.assertEqual(len(identities), len(set(identities)))
        # Source text alone cannot exceed a budget that also includes prompt,
        # question, source metadata and JSON formatting.
        self.assertLessEqual(sum(len(self.tokenizer.encode(hit["text"]).ids) for hit in hits),
                             method.SETTINGS["max_input_tokens"])
        self.provider.assert_not_called()

    def test_context_budget_includes_prompt_and_metadata_not_only_source_text(self):
        """Oversized evidence candidates are dropped whole to keep the full request bounded."""
        section = " ".join(["comet"] * 250)
        self.agent.ingest([
            {"body": "".join(f"{section} article-{article}-section-{number}.\n"
                             for number in range(8)),
             "metadata": {"url": f"article-{article}", "title": "comet " * 100}}
            for article in range(6)
        ])
        method.prepare(self.agent.path)
        hits = method.retrieve("comet", self.agent.path)
        self.assertTrue(hits)
        self.assertLess(len(hits), 6 * 5)
        request = build_messages(build_context("comet", hits))
        request_size = len(self.tokenizer.encode(json.dumps(request, ensure_ascii=False)).ids)
        self.assertLessEqual(request_size, method.SETTINGS["max_input_tokens"])
        for hit in hits:
            # Every selected section is complete; fitting the allowance must
            # never silently trim evidence or change its citation end offset.
            self.assertEqual(hit["text"].count("comet"), 250)
            self.assertTrue(hit["text"].endswith(".\n"))
        self.provider.assert_not_called()

    def test_query_allowance_changes_reuse_same_index_and_vectors(self):
        """Changing selection limits reuses preparation while changing returned evidence."""
        self.agent.ingest([
            {"body": "".join(f"comet article {article} section {number}.\n"
                             for number in range(8)),
             "metadata": {"url": f"article-{article}", "title": f"Article {article}"}}
            for article in range(5)
        ])
        method.prepare(self.agent.path)
        before = (self.index_path.read_bytes(), self.index_path.stat().st_mtime_ns)
        passage_calls = deepcopy(self.encoder.passage_calls)
        with patch.dict(method.SETTINGS, {"max_sections_per_article": 3, "max_articles": 2}), \
                patch.object(method.preparation, "prepare_sections",
                             side_effect=AssertionError("Allowances must not regenerate sections")):
            reused = method.prepare(self.agent.path)
            self.assertTrue(reused["reused"])
            self.assertEqual(reused["settings"]["max_articles"], 2)
            self.assertEqual(reused["settings"]["max_sections_per_article"], 3)
            hits = method.retrieve("comet", self.agent.path)
        self.assertTrue(hits)
        counts = Counter(hit["metadata"]["location"]["document_sha256"] for hit in hits)
        self.assertEqual(len(counts), 2)
        self.assertEqual(set(counts.values()), {3})
        self.assertEqual((self.index_path.read_bytes(), self.index_path.stat().st_mtime_ns), before)
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.provider.assert_not_called()

    def test_long_directory_parts_keep_all_entries_and_vote_once_using_best_part(self):
        """Directory packing preserves every entry without turning a long article into extra votes."""
        metadata = {"url": "packed", "title": "MetadataTitle"}
        first_body = "".join(
            f"uniqueentry{number} comet " + "evidence " * 80 + f"end{number}.\n"
            for number in range(8)
        )
        second_body = "competitor stone " + "original " * 80 + "complete.\n"
        documents = [{"body": first_body, "metadata": metadata},
                     {"body": second_body, "metadata": {"url": "short", "title": "Other"}}]
        self.agent.ingest(documents)
        with patch.dict(method.SETTINGS, {"encoder_max_tokens": 25}):
            prepared = method.prepare(self.agent.path)
            inputs = [text for batch in self.encoder.passage_calls for text in batch]
            prefix = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
            parts = [text for text in inputs if text.startswith(prefix)]
            self.assertGreater(len(parts), 1)
            for number in range(8):
                entry = f"Section {number + 1}: GENERATED-DESCRIPTION-ONLY uniqueentry{number}"
                self.assertEqual(sum(entry in part for part in parts), 1)
            self.assertTrue(all(len(self.tokenizer.encode("[D] " + part).ids) <= 25
                                for part in parts))
            self.assertGreater(prepared["vector_count"],
                               prepared["document_count"] + prepared["section_count"])

            loaded = method.index.load_index(self.agent.path)
            # Several 0.4-scoring parts must not beat one 0.7-scoring part
            # through summation or duplicate article votes.
            scores = [0.4 if kind == "article" and node == "doc-000001" else
                      0.7 if kind == "article" else 0.0
                      for kind, node in loaded["vector_keys"]]
            with patch.dict(method.SETTINGS, {"node_weights": {"bm25": 0.0, "mlateon": 1.0}}), \
                    patch.object(self.encoder, "score", return_value=scores):
                directories, _ = method.index.rank_nodes(
                    "comet", self.agent.path, loaded, self.encoder, method.SETTINGS)
                self.assertEqual(directories, ["doc-000002", "doc-000001"])
                hits = method.retrieve("comet", self.agent.path)
        self.assertTrue(hits)
        originals = {document["metadata"]["url"]: document for document in documents}
        for hit in hits:
            original = originals[hit["metadata"]["source"]["url"]]
            location = hit["metadata"]["location"]
            self.assertEqual(hit["text"],
                             original["body"][location["start_char"]:location["end_char"]])
            # Evidence is longer than the artificial encoder allowance and
            # remains whole. Only the navigation representation was packed.
            self.assertGreater(len(self.tokenizer.encode(hit["text"]).ids), 25)
            self.assertTrue(hit["text"].endswith(".\n"))
        self.provider.assert_not_called()

    def test_empty_and_blank_sources_return_no_evidence_and_never_take_article_slots(self):
        """Metadata-only sources remain stored but cannot crowd real articles out of retrieval."""
        empty = method.prepare(self.agent.path)
        self.assertEqual(empty["document_count"], 0)
        self.assertEqual(method.retrieve("comet", self.agent.path), [])
        blank_documents = [{"body": "" if number % 2 == 0 else "\n\t \n",
                            "metadata": {"url": f"blank-{number}", "title": "comet"}}
                           for number in range(40)]
        real_documents = [{"body": "comet discovery is confirmed.\n",
                           "metadata": {"url": f"real-{number}", "title": "Archive"}}
                          for number in range(6)]
        self.agent.ingest(blank_documents)
        blank = method.prepare(self.agent.path)
        self.assertEqual((blank["document_count"], blank["section_count"]), (40, 0))
        self.assertEqual(method.retrieve("comet", self.agent.path), [])
        self.agent.ingest(real_documents)
        before = (self.agent.path / "source.sqlite3").read_bytes()
        prepared = method.prepare(self.agent.path)
        self.assertEqual((prepared["document_count"], prepared["section_count"]), (46, 6))
        hits = method.retrieve("comet", self.agent.path)
        self.assertEqual(len(hits), 6)
        self.assertEqual({hit["metadata"]["source"]["url"] for hit in hits},
                         {document["metadata"]["url"] for document in real_documents})
        self.assertEqual((self.agent.path / "source.sqlite3").read_bytes(), before)
        self.provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
