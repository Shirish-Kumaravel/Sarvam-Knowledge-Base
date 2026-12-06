"""Check general metadata fields while keeping source text and embeddings intact.

These tests use real temporary source/FTS/index files and a tiny fake mLateOn
encoder. They exercise title/publisher matching, fixed field weights, atomic
publication and unchanged raw-ranking/final-context limits without model calls.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from agent import create_instance
from agent.answering.retrieval import (
    bm25_capped_128, dense_qwen, hybrid_bm25_mlateon, hybrid_rrf,
    hybrid_field_bm25_mlateon as method, late_interaction_mlateon,
)
from agent.instances.storage import document_hash
from agent.tests.test_late_interaction_mlateon import FakeEncoder


class FieldAwareHybridTests(unittest.TestCase):
    """Isolate one source collection, both reusable indexes and its new word index."""

    def setUp(self):
        """Replace only expensive neural execution, keeping storage and ranking real."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        replacement = patch.object(late_interaction_mlateon, "_get_encoder", return_value=self.encoder)
        replacement.start()
        self.addCleanup(replacement.stop)
        for function in (late_interaction_mlateon._load_index, hybrid_bm25_mlateon._check_alignment):
            function.cache_clear()
            self.addCleanup(function.cache_clear)
        # Cache names can differ for a field-index check; clear every declared
        # alignment cache without depending on the field builder's internals.
        for name in ("_check_alignment", "_check_field_alignment"):
            function = getattr(method, name, None)
            if function is not None and hasattr(function, "cache_clear"):
                function.cache_clear()
                self.addCleanup(function.cache_clear)

    def _prepare_components(self, documents):
        """Build fixture representations before testing the field-aware method."""
        self.agent.ingest(documents)
        bm25_capped_128.prepare(self.agent.path)
        late_interaction_mlateon.prepare(self.agent.path)

    def _field_path(self):
        """Locate only this experiment's derived FTS database."""
        return method._index_paths(self.agent.path)[0]

    def _snapshot(self, *, exclude_field=False):
        """Detect changed bytes, timestamps or new files in the temporary instance."""
        field_dir = self._field_path().parent
        return {str(path.relative_to(self.agent.path)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in self.agent.path.rglob("*")
                if path.is_file() and not (exclude_field and path.is_relative_to(field_dir))}

    def test_metadata_fields_match_without_body_terms_and_preserve_returned_sources(self):
        """Title/publisher are searchable, but returned evidence stays the exact body slice."""
        body = "\r\n " + "comet stone " * 150 + "தமிழ்\r\n"
        metadata = {"title": "TitleOnly café", "source": "PublisherOnly",
                    "author": "AuthorOnly", "published_at": "DateOnly",
                    "nested": {"values": [None, 7]}}
        self._prepare_components([{"body": body, "metadata": metadata}])
        untouched = self._snapshot(exclude_field=True)
        passage_calls = deepcopy(self.encoder.passage_calls)
        prepared = method.prepare(self.agent.path)
        self.assertEqual(prepared["method"], "hybrid_field_bm25_mlateon")
        self.assertEqual(prepared["settings"]["indexed_fields"], ["body", "title", "publisher"])
        self.assertEqual(prepared["settings"]["embedded_fields"], ["body"])
        for query in ("TitleOnly", "PublisherOnly", "cafe"):
            with self.subTest(query=query):
                self.assertEqual(len(method._rank_bm25(query, self.agent.path)), 3)
                self.assertNotIn(query.lower(), body.lower())
        self.assertEqual(method._rank_bm25("AuthorOnly", self.agent.path), [])
        self.assertEqual(method._rank_bm25("DateOnly", self.agent.path), [])
        hits = method.retrieve("PublisherOnly", self.agent.path)
        self.assertEqual(len(hits), 3)
        for hit in hits:
            location = hit["metadata"]["location"]
            self.assertEqual(hit["text"], body[location["start_char"]:location["end_char"]])
            self.assertEqual(hit["metadata"]["source"], metadata)
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(self._snapshot(exclude_field=True), untouched)

    def test_fixed_field_weights_promote_metadata_matches_without_per_query_rules(self):
        """Equal-length rows show the agreed twofold title/publisher hit contribution."""
        self._prepare_components([
            {"body": "stone filler", "metadata": {"title": "quasar", "source": "News", "url": "title"}},
            {"body": "quasar filler", "metadata": {"title": "stone", "source": "News", "url": "body"}},
            {"body": "stone filler", "metadata": {"title": "stone", "source": "quasar", "url": "publisher"}},
        ])
        method.prepare(self.agent.path)
        self.assertEqual(method.SETTINGS["field_weights"], {"body": 1.0, "title": 2.0, "publisher": 2.0})
        rows = method._rank_bm25("quasar", self.agent.path)
        self.assertEqual([row[0] for row in rows], ["doc-000001", "doc-000003", "doc-000002"])
        # The old body-only index remains available and cannot match the two
        # metadata-only records. This is a changed signal, not a new query rule.
        with closing(sqlite3.connect(self.agent.path / "retrieval/bm25_capped_128/index.sqlite3")) as db:
            old = db.execute("SELECT docid FROM passages WHERE passages MATCH 'quasar'").fetchall()
        self.assertEqual(old, [("doc-000002",)])
        self.assertEqual(method.SETTINGS["weights"], {"bm25": 2.0, "mlateon": 1.0})
        self.assertEqual(tuple(method.SETTINGS[key] for key in
                               ("passage_words", "overlap_words", "candidate_pool_per_method",
                                "rrf_k", "top_k", "max_passages_per_article")),
                         (128, 32, 100, 10, 16, 6))

    def test_missing_or_nonstring_metadata_fields_are_blank_only_in_search_index(self):
        """Arbitrary source metadata is preserved and is never coerced into indexed text."""
        documents = [
            {"body": "comet", "metadata": {}},
            {"body": "stone", "metadata": {"title": None, "source": 7}},
            {"body": "acquired", "metadata": {"title": ["HiddenTitle"], "source": {"name": "HiddenPublisher"}}},
        ]
        self._prepare_components(documents)
        method.prepare(self.agent.path)
        with closing(sqlite3.connect(self._field_path())) as db:
            rows = db.execute("SELECT body,title,publisher FROM passages ORDER BY rowid").fetchall()
        self.assertEqual(rows, [(doc["body"], "", "") for doc in documents])
        self.assertEqual(method._rank_bm25("HiddenTitle HiddenPublisher", self.agent.path), [])
        hits = method.retrieve("anything", self.agent.path)
        self.assertEqual([hit["metadata"]["source"] for hit in hits], [doc["metadata"] for doc in documents])

    def test_preparation_reuses_only_new_word_index_and_never_rebuilds_embeddings(self):
        """Repeated preparation/querying changes no persisted source or representation bytes."""
        self._prepare_components([{"body": "comet " * 300,
                                   "metadata": {"title": "Comet", "source": "News"}}])
        old_before = self._snapshot(exclude_field=True)
        method.prepare(self.agent.path)
        before = self._snapshot()
        calls = deepcopy(self.encoder.passage_calls)
        with patch.object(bm25_capped_128, "prepare", side_effect=AssertionError("Unexpected old index build")), \
                patch.object(late_interaction_mlateon, "prepare", side_effect=AssertionError("Unexpected embeddings")), \
                patch.object(dense_qwen, "_get_encoder", side_effect=AssertionError("Unexpected Qwen")), \
                patch.object(hybrid_rrf, "prepare", side_effect=AssertionError("Unexpected old hybrid")), \
                patch("llm_provider.call_llm", side_effect=AssertionError("Unexpected model API")):
            method.prepare(self.agent.path)
            method.retrieve("comet", self.agent.path)
        self.assertEqual(self._snapshot(), before)
        self.assertEqual(self._snapshot(exclude_field=True), old_before)
        self.assertEqual(self.encoder.passage_calls, calls)
        self.assertEqual(self.encoder.query_calls, ["comet"])

    def test_rows_keep_exact_baseline_windows_and_both_raw_candidate_limits(self):
        """Repeated metadata never changes passage boundaries or applies a premature cap."""
        self._prepare_components([
            {"body": "comet " * (128 + 96 * 119), "metadata": {"title": "TitleOnly", "source": "News"}},
            {"body": "stone " * 128, "metadata": {"title": "Other", "source": "News"}},
        ])
        method.prepare(self.agent.path)
        with closing(sqlite3.connect(self._field_path())) as db:
            new = db.execute("SELECT docid,start_char,end_char,body FROM passages ORDER BY rowid").fetchall()
        with closing(sqlite3.connect(self.agent.path / "retrieval/bm25_capped_128/index.sqlite3")) as db:
            old = db.execute("SELECT docid,start_char,end_char,text FROM passages ORDER BY rowid").fetchall()
        self.assertEqual(new, old)
        for rows in (method._rank_bm25("TitleOnly", self.agent.path),
                     method._rank_mlateon("comet", self.agent.path)):
            self.assertEqual(len(rows), 100)
            self.assertEqual(len(set(rows)), 100)
            self.assertEqual(len({row[0] for row in rows}), 1)
        self.assertEqual(self.encoder.score_calls, [121])

    def test_failed_field_build_keeps_previous_complete_index_and_old_inputs(self):
        """An interrupted SQLite build cannot replace the previous published field index."""
        self._prepare_components([{"body": "comet", "metadata": {"title": "old"}}])
        method.prepare(self.agent.path)
        field_before = (self._field_path().read_bytes(), self._field_path().stat().st_mtime_ns)
        self._prepare_components([{"body": "stone", "metadata": {"source": "new"}}])
        old_before = self._snapshot(exclude_field=True)
        original = method._field_rows

        def fail_after_first_row(*args, **kwargs):
            """Insert valid partial work before simulating a field-preparation interruption."""
            rows = iter(original(*args, **kwargs))
            yield next(rows)
            raise RuntimeError("simulated field build interruption")

        with patch.object(method, "_field_rows", side_effect=fail_after_first_row):
            with self.assertRaisesRegex(RuntimeError, "simulated field build interruption"):
                method.prepare(self.agent.path)
        self.assertEqual((self._field_path().read_bytes(), self._field_path().stat().st_mtime_ns), field_before)
        self.assertEqual(self._snapshot(exclude_field=True), old_before)
        self.assertEqual(list(self._field_path().parent.glob(".index-*")), [])

    def test_missing_stale_or_changed_model_components_fail_without_new_word_index(self):
        """Source/model changes require explicit component preparation before this method runs."""
        self.agent.ingest([{"body": "comet", "metadata": {}}])
        before = self._snapshot()
        with self.assertRaises((ValueError, FileNotFoundError)):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        bm25_capped_128.prepare(self.agent.path)
        before = self._snapshot()
        with self.assertRaises((ValueError, FileNotFoundError)):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        late_interaction_mlateon.prepare(self.agent.path)
        self.encoder.identity = {**self.encoder.identity, "revision": "changed"}
        before = self._snapshot()
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        self.encoder.identity["revision"] = "test-v1"
        self.agent.ingest([{"body": "stone", "metadata": {}}])
        before = self._snapshot()
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)

    def test_final_results_still_keep_sixteen_unique_passages_and_cap_six(self):
        """Global field scores do not change the common final-context contract."""
        documents = [{"body": "comet " * (128 + 96 * 19),
                      "metadata": {"url": "crowded", "title": "Comet", "source": "News"}}]
        documents += [{"body": "comet " * 128,
                       "metadata": {"url": f"other-{i}", "source": "News"}} for i in range(12)]
        self._prepare_components(documents)
        hits = method.retrieve("comet", self.agent.path)
        locations = [hit["metadata"]["location"] for hit in hits]
        self.assertEqual(len(hits), 16)
        self.assertEqual(max(Counter(row["document_sha256"] for row in locations).values()), 6)
        self.assertEqual(len({(r["document_sha256"], r["start_char"], r["end_char"]) for r in locations}), 16)

    def test_changed_field_metadata_or_locations_are_rejected_without_rewriting_inputs(self):
        """An intact identity record cannot hide altered searchable source information."""
        self._prepare_components([{"body": "comet stone", "metadata": {"title": "Original", "source": "News"}}])
        method.prepare(self.agent.path)
        with closing(sqlite3.connect(self._field_path())) as db:
            with db:
                db.execute("UPDATE passages SET title='Wrong source title' WHERE rowid=1")
        before = self._snapshot()
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)
        with closing(sqlite3.connect(self._field_path())) as db:
            with db:
                db.execute("UPDATE passages SET title='Original', start_char=1 WHERE rowid=1")
        before = self._snapshot()
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)

    def test_blank_and_invalid_questions_stop_before_preparation(self):
        """Input validation does not create an index or load a model unnecessarily."""
        with patch.object(method, "prepare", side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(method.retrieve(" \n ", self.agent.path), [])
            for question in (None, 7, ["comet"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    method.retrieve(question, self.agent.path)
        self._prepare_components([])
        self.assertEqual(method.prepare(self.agent.path)["passage_count"], 0)
        self.assertEqual(method.retrieve("anything", self.agent.path), [])
        self.assertEqual(self.encoder.query_calls, [])


if __name__ == "__main__":
    unittest.main()
