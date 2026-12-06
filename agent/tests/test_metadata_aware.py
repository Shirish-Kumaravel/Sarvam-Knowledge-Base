"""Check source-scoped retrieval and balanced selection without learned models.

Temporary source records and real SQLite FTS5 indexes exercise filtering before
candidate limits, original publication days and exact citation coordinates.
The existing deterministic fake encoder replaces only dense model execution;
these tests never use benchmark answers, the GPU or a model API.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from agent import create_instance
from agent.answering.retrieval import bm25_capped_128, dense_qwen
from agent.answering.retrieval import hybrid_rrf, hybrid_rrf_weighted, hybrid_rrf_weighted_k10
from agent.answering.retrieval import metadata_aware as method
from agent.answering.retrieval.metadata_aware import catalogue
from agent.answering.retrieval.metadata_aware.question import publisher_key
from agent.instances.storage import document_hash, read_summary
from agent.tests.test_dense_qwen import FakeEncoder


class BalancedQueueTests(unittest.TestCase):
    """Test allocation among evidence-search queues independently of text matching."""

    def test_each_queue_gets_a_turn_in_its_existing_order(self):
        """One long topical queue must not fill every slot before another queue participates."""
        first = [("a", 0, 5), ("a", 10, 15), ("a", 20, 25)]
        second = [("b", 0, 5), ("b", 10, 15)]
        general = [("c", 0, 5), ("c", 10, 15)]
        queues = [{"label": "first", "rows": first},
                  {"label": "second", "rows": second},
                  {"label": "whole question", "rows": general}]
        before = deepcopy(queues)
        self.assertEqual(method._select_rows(queues),
                         [first[0], second[0], general[0], first[1], second[1], general[1], first[2]])
        self.assertEqual(queues, before)

    def test_duplicate_in_a_second_queue_does_not_waste_that_queues_turn(self):
        """Skip a repeated location and take the next eligible passage from the same queue."""
        shared, later, other = ("a", 0, 10), ("a", 8, 18), ("b", 0, 10)
        queues = [{"rows": [shared, later]}, {"rows": [shared, other]}]
        self.assertEqual(method._select_rows(queues), [shared, other, later])

    def test_article_cap_scans_past_ineligible_rows_and_limits_the_whole_result(self):
        """The allowance is global across queues but applies separately to each article."""
        crowded = [("crowded", number * 10, number * 10 + 5) for number in range(20)]
        others = [(f"article-{number:02}", 0, 5) for number in range(20)]
        queues = [{"rows": crowded + others}, {"rows": crowded + list(reversed(others))}]
        selected = method._select_rows(queues)
        self.assertEqual(len(selected), 16)
        self.assertEqual(len(selected), len(set(selected)))
        self.assertEqual(max(Counter(row[0] for row in selected).values()), 6)
        self.assertEqual(method._select_rows(queues), selected)

    def test_empty_queues_and_short_results_terminate(self):
        """Exhausted queues cannot create duplicates or an infinite fill loop."""
        row = ("only", 0, 5)
        self.assertEqual(method._select_rows([]), [])
        self.assertEqual(method._select_rows([{"rows": []}]), [])
        self.assertEqual(method._select_rows([{"rows": []}, {"rows": [row, row]}]), [row])


class MetadataIndexTests(unittest.TestCase):
    """Exercise real source records and search files while keeping inference offline."""

    def setUp(self):
        """Create an isolated instance with a deterministic four-dimensional encoder."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        encoder_patch = patch.object(dense_qwen, "_get_encoder", return_value=self.encoder)
        encoder_patch.start()
        self.addCleanup(encoder_patch.stop)

    def _prepare_sources(self, documents):
        """Prepare the baseline representations before testing the new read-only searches."""
        self.agent.ingest(documents)
        bm25_capped_128.prepare(self.agent.path)
        dense_qwen.prepare(self.agent.path)
        return method.prepare(self.agent.path)

    def _snapshot_originals(self):
        """Detect source/index replacement, not only changes in returned text."""
        paths = [self.agent.path / "source.sqlite3",
                 self.agent.path / "retrieval/bm25_capped_128/index.sqlite3",
                 self.agent.path / "retrieval/dense_qwen/index.npz"]
        return {str(path.relative_to(self.agent.path)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in paths if path.exists()}

    def _block(self, publisher, text="comet", publication_date=None):
        """Construct a search block without involving parser rules in index tests."""
        return {"text": text, "publisher": publisher, "publisher_key": publisher_key(publisher),
                "publication_date": publication_date, "span": [0, len(text)]}

    def _source_rows(self):
        """Read stored IDs and metadata through an independent read-only connection."""
        path = (self.agent.path / "source.sqlite3").resolve()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
            return [(docid, json.loads(metadata), body) for docid, metadata, body in
                    database.execute("SELECT docid, metadata, body FROM documents ORDER BY docid")]

    def test_publisher_filter_is_applied_before_the_top_hundred_cutoff(self):
        """A low global rank cannot hide the sole useful article within its requested publisher."""
        documents = [{"body": "comet " * 128,
                      "metadata": {"source": "Other News", "url": f"distractor-{number}"}}
                     for number in range(105)]
        documents.append({"body": "comet " + "stone " * 127,
                          "metadata": {"source": "Target News", "url": "target"}})
        self._prepare_sources(documents)
        target = next(docid for docid, metadata, _ in self._source_rows()
                      if metadata["url"] == "target")
        original = self._snapshot_originals()
        global_rows = hybrid_rrf._rank_bm25("comet", self.agent.path)
        self.assertEqual(len(global_rows), 100)
        self.assertNotIn(target, {row[0] for row in global_rows})
        scoped = method._rank_block(self._block("Target News"), self.agent.path)
        self.assertEqual(len(scoped), 1)
        self.assertEqual(scoped[0][0], target)
        self.assertEqual(self._snapshot_originals(), original)

    def test_publication_filter_uses_original_calendar_day_not_utc_or_ingestion_day(self):
        """A timezone conversion must not silently move a source's stated publication day."""
        self._prepare_sources([
            {"body": "comet daylight", "metadata": {"source": "Target News", "url": "wanted",
                                                    "published_at": "2023-12-01T00:30:00+05:30"}},
            {"body": "comet earlier", "metadata": {"source": "Target News", "url": "earlier",
                                                   "published_at": "2023-11-30T23:30:00+00:00"}},
            {"body": "comet undated", "metadata": {"source": "Target News", "url": "undated"}},
        ])
        by_id = {docid: metadata for docid, metadata, _ in self._source_rows()}
        dated = method._rank_block(self._block("Target News", publication_date="2023-12-01"),
                                   self.agent.path)
        self.assertEqual([by_id[row[0]]["url"] for row in dated], ["wanted"])
        all_dates = method._rank_block(self._block("Target News"), self.agent.path)
        self.assertEqual({by_id[row[0]]["url"] for row in all_dates},
                         {"wanted", "earlier", "undated"})

    def test_block_search_keeps_multiple_articles_and_more_than_six_candidate_regions(self):
        """Publisher scope does not collapse distinct reports or apply the final article cap early."""
        self._prepare_sources([
            {"body": "comet " * (128 + 96 * 9),
             "metadata": {"source": "Target News", "url": "first"}},
            {"body": "comet " * (128 + 96 * 9),
             "metadata": {"source": "Target News", "url": "second"}},
        ])
        rows = method._rank_block(self._block("Target News"), self.agent.path)
        counts = Counter(row[0] for row in rows)
        self.assertEqual(len(counts), 2)
        self.assertTrue(all(count > 6 for count in counts.values()))

    def test_no_clear_blocks_preserves_the_saved_hybrid_selection_policy(self):
        """Uncertain analysis falls back to the original ranking and its final limits."""
        documents = [{"body": "comet " * (128 + 96 * 19),
                      "metadata": {"url": "crowded"}}]
        documents.extend({"body": "comet " + "stone " * 127,
                          "metadata": {"url": f"other-{number}"}} for number in range(12))
        self._prepare_sources(documents)
        expected = hybrid_rrf_weighted_k10.retrieve("comet", self.agent.path)
        self.encoder.query_calls.clear()
        with patch.object(method, "plan_question", return_value={"blocks": [], "notes": []}):
            actual = method.retrieve("comet", self.agent.path)
        self.assertEqual(actual, expected)
        self.assertEqual(self.encoder.query_calls, ["comet"])

    def test_original_unicode_text_metadata_and_locations_survive_without_builds_or_paid_calls(self):
        """Only the full original question is embedded; source-based branches use word search."""
        body = "\r\n " + " ".join(["comet"] * 299 + ["தமிழ்", "café"]) + "\r\n"
        metadata = {"source": "A News", "title": "A café's comet", "url": "original",
                    "published_at": "2023-12-01T02:00:00+00:00",
                    "nested": {"values": [None, "தமிழ்"]}}
        self._prepare_sources([
            {"body": body, "metadata": metadata},
            {"body": "A separate comet.", "metadata": {"source": "B News", "url": "other"}},
        ])
        original = self._snapshot_originals()
        passage_calls = deepcopy(self.encoder.passage_calls)
        question = "Does A News report the comet?"
        plan = {"blocks": [self._block("A News")], "notes": []}
        with patch.object(method, "plan_question", return_value=plan), \
                patch.object(bm25_capped_128, "prepare", side_effect=AssertionError("Unexpected word index build")), \
                patch.object(dense_qwen, "prepare", side_effect=AssertionError("Unexpected vector build")), \
                patch.object(dense_qwen, "_prepare_index", side_effect=AssertionError("Unexpected vector build")), \
                patch("llm_provider.call_llm", side_effect=AssertionError("Unexpected paid call")):
            preparation = method.prepare(self.agent.path)
            passages = method.retrieve(question, self.agent.path)
        self.assertEqual(preparation["method"], "metadata_aware")
        self.assertEqual(self.encoder.query_calls, [question])
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(self._snapshot_originals(), original)
        self.assertTrue(passages)
        original_hits = [p for p in passages if p["metadata"]["source"].get("url") == "original"]
        self.assertTrue(original_hits)
        for passage in original_hits:
            location = passage["metadata"]["location"]
            self.assertEqual(passage["text"], body[location["start_char"]:location["end_char"]])
            self.assertEqual(passage["metadata"]["source"], metadata)
            self.assertEqual(location["document_sha256"], document_hash(body, metadata))

    def test_global_candidate_queue_uses_existing_uncapped_weighted_constant_ten_fusion(self):
        """The fallback still combines both independent rankings with 2:1 weights before selection."""
        crowded = [("crowded", number * 10, number * 10 + 5) for number in range(20)]
        other = ("other", 0, 5)
        expected = hybrid_rrf_weighted.fuse_rankings(crowded + [other], [other] + crowded,
                                                    top_k=100, max_passages_per_article=100, rrf_k=10)
        settings = deepcopy(hybrid_rrf_weighted_k10.SETTINGS)
        with patch.object(hybrid_rrf, "_rank_bm25", return_value=crowded + [other]) as words, \
                patch.object(hybrid_rrf, "_rank_dense", return_value=[other] + crowded) as dense:
            queues = method._candidate_queues("unchanged question", self.agent.path,
                                               {"blocks": [], "notes": []})
        self.assertEqual(len(queues), 1)
        self.assertEqual(queues[0]["rows"], expected)
        self.assertEqual(max(Counter(row[0] for row in queues[0]["rows"]).values()), 20)
        words.assert_called_once_with("unchanged question", self.agent.path)
        dense.assert_called_once_with("unchanged question", self.agent.path)
        self.assertEqual(hybrid_rrf_weighted_k10.SETTINGS, settings)

    def test_block_queues_precede_whole_question_without_merging_same_publisher_requirements(self):
        """Two distinct clauses about one publisher keep separate turns in final selection."""
        first, second, general = ("first", 0, 5), ("second", 0, 5), ("general", 0, 5)
        blocks = [self._block("A News", "first requirement"),
                  self._block("A News", "second requirement")]
        with patch.object(method, "_rank_block", side_effect=[[first], [second]]) as scoped, \
                patch.object(hybrid_rrf, "_rank_bm25", return_value=[general]), \
                patch.object(hybrid_rrf, "_rank_dense", return_value=[general]):
            queues = method._candidate_queues("whole question", self.agent.path,
                                               {"blocks": blocks, "notes": []})
        self.assertEqual([q["rows"] for q in queues], [[first], [second], [general]])
        self.assertEqual([call.args[0] for call in scoped.call_args_list], blocks)

    def test_blank_or_invalid_question_does_not_prepare_indexes(self):
        """Validation must precede catalogue access and dense model preparation."""
        with patch.object(method, "prepare", side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(method.retrieve(" \n ", self.agent.path), [])
            for question in (None, 7, ["question"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    method.retrieve(question, self.agent.path)

    def test_missing_component_indexes_do_not_trigger_catalogue_or_embedding_build(self):
        """New metadata routing retains hybrid's explicit existing-index requirement."""
        self.agent.ingest([{"body": "comet", "metadata": {"source": "News"}}])
        original = self._snapshot_originals()
        with self.assertRaises((ValueError, FileNotFoundError)):
            method.prepare(self.agent.path)
        self.assertEqual(self._snapshot_originals(), original)
        self.assertFalse(catalogue.catalogue_path(self.agent.path).exists())
        self.assertEqual(self.encoder.passage_calls, [])

    def test_catalogue_preserves_source_days_supports_missing_metadata_and_reuses_exact_file(self):
        """The projection normalizes search fields without rewriting original source metadata."""
        self.agent.ingest([
            {"body": "comet", "metadata": {"source": "Café News", "url": "dated",
                                            "published_at": "2023-12-01T00:30:00+05:30"}},
            {"body": "stone", "metadata": {}},
        ])
        fingerprint = read_summary(self.agent.path / "source.sqlite3")["corpus_fingerprint"]
        original = self._snapshot_originals()
        catalogue.prepare_catalogue(self.agent.path, fingerprint)
        path = catalogue.catalogue_path(self.agent.path)
        self.assertTrue(path.is_file())
        with closing(sqlite3.connect(path)) as database:
            row = database.execute(
                "SELECT publisher, publisher_key, publication_utc, publication_day "
                "FROM articles WHERE publisher IS NOT NULL").fetchone()
            self.assertEqual(database.execute("SELECT count(*) FROM articles").fetchone()[0], 2)
        self.assertEqual(row[0], "Café News")
        self.assertEqual(row[1], publisher_key("Café News"))
        self.assertEqual(datetime.fromisoformat(row[2]),
                         datetime(2023, 11, 30, 19, 0, tzinfo=timezone.utc))
        self.assertEqual(row[3], "2023-12-01")
        self.assertEqual(catalogue.publisher_names(self.agent.path), ["Café News"])
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        catalogue.prepare_catalogue(self.agent.path, fingerprint)
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
        self.assertEqual(self._snapshot_originals(), original)

    def test_stale_supplied_fingerprint_cannot_replace_an_existing_catalogue(self):
        """A changed source snapshot must be validated before publishing a derived projection."""
        self.agent.ingest([{"body": "comet", "metadata": {"source": "A News"}}])
        old = read_summary(self.agent.path / "source.sqlite3")["corpus_fingerprint"]
        catalogue.prepare_catalogue(self.agent.path, old)
        path = catalogue.catalogue_path(self.agent.path)
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        self.agent.ingest([{"body": "stone", "metadata": {"source": "B News"}}])
        with self.assertRaises(ValueError):
            catalogue.prepare_catalogue(self.agent.path, old)
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
        new = read_summary(self.agent.path / "source.sqlite3")["corpus_fingerprint"]
        catalogue.prepare_catalogue(self.agent.path, new)
        self.assertEqual(catalogue.publisher_names(self.agent.path), ["A News", "B News"])

    def test_failed_catalogue_publication_preserves_the_previous_file_and_removes_temporary_data(self):
        """An interrupted derived-index rebuild cannot destroy the last complete catalogue."""
        self.agent.ingest([{"body": "comet", "metadata": {"source": "A News"}}])
        old = read_summary(self.agent.path / "source.sqlite3")["corpus_fingerprint"]
        catalogue.prepare_catalogue(self.agent.path, old)
        path = catalogue.catalogue_path(self.agent.path)
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        self.agent.ingest([{"body": "stone", "metadata": {"source": "B News"}}])
        original = self._snapshot_originals()
        new = read_summary(self.agent.path / "source.sqlite3")["corpus_fingerprint"]
        with patch.object(catalogue.os, "replace", side_effect=OSError("Simulated publication failure")):
            with self.assertRaises(OSError):
                catalogue.prepare_catalogue(self.agent.path, new)
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
        self.assertEqual(list(path.parent.glob(".catalogue-*")), [])
        self.assertEqual(self._snapshot_originals(), original)


if __name__ == "__main__":
    unittest.main()
