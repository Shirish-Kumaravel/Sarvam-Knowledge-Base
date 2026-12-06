"""Check hierarchy/mLateOn fusion with real temporary indexes and no model access.

Pure tests verify projection across canonical parent boundaries. Integration
tests keep source storage, lexical ranking, token-vector files and section
selection real, replacing only neural encoding and tokenizer-file loading.
All API generation and Qwen loading are forbidden throughout these tests.
"""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent import create_instance
from agent.answering.context import build_context
from agent.answering.prompts import build_messages
from agent.answering.retrieval import (
    dense_qwen, hierarchical_lexical, hybrid_hierarchical_mlateon as method,
    late_interaction_mlateon,
)
from agent.instances.storage import document_hash
from agent.tests.test_hierarchical_lexical import WordTokenizer
from agent.tests.test_late_interaction_mlateon import FakeEncoder


class PassageProjectionTests(unittest.TestCase):
    """Exercise source-range projection without files, embeddings or provider calls."""

    def setUp(self):
        """Use adjoining canonical sections whose boundary a semantic passage can cross."""
        self.sections = {
            "a/first": {"docid": "a", "start_char": 0, "end_char": 100},
            "a/second": {"docid": "a", "start_char": 100, "end_char": 180},
            "a/third": {"docid": "a", "start_char": 180, "end_char": 300},
            "b/first": {"docid": "b", "start_char": 0, "end_char": 100},
        }

    def test_crossing_passage_nominates_all_positive_overlaps_largest_first(self):
        """A passage crossing a parent boundary must not silently lose either side."""
        actual = method.project_passages_to_sections([("a", 90, 150)], self.sections)
        self.assertEqual(actual, ["a/second", "a/first"])
        # Touching the next parent's boundary contributes no source characters.
        self.assertEqual(method.project_passages_to_sections([("a", 0, 100)], self.sections),
                         ["a/first"])

    def test_equal_overlap_uses_source_order_and_repeated_hits_count_once(self):
        """Compressed ranks reflect first nomination rather than repeated child votes."""
        self.assertEqual(method.project_passages_to_sections([("a", 80, 120)], self.sections),
                         ["a/first", "a/second"])
        ranking = [("a", 90, 150), ("a", 110, 170), ("a", 0, 100),
                   ("b", 0, 100), ("a", 170, 200)]
        self.assertEqual(method.project_passages_to_sections(ranking, self.sections),
                         ["a/second", "a/first", "b/first", "a/third"])

    def test_distinct_parent_limit_applies_after_projection_and_duplicate_compression(self):
        """Repeated child hits cannot consume the allowance for distinct parent sections."""
        sections = {f"a/{i:03}": {"docid": "a", "start_char": i * 10, "end_char": (i + 1) * 10}
                    for i in range(110)}
        projected = method.project_passages_to_sections([("a", 0, 1100)], sections)
        self.assertEqual(projected, list(sections)[:100])
        ranking = [("a", 0, 10)] * 20 + [("a", 10, 20), ("a", 20, 30)]
        self.assertEqual(method.project_passages_to_sections(ranking, sections, limit=2),
                         ["a/000", "a/001"])
        self.assertEqual(method.project_passages_to_sections([], sections), [])

    def test_unknown_source_gap_and_invalid_bounds_or_limits_fail(self):
        """Incompatible location data is rejected rather than assigned to another source."""
        gap = {"a/first": {"docid": "a", "start_char": 0, "end_char": 10},
               "a/second": {"docid": "a", "start_char": 20, "end_char": 30}}
        for ranking in [[("missing", 0, 10)], [("a", 12, 15)], [("a", -1, 5)],
                        [("a", 5, 5)], [("a", 9, 3)], [("a", 0.0, 5)], [("a", True, 5)],
                        [("a", 0, 31)]]:
            with self.subTest(ranking=ranking), self.assertRaises(ValueError):
                method.project_passages_to_sections(ranking, gap)
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                method.project_passages_to_sections([], self.sections, limit=limit)


class HybridHierarchyTests(unittest.TestCase):
    """Keep the existing semantic representations immutable during the new experiment."""

    def setUp(self):
        """Create real source storage and replace only expensive external boundaries."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder = FakeEncoder()
        encoder = patch.object(late_interaction_mlateon, "_get_encoder", return_value=self.encoder)
        encoder.start()
        self.addCleanup(encoder.stop)
        self.tokenizer = WordTokenizer()
        tokenizer = patch.object(hierarchical_lexical, "_get_tokenizer", return_value=self.tokenizer)
        tokenizer.start()
        self.addCleanup(tokenizer.stop)
        for target in ("llm_provider.call_llm",):
            blocked = patch(target, side_effect=AssertionError("Retrieval must not call a provider"))
            blocked.start()
            self.addCleanup(blocked.stop)
        qwen = patch.object(dense_qwen, "_get_encoder",
                            side_effect=AssertionError("The new method must not load Qwen"))
        qwen.start()
        self.addCleanup(qwen.stop)
        for cached in (late_interaction_mlateon._load_index, hierarchical_lexical.index._load):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        self.mlate_dir = self.agent.path / "retrieval/late_interaction_mlateon"

    def _prepare_semantic_sources(self, documents):
        """Build a tiny saved semantic representation before testing the reuse-only method."""
        self.agent.ingest(documents)
        late_interaction_mlateon.prepare(self.agent.path)

    def _snapshot(self, directory):
        """Detect changes to file bytes, timestamps and membership in an existing index."""
        return {str(path.relative_to(directory)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in directory.rglob("*") if path.is_file()}

    def _assert_canonical_sources(self, passages, originals):
        """Require each returned passage to be a whole original canonical section."""
        loaded = hierarchical_lexical.index.load_index(self.agent.path)
        documents = {document["metadata"]["url"]: document for document in originals}
        article_ids = {article["metadata"]["url"]: docid
                       for docid, article in loaded["articles"].items()}
        seen = set()
        for passage in passages:
            metadata, location = passage["metadata"]["source"], passage["metadata"]["location"]
            original = documents[metadata["url"]]
            start, end = location["start_char"], location["end_char"]
            self.assertEqual(metadata, original["metadata"])
            self.assertEqual(passage["text"], original["body"][start:end])
            self.assertEqual(location["document_sha256"], document_hash(original["body"], metadata))
            docid = article_ids[metadata["url"]]
            self.assertTrue(any((section["docid"], section["start_char"], section["end_char"])
                                == (docid, start, end) for section in loaded["sections"].values()))
            self.assertNotIn((docid, start, end), seen)
            seen.add((docid, start, end))

    def test_preparation_and_questions_reuse_existing_vectors_and_return_exact_source(self):
        """Only questions are encoded; the new preparation never regenerates body vectors."""
        documents = [{"body": "\r\nதமிழ் café " + "comet " * 300 + "\r\n",
                      "metadata": {"url": "unicode", "nested": {"values": [None, 7]}}}]
        self._prepare_semantic_sources(documents)
        before = self._snapshot(self.mlate_dir)
        calls = deepcopy(self.encoder.passage_calls)
        with patch.object(late_interaction_mlateon, "prepare",
                          side_effect=AssertionError("Existing semantic vectors must be reused")), \
                patch.object(self.encoder, "encode_passages",
                             side_effect=AssertionError("Unexpected document encoding")):
            prepared = method.prepare(self.agent.path)
            hits = method.retrieve("comet", self.agent.path)
            method.prepare(self.agent.path)
        self.assertEqual(prepared["method"], "hybrid_hierarchical_mlateon")
        self.assertEqual(prepared["corpus_fingerprint"], self.agent.corpus_fingerprint)
        self.assertTrue(hits)
        self.assertEqual(self.encoder.query_calls, ["comet"])
        self.assertEqual(self.encoder.passage_calls, calls)
        self.assertEqual(self._snapshot(self.mlate_dir), before)
        self._assert_canonical_sources(hits, documents)

    def test_missing_stale_or_different_encoder_index_is_refused_without_encoding(self):
        """Preparing this method cannot silently build or repair the frozen semantic baseline."""
        self.agent.ingest([{"body": "comet", "metadata": {"url": "old"}}])
        with patch.object(late_interaction_mlateon, "prepare",
                          side_effect=AssertionError("Unexpected semantic preparation")):
            with self.assertRaises((ValueError, FileNotFoundError)):
                method.prepare(self.agent.path)
        self.assertFalse((self.mlate_dir / "index.npz").exists())
        late_interaction_mlateon.prepare(self.agent.path)
        method.prepare(self.agent.path)
        before = self._snapshot(self.mlate_dir)
        calls = deepcopy(self.encoder.passage_calls)
        with patch.dict(late_interaction_mlateon.SETTINGS, {"top_k": 999}):
            with self.assertRaises(ValueError):
                method.prepare(self.agent.path)
        self.encoder.identity = {**self.encoder.identity, "revision": "changed"}
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.encoder.identity["revision"] = "test-v1"
        self.agent.ingest([{"body": "stone", "metadata": {"url": "new"}}])
        with self.assertRaises(ValueError):
            method.prepare(self.agent.path)
        self.assertEqual(self.encoder.passage_calls, calls)
        self.assertEqual(self._snapshot(self.mlate_dir), before)

    def test_semantic_only_article_can_enter_without_an_article_or_leaf_word_match(self):
        """The new route can nominate a source absent from every lexical candidate list."""
        documents = [{"body": "stone", "metadata": {"url": "unrelated"}},
                     {"body": "acquired", "metadata": {"url": "meaning-match"}}]
        self._prepare_semantic_sources(documents)
        method.prepare(self.agent.path)
        self.assertEqual(hierarchical_lexical.index.rank_nodes("bought", self.agent.path), ([], [], []))
        hits = method.retrieve("bought", self.agent.path)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["metadata"]["source"]["url"], "meaning-match")
        self._assert_canonical_sources(hits, documents)

    def test_section_fusion_keeps_hierarchy_weight_and_allows_a_new_semantic_parent(self):
        """Top semantic evidence can join the parent route without replacing the lexical leader."""
        lexical = [f"lexical-{i:03}" for i in range(150)]
        semantic = "semantic-only"
        loaded = {"sections": {sid: {"docid": "lexical-article", "start_char": i * 10,
                                     "end_char": i * 10 + 10} for i, sid in enumerate(lexical)},
                  "leaves": {}}
        loaded["sections"][semantic] = {"docid": "new-article", "start_char": 0, "end_char": 10}
        with patch.object(hierarchical_lexical.index, "rank_nodes",
                          return_value=(["lexical-article"], lexical, [])), \
                patch.object(method, "_rank_mlateon_sections", return_value=[semantic]):
            directories, sections = method._rank_sections("original question", self.agent.path, loaded)
        self.assertEqual(directories, ["lexical-article"])
        self.assertEqual(sections[0], lexical[0])
        self.assertIn(semantic, sections)
        self.assertLess(sections.index(semantic), 20)
        self.assertNotIn(lexical[100], sections)
        self.assertEqual(method.SETTINGS["weights"], {"hierarchy": 2.0, "mlateon": 1.0})
        self.assertEqual(method.SETTINGS["rrf_k"], 10)

    def test_semantic_projection_scans_beyond_one_hundred_repeated_child_hits(self):
        """The candidate allowance counts distinct sections rather than raw passage ranks."""
        docids = ["crowded"] * 105 + [f"other-{i:03}" for i in range(110)]
        sections = {f"{docid}/section": {"docid": docid, "start_char": 0, "end_char": 10}
                    for docid in docids}
        saved = {"record": {"passage_count": len(docids)}, "docids": docids,
                 "starts": [0] * len(docids), "ends": [5] * len(docids),
                 "passage_vectors": [self.encoder._encode("comet")] * len(docids)}
        with patch.object(late_interaction_mlateon, "_index", return_value=saved), \
                patch.object(self.encoder, "score", return_value=list(range(len(docids), 0, -1))):
            ranked = method._rank_mlateon_sections("comet", self.agent.path, sections)
        self.assertEqual(ranked, ["crowded/section"] + [f"other-{i:03}/section" for i in range(99)])
        self.assertEqual(self.encoder.query_calls, ["comet"])

    def test_routing_caps_and_request_budget_keep_whole_nonduplicated_parent_sections(self):
        """The combined route changes discovery while preserving the declared evidence limits."""
        documents = [{"body": "\n\n".join(
            f"comet article{article} section{section}. " + "detail " * 547 for section in range(7)),
            "metadata": {"url": f"article-{article}", "title": f"Original article {article}"}}
            for article in range(8)]
        self._prepare_semantic_sources(documents)
        method.prepare(self.agent.path)
        with patch.dict(method.SETTINGS, {"max_input_tokens": 100000}):
            hits = method.retrieve("comet", self.agent.path)
        counts = Counter(hit["metadata"]["source"]["url"] for hit in hits)
        self.assertEqual(len(counts), 6)
        self.assertEqual(set(counts.values()), {5})
        self._assert_canonical_sources(hits, documents)

        with patch.dict(method.SETTINGS, {"max_articles": 2, "max_sections_per_article": 3,
                                          "max_input_tokens": 2200}):
            smaller = method.retrieve("comet", self.agent.path)
        smaller_counts = Counter(hit["metadata"]["source"]["url"] for hit in smaller)
        self.assertTrue(smaller)
        self.assertLessEqual(len(smaller_counts), 2)
        self.assertLessEqual(max(smaller_counts.values()), 3)
        request = build_messages(build_context("comet", smaller))
        self.assertLessEqual(len(self.tokenizer.encode(json.dumps(request, ensure_ascii=False)).ids), 2200)
        self._assert_canonical_sources(smaller, documents)

    def test_blank_and_invalid_questions_stop_before_model_or_preparation(self):
        """An empty input cannot accidentally load an encoder or build representations."""
        with patch.object(late_interaction_mlateon, "_get_encoder",
                          side_effect=AssertionError("Unexpected query encoding")), \
                patch.object(method, "prepare", side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(method.retrieve(" \n\t", self.agent.path), [])
            for question in (None, 7, ["comet"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    method.retrieve(question, self.agent.path)


if __name__ == "__main__":
    unittest.main()
