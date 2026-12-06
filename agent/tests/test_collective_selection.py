"""Check complementary evidence selection and token profiles without real models.

Controlled examples distinguish useful new query coverage from repeated strong
matches. CPU-only token vectors verify the feature boundary independently of
generation, model assets or benchmark questions. Integration tests replace
only the existing ranking/encoding boundaries and retain exact source slices.
"""

from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent import create_instance
from agent.answering.retrieval import collective_selection as method
from agent.answering.retrieval.collective_selection.selection import select_collectively
from agent.answering.retrieval.collective_selection.profiles import token_profiles
from agent.instances.storage import document_hash


class CollectiveSelectionTests(unittest.TestCase):
    """Check the selection objective through examples with distinct evidence needs."""

    def test_complementary_evidence_beats_a_redundant_match_with_equal_individual_strength(self):
        """After taking evidence for A, evidence for B adds more than another copy of A."""
        rows = [("first", 0, 10), ("redundant", 0, 10), ("complement", 0, 10)]
        profiles = np.asarray([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
        selected, trace = select_collectively(rows, profiles, top_k=2)
        self.assertEqual(selected, [rows[0], rows[2]])
        self.assertEqual([step["marginal_gain"] for step in trace], [1, 1])
        self.assertEqual([step["coverage_total"] for step in trace], [1, 2])

    def test_final_query_feature_can_supply_the_reason_to_select_another_source(self):
        """No publisher vocabulary or question parsing is needed to retain a late clue."""
        rows = [("article-z", 0, 5), ("article-a", 0, 5), ("article-m", 0, 5)]
        profiles = np.asarray([[1, 1, 0], [.9, .9, 0], [0, 0, .3]], dtype=np.float32)
        selected, trace = select_collectively(rows, profiles, top_k=2)
        self.assertEqual(selected, [rows[0], rows[2]])
        self.assertAlmostEqual(trace[1]["marginal_gain"], .3, places=6)

    def test_zero_and_negative_features_fill_the_allowance_in_incoming_rank_order(self):
        """Zero marginal gain does not shrink the declared passage allowance."""
        rows = [("z", 0, 5), ("a", 0, 5), ("m", 0, 5)]
        for values in ([[0, 0], [0, 0], [0, 0]], [[-1, -3], [-2, -1], [0, -5]]):
            with self.subTest(values=values):
                selected, trace = select_collectively(rows, np.asarray(values, dtype=np.float32))
                self.assertEqual(selected, rows)
                self.assertEqual([step["marginal_gain"] for step in trace], [0, 0, 0])
                self.assertEqual([step["coverage_total"] for step in trace], [0, 0, 0])

    def test_global_sixteen_and_six_per_article_caps_skip_only_ineligible_rows(self):
        """A crowded article cannot block later sources from filling sixteen positions."""
        crowded = [("crowded", i * 10, i * 10 + 5) for i in range(8)]
        others = [(f"other-{i:02}", 0, 5) for i in range(12)]
        rows = crowded + others
        selected, trace = select_collectively(rows, np.eye(len(rows), dtype=np.float32))
        self.assertEqual(selected, crowded[:6] + others[:10])
        self.assertEqual(len(trace), 16)
        self.assertEqual(trace[-1]["coverage_total"], 16)

    def test_article_cap_also_applies_when_every_remaining_gain_is_zero(self):
        """Filling a budget never overrides its article limit or duplicates evidence."""
        rows = [("a", 0, 5), ("a", 5, 10), ("a", 10, 15), ("b", 0, 5)]
        selected, trace = select_collectively(rows, np.zeros((4, 2), dtype=np.float32),
                                              top_k=16, max_passages_per_article=2)
        self.assertEqual(selected, [rows[0], rows[1], rows[3]])
        self.assertEqual(len(trace), 3)

    def test_gain_comparison_uses_float64_accumulation_instead_of_rounding_to_a_tie(self):
        """A small real improvement must survive summation over many query features."""
        rows = [("incoming-first", 0, 5), ("slightly-more-coverage", 0, 5)]
        profiles = np.ones((2, 4097), dtype=np.float32)
        profiles[:, -1] = [0, 1e-4]
        selected, trace = select_collectively(rows, profiles, top_k=1)
        self.assertEqual(selected, [rows[1]])
        self.assertAlmostEqual(trace[0]["marginal_gain"], 4096.0001, places=7)

    def test_invalid_profiles_duplicates_and_limits_are_rejected(self):
        """Malformed candidate features cannot silently alter collective selection."""
        rows = [("a", 0, 5), ("b", 0, 5)]
        for profiles in (np.zeros((1, 2), dtype=np.float32),
                         np.zeros(2, dtype=np.float32),
                         np.zeros((2, 2, 1), dtype=np.float32),
                         np.asarray([[1, np.nan], [0, 1]], dtype=np.float32),
                         np.asarray([[1, 0], [np.inf, 1]], dtype=np.float32)):
            with self.subTest(shape=profiles.shape), self.assertRaises(ValueError):
                select_collectively(rows, profiles)
        with self.assertRaises(ValueError):
            select_collectively([rows[0], rows[0]], np.ones((2, 2), dtype=np.float32))
        for key in ("top_k", "max_passages_per_article"):
            for value in (0, -1, True, 1.5):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    select_collectively(rows, np.ones((2, 2), dtype=np.float32), **{key: value})

    def test_empty_candidate_set_has_no_selection_or_trace(self):
        """Empty input remains explicit rather than inventing fallback passages."""
        self.assertEqual(select_collectively([], np.empty((0, 3), dtype=np.float32)), ([], []))


class TokenProfileTests(unittest.TestCase):
    """Verify local per-token matching on CPU tensors without loading an encoder."""

    def test_profiles_retain_each_query_token_and_use_best_match_inside_each_passage(self):
        """Features include the last query token and preserve negative match values."""
        import torch

        encoder = SimpleNamespace(_torch=torch, identity={"dimensions": 128, "device": "cpu"})
        basis = np.eye(128, dtype=np.float16)
        query = basis[[0, 1, 127]]
        passages = [basis[[0, 1]], basis[[127]], -basis[[0]]]
        original_query = query.copy()
        originals = [value.copy() for value in passages]
        actual = token_profiles(query, passages, encoder)
        np.testing.assert_allclose(actual, [[1, 1, 0], [0, 0, 1], [-1, 0, 0]], atol=1e-6)
        # Small chunks pad these ragged passages separately. Their negative
        # similarities must not be replaced by a padded zero or change rank.
        chunked = token_profiles(query, passages, encoder, chunk_elements=6)
        np.testing.assert_allclose(chunked, actual, atol=1e-6)
        self.assertEqual(actual.shape, (3, 3))
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(query, original_query)
        for passage, original in zip(passages, originals):
            np.testing.assert_array_equal(passage, original)

    def test_no_passages_return_an_empty_matrix_with_the_query_width(self):
        """The feature contract retains its query-token axis even without candidates."""
        import torch

        encoder = SimpleNamespace(_torch=torch, identity={"dimensions": 128, "device": "cpu"})
        actual = token_profiles(np.eye(128, dtype=np.float16)[[0, 127]], [], encoder)
        self.assertEqual(actual.shape, (0, 2))
        self.assertEqual(actual.dtype, np.float32)

    def test_invalid_feature_inputs_fail_before_producing_a_profile(self):
        """Unexpected widths, empty passages and nonfinite values cannot enter selection."""
        encoder = SimpleNamespace(identity={"dimensions": 128, "device": "cpu"})
        query = np.eye(128, dtype=np.float16)[[0, 1]]
        for passage in (np.empty((0, 128), dtype=np.float16),
                        np.ones((1, 127), dtype=np.float16),
                        np.full((1, 128), np.nan, dtype=np.float16)):
            with self.subTest(shape=passage.shape), self.assertRaises(ValueError):
                token_profiles(query, [passage], encoder)


class CollectiveRetrievalTests(unittest.TestCase):
    """Route frozen candidates through collective selection to original source records."""

    def setUp(self):
        """Keep real ephemeral sources while replacing all model/index lookup boundaries."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.documents = [
            {"body": "alpha evidence café தமிழ்", "metadata": {"url": "a", "author": None}},
            {"body": "alpha repeated testimony", "metadata": {"url": "repeated"}},
            {"body": "omega final supporting clue", "metadata": {"url": "b", "nested": {"x": [None, 7]}}},
        ]
        ingested = self.agent.ingest(self.documents)
        self.rows = [(record["docid"], 0, len(document["body"]))
                     for record, document in zip(ingested["documents"], self.documents)]
        basis = np.eye(128, dtype=np.float16)
        self.query = basis[[0, 1]]
        self.vectors = [basis[[0]], basis[[0]], basis[[1]]]
        self.encoder = SimpleNamespace(
            identity={"dimensions": 128}, encode_query=Mock(return_value=self.query),
            score=Mock(return_value=np.ones(3, dtype=np.float32)),
            encode_passages=Mock(side_effect=AssertionError("Unexpected document encoding")),
        )
        self.saved = {"record": {"passage_count": 3},
                      "docids": [row[0] for row in self.rows],
                      "starts": [row[1] for row in self.rows],
                      "ends": [row[2] for row in self.rows],
                      "passage_vectors": self.vectors}
        self.baseline_record = {
            "method": "hybrid_bm25_mlateon", "settings": deepcopy(method.baseline.SETTINGS),
            "reused": True, "passage_count": 3, "document_count": 3,
            "corpus_fingerprint": self.agent.corpus_fingerprint,
        }
        replacements = [
            ("baseline_prepare", patch.object(method.baseline, "prepare", return_value=self.baseline_record)),
            ("word_rank", patch.object(method.baseline, "_rank_bm25", return_value=self.rows)),
            ("encoder_lookup", patch.object(method.baseline.mlate_search, "_get_encoder", return_value=self.encoder)),
            ("index_lookup", patch.object(method.baseline.mlate_search, "_index", return_value=self.saved)),
            ("profile_builder", patch.object(method.profiles, "token_profiles",
                                             return_value=np.asarray([[1, 0], [1, 0], [0, 1]], dtype=np.float32))),
            ("provider", patch("llm_provider.call_llm", side_effect=AssertionError("Unexpected provider call"))),
            ("document_preparation", patch.object(method.baseline.mlate_search, "prepare",
                                                  side_effect=AssertionError("Unexpected semantic index build"))),
        ]
        for name, replacement in replacements:
            setattr(self, name, replacement.start())
            self.addCleanup(replacement.stop)

    def test_prepare_reuses_baseline_and_retrieval_encodes_question_once_with_exact_sources(self):
        """Change selection without changing candidate scoring, source text or metadata."""
        source_path = self.agent.path / "source.sqlite3"
        before = source_path.read_bytes()
        original_record = deepcopy(self.baseline_record)
        prepared = method.prepare(self.agent.path)
        self.assertEqual(prepared["method"], "collective_selection")
        self.assertEqual(prepared["corpus_fingerprint"], self.agent.corpus_fingerprint)
        self.assertEqual(self.baseline_record, original_record)
        self.encoder.encode_query.assert_not_called()
        self.profile_builder.assert_not_called()
        question = "Find alpha and omega evidence"
        with patch.dict(method.SETTINGS, {"top_k": 2}):
            passages = method.retrieve(question, self.agent.path)
        self.encoder.encode_query.assert_called_once_with(question)
        self.encoder.score.assert_called_once()
        self.profile_builder.assert_called_once()
        np.testing.assert_array_equal(self.profile_builder.call_args.args[0], self.query)
        self.assertTrue(all(actual is expected for actual, expected in
                            zip(self.profile_builder.call_args.args[1], self.vectors)))
        self.assertEqual([passage["metadata"]["source"]["url"] for passage in passages], ["a", "b"])
        for passage, document in zip(passages, [self.documents[0], self.documents[2]]):
            self.assertEqual(passage["text"], document["body"])
            self.assertEqual(passage["metadata"]["source"], document["metadata"])
            self.assertEqual(passage["metadata"]["location"], {
                "document_sha256": document_hash(document["body"], document["metadata"]),
                "start_char": 0, "end_char": len(document["body"]),
            })
        self.assertEqual(source_path.read_bytes(), before)
        self.encoder.encode_passages.assert_not_called()
        self.provider.assert_not_called()

    def test_candidate_union_is_not_truncated_by_final_top_sixteen_or_article_cap(self):
        """Collective selection must see crowded candidates before applying its own caps."""
        rows = [("crowded", i * 10, i * 10 + 5) for i in range(20)]
        index = {"record": {"passage_count": 20}, "docids": [row[0] for row in rows],
                 "starts": [row[1] for row in rows], "ends": [row[2] for row in rows],
                 "passage_vectors": [self.vectors[0]] * 20}
        self.encoder.score.return_value = np.ones(20, dtype=np.float32)
        self.word_rank.return_value = rows
        self.profile_builder.return_value = np.zeros((20, 2), dtype=np.float32)
        candidates, matrix = method._candidate_profiles("original query", self.agent.path, index)
        self.assertEqual(candidates, rows)
        self.assertEqual(matrix.shape, (20, 2))
        self.assertEqual(len(self.profile_builder.call_args.args[1]), 20)
        self.encoder.encode_query.assert_called_once_with("original query")

    def test_unaligned_word_candidate_is_rejected_before_selection(self):
        """A lexical hit cannot be assigned a different passage's semantic features."""
        self.word_rank.return_value = self.rows + [("missing-source", 0, 5)]
        with self.assertRaisesRegex(ValueError, "aligned semantic vectors"):
            method._candidate_profiles("original query", self.agent.path, self.saved)
        self.profile_builder.assert_not_called()

    def test_invalid_questions_stop_before_preparation_or_query_encoding(self):
        """Input validation does not start work on source representations or models."""
        self.assertEqual(method.retrieve(" \n\t ", self.agent.path), [])
        for question in (None, 42, ["question"]):
            with self.subTest(question=question), self.assertRaises(ValueError):
                method.retrieve(question, self.agent.path)
        self.baseline_prepare.assert_not_called()
        self.encoder.encode_query.assert_not_called()


if __name__ == "__main__":
    unittest.main()
