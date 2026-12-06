"""Check whole-section reranking without real models, generation or network use.

Pure examples isolate score ordering, article nomination and complete-request
budgets. Integration keeps temporary source/hierarchy/vector stores real while
replacing the local encoder, reranker and tokenizer with deterministic fakes.
"""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agent import create_instance
from agent.answering.context import build_context
from agent.answering.prompts import build_messages
from agent.answering.retrieval import (
    hierarchical_lexical, hierarchical_rerank as method,
    hybrid_hierarchical_mlateon, hybrid_rrf_rerank, late_interaction_mlateon,
)
from agent.answering.retrieval.hybrid_rrf_rerank.reranker import DEFAULT_INSTRUCTION
from agent.answering.retrieval.passages import make_passage
from agent.instances.storage import document_hash
from agent.tests.test_hierarchical_lexical import WordTokenizer
from agent.tests.test_hybrid_rrf_rerank import FakeReranker
from agent.tests.test_late_interaction_mlateon import FakeEncoder


def candidate_record(texts_by_article: list[list[str]]) -> dict:
    """Create aligned original articles, canonical sections and reranker passages."""
    articles, sections, ranking, passages = {}, {}, [], []
    for number, texts in enumerate(texts_by_article):
        docid = f"doc-{number:06d}"
        body = "\n\n".join(texts)
        metadata = {"url": f"source-{number}", "title": f"Article {number}",
                    "nested": {"values": [None, "தமிழ்"]}}
        articles[docid] = {"body": body, "metadata": metadata}
        cursor = 0
        for index, text in enumerate(texts, 1):
            end = cursor + len(text) + (2 if index < len(texts) else 0)
            sid = f"{docid}/section-{index:06d}"
            sections[sid] = {"docid": docid, "start_char": cursor, "end_char": end}
            ranking.append(sid)
            passages.append(make_passage(body, metadata, cursor, end))
            cursor = end
    return {"article_ranking": list(articles), "section_ranking": ranking,
            "sections": sections, "articles": articles, "passages": passages,
            "section_ids": list(ranking)}


class WholeSectionSelectionTests(unittest.TestCase):
    """Exercise the new score-based selection without any retrieval or model calls."""

    def count_tokens(self, messages):
        """Count the complete serialized request with a deterministic local proxy."""
        return len(WordTokenizer().encode(json.dumps(messages, ensure_ascii=False)).ids)

    def select(self, record, scores, **limits):
        """Use the public selection API with the same complete-request counter each time."""
        return method.select_evidence("Original question", record, scores,
                                      count_tokens=self.count_tokens, **limits)

    def test_low_original_rank_article_can_win_before_the_six_article_allowance(self):
        """An article outside the old first six must remain eligible for reranker promotion."""
        record = candidate_record([[f"Article {i} evidence."] for i in range(8)])
        before = deepcopy(record)
        passages = self.select(record, [0] * 7 + [10], max_articles=1)
        self.assertEqual([p["metadata"]["source"]["url"] for p in passages], ["source-7"])
        self.assertEqual(record, before)

    def test_equal_scores_keep_incoming_section_order_rather_than_original_article_rank(self):
        """Stable ties use the candidate section order, including its parent discovery order."""
        record = candidate_record([["A first.", "A second."], ["B first.", "B second."]])
        order = [3, 0, 2, 1]
        record["section_ranking"] = [record["section_ranking"][i] for i in order]
        record["section_ids"] = list(record["section_ranking"])
        record["passages"] = [record["passages"][i] for i in order]
        passages = self.select(record, [0] * 4, max_articles=1)
        self.assertEqual(passages, [record["passages"][0], record["passages"][2]])

    def test_six_articles_five_sections_each_do_not_inherit_the_flat_sixteen_cap(self):
        """Article and section allowances remain distinct from the earlier flat-passage policy."""
        record = candidate_record([[f"Article {a} section {s}." for s in range(7)] for a in range(8)])
        passages = self.select(record, np.zeros(56, dtype=np.float32), max_input_tokens=100000)
        counts = Counter(p["metadata"]["source"]["url"] for p in passages)
        self.assertEqual(len(counts), 6)
        self.assertEqual(set(counts.values()), {5})
        self.assertEqual(len(passages), 30)
        self.assertEqual(len({(p["metadata"]["location"]["document_sha256"],
                               p["metadata"]["location"]["start_char"],
                               p["metadata"]["location"]["end_char"]) for p in passages}), 30)

    def test_whole_request_budget_skips_a_large_section_but_keeps_a_later_small_section(self):
        """Budget packing can use another section of a selected article without truncating either."""
        record = candidate_record([["huge " * 2000, "Small café தமிழ் evidence."], ["Other evidence."]])
        question = "Original question"
        small = record["passages"][1]
        budget = self.count_tokens(build_messages(build_context(question, [small])))
        passages = self.select(record, [10, 1, 9], max_articles=1, max_input_tokens=budget)
        self.assertEqual(passages, [small])
        self.assertLessEqual(self.count_tokens(build_messages(build_context(question, passages))), budget)

    def test_article_cap_is_applied_before_packing_without_backfilling_an_unfit_article(self):
        """An entirely unfit winning article does not silently nominate a lower-ranked replacement."""
        record = candidate_record([["huge " * 2000], ["Small original evidence."]])
        budget = self.count_tokens(build_messages(build_context("Original question", [record["passages"][1]])))
        self.assertEqual(self.select(record, [10, 9], max_articles=1, max_input_tokens=budget), [])

    def test_misaligned_nonfinite_scores_and_invalid_limits_are_rejected(self):
        """Malformed reranker output cannot be paired with a different canonical source section."""
        record = candidate_record([["First source."], ["Second source."]])
        for scores in ([1], [1, 2, 3], [[1], [2]], [np.nan, 1], [1, np.inf], ["invalid", 1]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                self.select(record, scores)
        for name in ("max_articles", "max_sections_per_article", "max_input_tokens"):
            for value in (0, -1, True, 1.5):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.select(record, [1, 2], **{name: value})
        self.assertEqual(self.select(candidate_record([]), []), [])


class WholeSectionRetrievalTests(unittest.TestCase):
    """Keep source/index provenance real while forbidding any new learned representations."""

    def setUp(self):
        """Replace local models and the budget tokenizer in a temporary source instance."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.agent = create_instance(instances_dir=Path(temporary.name) / "instances")
        self.addCleanup(self.agent.close)
        self.encoder, self.scorer = FakeEncoder(), FakeReranker()
        for owner, name, value in ((late_interaction_mlateon, "_get_encoder", self.encoder),
                                   (hybrid_rrf_rerank, "_get_reranker", self.scorer),
                                   (hierarchical_lexical, "_get_tokenizer", WordTokenizer())):
            replacement = patch.object(owner, name, return_value=value)
            replacement.start()
            self.addCleanup(replacement.stop)
        for target in ("llm_provider.call_llm", "agent.answering.retrieval.dense_qwen._get_encoder"):
            blocked = patch(target, side_effect=AssertionError("No generation, planning or Qwen embedding is allowed"))
            blocked.start()
            self.addCleanup(blocked.stop)
        for cached in (late_interaction_mlateon._load_index, hierarchical_lexical.index._load):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def _prepare_existing_indexes(self, documents):
        """Create the two shared representations before testing the new reuse-only method."""
        self.agent.ingest(documents)
        hierarchical_lexical.prepare(self.agent.path)
        late_interaction_mlateon.prepare(self.agent.path)

    def _snapshot(self):
        """Detect bytes, timestamps or new files anywhere inside the temporary instance."""
        return {str(p.relative_to(self.agent.path)): (p.read_bytes(), p.stat().st_mtime_ns)
                for p in self.agent.path.rglob("*") if p.is_file()}

    def _assert_original(self, passages, documents):
        """Require whole canonical original sections with precise arbitrary source metadata."""
        loaded = hierarchical_lexical.index.load_index(self.agent.path)
        by_url = {document["metadata"]["url"]: document for document in documents}
        ids = {article["metadata"]["url"]: docid for docid, article in loaded["articles"].items()}
        for passage in passages:
            metadata, location = passage["metadata"]["source"], passage["metadata"]["location"]
            document = by_url[metadata["url"]]
            start, end = location["start_char"], location["end_char"]
            self.assertEqual(metadata, document["metadata"])
            self.assertEqual(passage["text"], document["body"][start:end])
            self.assertEqual(location["document_sha256"], document_hash(document["body"], metadata))
            self.assertTrue(any((section["docid"], section["start_char"], section["end_char"])
                                == (ids[metadata["url"]], start, end) for section in loaded["sections"].values()))

    def test_all_candidate_parents_reach_reranker_with_full_tail_before_final_article_selection(self):
        """A late whole-section clue promotes an article excluded by the old early cap."""
        documents = []
        for article in range(8):
            texts = [f"comet article{article} section{section}. " + "evidence " * 547
                     for section in range(7)]
            if article == 7:
                texts[-1] = texts[-1].rstrip() + " priority"
            documents.append({"body": "\n\n".join(texts),
                              "metadata": {"url": f"article-{article}", "title": f"Source {article}",
                                           "nested": {"values": [None, "தமிழ்"]}}})
        self._prepare_existing_indexes(documents)
        before = self._snapshot()
        passage_calls = deepcopy(self.encoder.passage_calls)
        baseline_settings = deepcopy(hybrid_hierarchical_mlateon.SETTINGS)
        with patch.object(hierarchical_lexical.index, "build_index",
                          side_effect=AssertionError("Unexpected hierarchy rebuild")), \
                patch.object(late_interaction_mlateon, "prepare",
                             side_effect=AssertionError("Unexpected semantic rebuild")), \
                patch.object(self.encoder, "encode_passages",
                             side_effect=AssertionError("Unexpected document encoding")):
            prepared = method.prepare(self.agent.path)
            candidates = method.get_candidates("comet", self.agent.path)
            self.assertEqual(len(candidates["articles"]), 8)
            self.assertEqual(len(candidates["section_ranking"]), 56)
            self.assertEqual(candidates["section_ids"], candidates["section_ranking"])
            self.assertEqual(len(candidates["passages"]), 56)
            counts = Counter(candidates["sections"][sid]["docid"] for sid in candidates["section_ids"])
            self.assertEqual(set(counts.values()), {7})
            self.assertEqual(self.scorer.calls, [])
            passages = method.retrieve("comet", self.agent.path)
        self.assertEqual(prepared["method"], "hierarchical_rerank")
        self.assertEqual(passages[0]["metadata"]["source"]["url"], "article-7")
        self.assertTrue(passages[0]["text"].rstrip().endswith("priority"))
        self.assertEqual(len(self.scorer.calls), 1)
        question, texts, instruction = self.scorer.calls[0]
        self.assertEqual(question, "comet")
        self.assertEqual(instruction, DEFAULT_INSTRUCTION)
        self.assertEqual(texts, [passage["text"] for passage in candidates["passages"]])
        self.assertTrue(any(text.rstrip().endswith("priority") and len(text.split()) > 500 for text in texts))
        self.assertEqual(self._snapshot(), before)
        self.assertEqual(self.encoder.passage_calls, passage_calls)
        self.assertEqual(hybrid_hierarchical_mlateon.SETTINGS, baseline_settings)
        self._assert_original(passages, documents)

    def test_missing_or_stale_representations_are_refused_without_building(self):
        """Preparation cannot create a missing hierarchy or regenerate stored document vectors."""
        document = {"body": "comet evidence", "metadata": {"url": "original"}}
        self.agent.ingest([document])
        with patch.object(hierarchical_lexical.index, "build_index",
                          side_effect=AssertionError("Unexpected hierarchy build")):
            before = self._snapshot()
            with self.assertRaises((ValueError, FileNotFoundError)):
                method.prepare(self.agent.path)
            self.assertEqual(self._snapshot(), before)
            late_interaction_mlateon.prepare(self.agent.path)
            before = self._snapshot()
            with self.assertRaises((ValueError, FileNotFoundError)):
                method.prepare(self.agent.path)
            self.assertEqual(self._snapshot(), before)
        hierarchical_lexical.prepare(self.agent.path)
        method.prepare(self.agent.path)
        self.agent.ingest([{"body": "stone new evidence", "metadata": {"url": "added"}}])
        before = self._snapshot()
        with patch.object(hierarchical_lexical.index, "build_index",
                          side_effect=AssertionError("Unexpected hierarchy refresh")), \
                patch.object(late_interaction_mlateon, "prepare",
                             side_effect=AssertionError("Unexpected semantic refresh")):
            with self.assertRaises(ValueError):
                method.prepare(self.agent.path)
        self.assertEqual(self._snapshot(), before)

    def test_invalid_questions_stop_before_preparation_and_local_scorer(self):
        """No empty or malformed question can trigger retrieval, scoring or paid planning."""
        with patch.object(method, "prepare", side_effect=AssertionError("Unexpected preparation")):
            self.assertEqual(method.retrieve(" \n\t ", self.agent.path), [])
            for question in (None, 7, ["question"]):
                with self.subTest(question=question), self.assertRaises(ValueError):
                    method.retrieve(question, self.agent.path)
        self.assertEqual(self.scorer.calls, [])
        self.assertEqual(self.encoder.query_calls, [])


if __name__ == "__main__":
    unittest.main()
