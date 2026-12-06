"""Combine the lexical hierarchy with existing body-only mLateOn representations.

Both branches nominate original parent sections. The lexical branch uses the
hierarchy's section/leaf rankings; the semantic branch projects its existing
flat passage hits onto those same parents. Weighted RRF combines the section
orders before the existing hierarchy selects articles and whole source regions.
No document embeddings, summaries or generation calls are made here.
"""

from bisect import bisect_right
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import time

import numpy as np

from .. import hierarchical_lexical as hierarchy
from .. import late_interaction_mlateon as mlate_search


METHOD = "hybrid_hierarchical_mlateon"
SETTINGS = {
    "candidate_sections_per_method": 100,
    "weights": {"hierarchy": 2.0, "mlateon": 1.0},
    "rrf_k": 10,
    "max_articles": 6,
    "max_sections_per_article": 5,
    "articles_per_route": 8,
    "max_input_tokens": 11000,
    "budget_counter": "local-mlateon-tokenizer-proxy-no-truncation",
    "semantic_parent_mapping": "all-positive-overlaps-first-hit-largest-overlap-first",
    "semantic_parent_rank": "first-distinct-parent-in-complete-passage-ranking",
    "article_fusion": "equal-direct-article-and-best-fused-section-ranks",
    "evidence": "whole-original-hierarchical-sections",
    "document_embeddings": "reuse-existing-body-only-128-word-32-overlap",
}


def _semantic_index_path(instance_path: Path) -> Path:
    """Locate the saved token vectors without referring to the flat BM25 index."""
    return Path(instance_path) / "retrieval/late_interaction_mlateon/index.npz"


def prepare(instance_path: Path) -> dict:
    """Reuse document vectors and prepare only the inexpensive lexical hierarchy.

    A missing or incompatible semantic representation is an explicit error;
    this method never falls back to encoding source documents. Loading and
    checking the existing encoder/index happens before timed query retrieval.
    """
    started = time.perf_counter()
    instance_path = Path(instance_path)
    semantic_path = _semantic_index_path(instance_path)
    if not semantic_path.is_file():
        raise ValueError("Prepare the body-only mLateOn index before this hybrid")
    lexical_record = hierarchy.prepare(instance_path)
    semantic_record = mlate_search._index(semantic_path)["record"]
    encoder = mlate_search._get_encoder()
    if (semantic_record.get("method") != mlate_search.METHOD
            or semantic_record.get("settings") != mlate_search.SETTINGS
            or semantic_record.get("encoder") != encoder.identity
            or semantic_record.get("corpus_fingerprint") != lexical_record["corpus_fingerprint"]
            or semantic_record.get("document_count") != lexical_record["document_count"]):
        raise ValueError("The existing mLateOn index is incompatible with the current sources or model")
    return {
        "method": METHOD, "settings": deepcopy(SETTINGS),
        "corpus_fingerprint": lexical_record["corpus_fingerprint"],
        "document_count": lexical_record["document_count"],
        "section_count": lexical_record["section_count"],
        "passage_count": semantic_record["passage_count"],
        "lexical_leaf_count": lexical_record["passage_count"],
        "encoder": deepcopy(encoder.identity),
        "components": {"hierarchy": lexical_record, "mlateon": deepcopy(semantic_record)},
        "reused": lexical_record["reused"],
        "document_embedding_calls": 0, "preparation_generation_calls": 0,
        "preparation_elapsed_seconds": time.perf_counter() - started,
    }


def project_passages_to_sections(ranking: list[tuple[str, int, int]], sections: dict,
                                *, limit: int = 100) -> list[str]:
    """Project ranked semantic source ranges onto distinct canonical parents.

    Existing semantic windows can cross a new parent boundary. Nominate every
    parent sharing source characters rather than discard part of such a hit.
    For one crossing hit, the larger intersection comes first, then the earlier
    source region. A parent's first appearance supplies its compressed rank;
    repeated matches do not add votes. Scan until the distinct-parent limit.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("The parent-section limit must be a positive integer")
    by_article = defaultdict(list)
    for identifier, section in sections.items():
        by_article[section["docid"]].append(
            (section["start_char"], section["end_char"], identifier))
    for parents in by_article.values():
        parents.sort()
    ends = {docid: [parent[1] for parent in parents]
            for docid, parents in by_article.items()}
    result, seen = [], set()
    for docid, start, end in ranking:
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end):
            raise ValueError("A semantic passage has invalid source bounds")
        parents = by_article.get(docid)
        if not parents or start < parents[0][0] or end > parents[-1][1]:
            raise ValueError("A semantic passage has no matching source sections")
        overlaps = []
        first = bisect_right(ends[docid], start)
        for parent_start, parent_end, identifier in parents[first:]:
            if parent_start >= end:
                break
            overlap = min(end, parent_end) - max(start, parent_start)
            if overlap > 0:
                overlaps.append((-overlap, parent_start, identifier))
        if not overlaps:
            raise ValueError("A semantic passage has no overlapping source section")
        for _, _, identifier in sorted(overlaps):
            if identifier not in seen:
                seen.add(identifier)
                result.append(identifier)
                if len(result) == limit:
                    return result
    return result


def _rank_mlateon_sections(question: str, instance_path: Path, sections: dict) -> list[str]:
    """Encode the question once and rank parents using the saved passage vectors.

    All passages are already scored by exact MaxSim. Scan that full order until
    obtaining one hundred distinct sections, instead of truncating one hundred
    passage hits and leaving the semantic branch with fewer parent candidates.
    """
    index = mlate_search._index(_semantic_index_path(instance_path))
    if not index["record"]["passage_count"]:
        return []
    encoder = mlate_search._get_encoder()
    query = mlate_search._checked_vectors(
        encoder.encode_query(question), encoder.identity["dimensions"])
    if not len(query):
        raise ValueError("The mLateOn question has no token vectors")
    scores = np.asarray(encoder.score(query, index["passage_vectors"]), dtype=np.float32)
    if scores.shape != (index["record"]["passage_count"],) or not np.isfinite(scores).all():
        raise ValueError("mLateOn returned invalid passage scores")
    order = np.argsort(-scores, kind="stable")
    rows = [(str(index["docids"][row]), int(index["starts"][row]), int(index["ends"][row]))
            for row in order]
    return project_passages_to_sections(
        rows, sections, limit=SETTINGS["candidate_sections_per_method"])


def _rank_sections(question: str, instance_path: Path, loaded: dict) -> tuple[list[str], list[str]]:
    """Fuse hierarchical lexical and semantic rankings using the same section IDs."""
    articles, sections, leaves = hierarchy.index.rank_nodes(question, instance_path)
    lexical_sections = hierarchy.search.rank_sections(
        sections, leaves,
        {identifier: row["section_id"] for identifier, row in loaded["leaves"].items()},
        rrf_k=SETTINGS["rrf_k"])
    semantic_sections = _rank_mlateon_sections(question, instance_path, loaded["sections"])
    combined = hierarchy.search.fused_ranking(
        lexical_sections[:SETTINGS["candidate_sections_per_method"]], semantic_sections,
        first_weight=SETTINGS["weights"]["hierarchy"],
        second_weight=SETTINGS["weights"]["mlateon"], rrf_k=SETTINGS["rrf_k"])
    return articles, combined


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Select original sections after semantic-assisted hierarchical discovery."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["section_count"]:
        return []
    loaded = hierarchy.index.load_index(instance_path)
    article_ranks, section_ranks = _rank_sections(question, instance_path, loaded)
    parents = {identifier: row["docid"] for identifier, row in loaded["sections"].items()}
    available_articles = {parents[identifier] for identifier in section_ranks}
    selected_articles = hierarchy.search.rank_articles(
        [docid for docid in article_ranks if docid in available_articles],
        section_ranks, parents, articles_per_route=SETTINGS["articles_per_route"],
        max_articles=SETTINGS["max_articles"], rrf_k=SETTINGS["rrf_k"])
    originals = hierarchy.index.source_articles(instance_path, selected_articles, loaded)
    return hierarchy.search.select_evidence(
        question, selected_articles, section_ranks, loaded["sections"], originals,
        hierarchy._count_tokens, max_sections_per_article=SETTINGS["max_sections_per_article"],
        max_input_tokens=SETTINGS["max_input_tokens"])
