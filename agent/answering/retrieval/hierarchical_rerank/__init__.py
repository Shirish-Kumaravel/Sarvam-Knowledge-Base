"""Rerank the hierarchy's complete candidate collection before choosing articles.

Preparation reuses the model-free hierarchy, body-only mLateOn vectors and local
Qwen reranker. Retrieval scores whole original sections, then applies the
hierarchy's existing article/section allowances and complete-request budget.
No question planner, source generation or document encoding is used.
"""

from copy import deepcopy
from pathlib import Path
import time

import numpy as np

from .. import hierarchical_lexical as hierarchy
from .. import hybrid_hierarchical_mlateon as discovery
from .. import hybrid_rrf_rerank as reranking
from ..hybrid_rrf_rerank.reranker import DEFAULT_INSTRUCTION
from ..passages import make_passage


METHOD = "hierarchical_rerank"
SETTINGS = {
    **deepcopy(discovery.SETTINGS),
    "rerank_candidates": "complete-unique-section-union-before-article-selection",
    "reranker_input": "whole-original-section-body",
    "reranker_instruction": DEFAULT_INSTRUCTION,
    "article_selection": "first-six-distinct-parents-in-reranker-order",
    "section_selection": "best-per-selected-article-then-global-reranker-order",
    "score_ties": "original-fused-section-rank",
    "truncation": False,
}
# These old discovery settings describe an article gate that this variant
# deliberately replaces. They must not appear as active settings in its record.
SETTINGS.pop("articles_per_route")
SETTINGS.pop("article_fusion")


def prepare(instance_path: Path) -> dict:
    """Validate existing representations and load the already-downloaded reranker.

    Refuse a missing/stale hierarchy rather than building or repairing it.
    Discovery's reuse checks also reject incompatible source vectors. Model
    loading happens before timed query retrieval in the benchmark workflow.
    """
    started = time.perf_counter()
    instance_path = Path(instance_path)
    if hierarchy.index.find_existing(instance_path, hierarchy.SETTINGS) is None:
        raise ValueError("Prepare the existing lexical hierarchy before reranking it")
    prepared = deepcopy(discovery.prepare(instance_path))
    prepared.update({
        "method": METHOD,
        "settings": deepcopy(SETTINGS),
        "reranker": deepcopy(reranking._get_reranker().identity),
        "reused": True,
        "document_embedding_calls": 0,
        "preparation_generation_calls": 0,
        "preparation_elapsed_seconds": time.perf_counter() - started,
    })
    return prepared


def get_candidates(question: str, instance_path: Path) -> dict:
    """Materialize every fused parent section, without an early article cutoff.

    The original discovery method supplies up to 100 distinct lexical parents
    and 100 semantic parents. Their complete unique union is retained: there is
    no additional top-100 shortlist or six-article nomination gate here.
    """
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return {"article_ranking": [], "section_ranking": [], "section_ids": [],
                "sections": {}, "articles": {}, "passages": []}
    instance_path = Path(instance_path)
    loaded = hierarchy.index.load_index(instance_path)
    article_ranking, section_ranking = discovery._rank_sections(question, instance_path, loaded)
    section_ids = list(dict.fromkeys(section_ranking))
    docids = list(dict.fromkeys(loaded["sections"][sid]["docid"] for sid in section_ids))
    articles = hierarchy.index.source_articles(instance_path, docids, loaded)
    passages = []
    for sid in section_ids:
        section = loaded["sections"][sid]
        article = articles[section["docid"]]
        passages.append(make_passage(article["body"], article["metadata"],
                                     section["start_char"], section["end_char"]))
    return {"article_ranking": article_ranking, "section_ranking": section_ids,
            "section_ids": section_ids, "sections": loaded["sections"],
            "articles": articles, "passages": passages}


def select_evidence(question: str, candidates: dict, scores, *,
                    max_articles: int = 6, max_sections_per_article: int = 5,
                    max_input_tokens: int = 11000, count_tokens=None) -> list[dict]:
    """Use reranker order for article choice and whole-section evidence packing.

    Ties keep the original fused section order. Choose articles before packing,
    then reuse the hierarchy's best-section-per-article pass and global fill.
    An oversized section is skipped whole, never shortened. There is no special
    article backfill after budgeting; both allocation stages remain explicit.
    """
    hierarchy.search._positive_limit(max_articles, "max_articles")
    try:
        values = np.asarray(scores, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("Reranker must return one finite score per candidate section") from None
    section_ids = candidates["section_ids"]
    if values.shape != (len(section_ids),) or not np.isfinite(values).all():
        raise ValueError("Reranker must return one finite score per candidate section")
    if len(candidates["passages"]) != len(section_ids) or len(set(section_ids)) != len(section_ids):
        raise ValueError("Candidate passages must align with unique section identities")
    ranking = [section_ids[int(row)] for row in np.argsort(-values, kind="stable")]
    articles = list(dict.fromkeys(candidates["sections"][sid]["docid"]
                                 for sid in ranking))[:max_articles]
    return hierarchy.search.select_evidence(
        question, articles, ranking, candidates["sections"], candidates["articles"],
        hierarchy._count_tokens if count_tokens is None else count_tokens,
        max_sections_per_article=max_sections_per_article,
        max_input_tokens=max_input_tokens,
    )


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Discover once, score every complete section locally and return original text."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["section_count"]:
        return []
    candidates = get_candidates(question, instance_path)
    if not candidates["passages"]:
        return []
    scores = reranking._get_reranker().score(
        question, [passage["text"] for passage in candidates["passages"]],
        instruction=SETTINGS["reranker_instruction"],
    )
    return select_evidence(
        question, candidates, scores,
        max_articles=SETTINGS["max_articles"],
        max_sections_per_article=SETTINGS["max_sections_per_article"],
        max_input_tokens=SETTINGS["max_input_tokens"],
    )
