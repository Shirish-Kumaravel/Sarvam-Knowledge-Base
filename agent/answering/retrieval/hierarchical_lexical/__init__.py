"""Expose a standalone lexical hierarchy with zero model use during preparation.

Articles contain deterministic paragraph sections, each containing short word
windows. BM25 at these levels supplies discovery; the tree controls evidence
allocation and parent expansion. Retrieval returns exact original sections.
No generative API, encoder, model weights or model download is used here.
"""

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import time

from . import index, search


METHOD = "hierarchical_lexical"
SETTINGS = {
    "representation_version": 1,
    "max_articles": 6,
    "max_sections_per_article": 5,
    "articles_per_route": 8,
    "rrf_k": 10,
    # Saved ~7k answering-token requests measure ~10.7k with this local
    # tokenizer. Use 11k as a practical proxy allowance; API usage remains
    # authoritative. Matched-context experiments can supply per-question bounds.
    "max_input_tokens": 11000,
    "budget_counter": "local-mlateon-tokenizer-proxy-no-truncation",
    "target_section_words": 512,
    "max_section_words": 768,
    "leaf_words": 128,
    "overlap_words": 32,
    "tokenizer": "porter unicode61 remove_diacritics 2",
    "indexed_article": "original-metadata-and-body",
    "indexed_sections_and_leaves": "original-body-only",
    "parent_fusion": "equal-section-and-best-leaf-ranks",
    "article_fusion": "equal-article-and-best-section-ranks",
}


@lru_cache(maxsize=1)
def _get_tokenizer():
    """Read an existing local tokenizer solely for budget estimates, never model weights."""
    from tokenizers import Tokenizer
    path = Path(__file__).resolve().parents[4] / "data/models/mLateOn/tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    # Saved tokenizer settings can otherwise cap a count silently. Counting
    # must see the whole answering request, including source metadata and JSON.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def _count_tokens(messages: list[dict]) -> int:
    """Estimate the complete request with a local proxy; API usage remains authoritative."""
    text = json.dumps(messages, ensure_ascii=False)
    return len(_get_tokenizer().encode(text).ids)


def prepare(instance_path: Path) -> dict:
    """Build or reuse lexical representations only, preserving original ingestion records."""
    started = time.perf_counter()
    instance_path = Path(instance_path)
    record = index.find_existing(instance_path, SETTINGS)
    reused = record is not None
    if record is None:
        record = index.build_index(instance_path, SETTINGS)
    return {**deepcopy(record), "settings": deepcopy(SETTINGS), "reused": reused,
            "preparation_elapsed_seconds": time.perf_counter() - started}


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Use global word ranks and the hierarchy to select original source sections."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    if index.find_existing(instance_path, SETTINGS) is None:
        raise ValueError("Prepare the lexical hierarchy for current sources before retrieval")
    loaded = index.load_index(instance_path)
    directories, sections, leaves = index.rank_nodes(question, instance_path)
    ranked_sections = search.rank_sections(
        sections, leaves, {lid: row["section_id"] for lid, row in loaded["leaves"].items()},
        rrf_k=SETTINGS["rrf_k"])
    parents = {sid: row["docid"] for sid, row in loaded["sections"].items()}
    articles_with_evidence = set(parents.values())
    ranked_articles = search.rank_articles(
        [docid for docid in directories if docid in articles_with_evidence],
        ranked_sections, parents, articles_per_route=SETTINGS["articles_per_route"],
        max_articles=SETTINGS["max_articles"], rrf_k=SETTINGS["rrf_k"])
    originals = index.source_articles(instance_path, ranked_articles, loaded)
    return search.select_evidence(
        question, ranked_articles, ranked_sections, loaded["sections"], originals,
        _count_tokens, max_sections_per_article=SETTINGS["max_sections_per_article"],
        max_input_tokens=SETTINGS["max_input_tokens"])
