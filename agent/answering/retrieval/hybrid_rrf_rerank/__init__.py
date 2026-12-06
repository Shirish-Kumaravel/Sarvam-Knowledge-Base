"""Read a larger hybrid candidate pool, rerank its text, then select final passages.

The existing hybrid methods and indexes remain unchanged. This method adds only
local question/passage scoring before the final sixteen-passage, six-per-article
selection. Source text and citation metadata are returned exactly as stored.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from .. import hybrid_rrf_weighted_k10 as hybrid
from ..passages import make_passage
from .reranker import DEFAULT_INSTRUCTION


SETTINGS = {**deepcopy(hybrid.SETTINGS),
            "rerank_candidates": 50,
            "reranker_input": "body",
            "reranker_instruction": DEFAULT_INSTRUCTION}


@lru_cache(maxsize=1)
def _get_reranker():
    """Load the separate local reranking model once, when this method needs it."""
    from .reranker import QwenReranker
    return QwenReranker()


def prepare(instance_path: Path) -> dict:
    """Reuse the existing indexes and record the additional model's identity.

    Hybrid preparation validates source content, saved passage coordinates and
    the embedding model. Copy its record before adding this method's settings,
    so preparing reranking cannot mutate a baseline record or shared dictionary.
    """
    started = time.perf_counter()
    prepared = deepcopy(hybrid.prepare(instance_path))
    prepared["method"] = "hybrid_rrf_rerank"
    prepared["settings"] = deepcopy(SETTINGS)
    prepared["reranker"] = deepcopy(_get_reranker().identity)
    prepared["preparation_elapsed_seconds"] = time.perf_counter() - started
    return prepared


def get_candidates(question: str, instance_path: Path, limit: int = 50) -> list[dict]:
    """Read prepared indexes and return an uncapped RRF shortlist as exact passages.

    The component searches retain their raw top-100 pools. Their union is
    deduplicated and ordered by the current 2:1 / constant-10 fusion. The article
    allowance is deliberately postponed until after reranking: setting the
    intermediate cap equal to the shortlist size cannot exclude a shortlist row.
    """
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if type(limit) is not int or limit < 1:
        raise ValueError("Candidate limit must be a positive integer")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    components = hybrid.weighted.equal_weight
    rows = hybrid.weighted.fuse_rankings(
        components._rank_bm25(question, instance_path),
        components._rank_dense(question, instance_path),
        top_k=limit,
        max_passages_per_article=limit,
        rrf_k=SETTINGS["rrf_k"],
    )
    passages = []
    with closing(components.dense_search._read_database(instance_path / "source.sqlite3")) as sources:
        for docid, start, end in rows:
            document = sources.execute(
                "SELECT body, metadata FROM documents WHERE docid = ?", (docid,),
            ).fetchone()
            passages.append(make_passage(document["body"], json.loads(document["metadata"]), start, end))
    return passages


def select_passages(candidates: list[dict], scores, *, top_k: int = 16,
                    max_passages_per_article: int = 6) -> list[dict]:
    """Rank finite scores and apply final limits, preserving RRF order on ties.

    The source-version hash identifies an article independently of optional URL
    metadata. Return original passage objects without changing their text,
    source fields, offsets or fingerprints.
    """
    if (type(top_k) is not int or top_k < 1
            or type(max_passages_per_article) is not int or max_passages_per_article < 1):
        raise ValueError("Selection requires positive integer limits")
    try:
        values = np.asarray(scores, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("Reranker must return one finite score per candidate") from None
    if values.shape != (len(candidates),) or not np.isfinite(values).all():
        raise ValueError("Reranker must return one finite score per candidate")

    counts, selected = Counter(), []
    for row in np.argsort(-values, kind="stable"):
        passage = candidates[int(row)]
        try:
            article = passage["metadata"]["location"]["document_sha256"]
        except (KeyError, TypeError):
            raise ValueError("A candidate needs an original source-version fingerprint") from None
        if not isinstance(article, str) or not article:
            raise ValueError("A candidate needs an original source-version fingerprint")
        if counts[article] >= max_passages_per_article:
            continue
        selected.append(passage)
        counts[article] += 1
        if len(selected) == top_k:
            break
    return selected


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Rerank body-only candidates locally and return the usual source passages."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []
    candidates = get_candidates(question, instance_path, limit=SETTINGS["rerank_candidates"])
    if not candidates:
        return []
    scores = _get_reranker().score(
        question, [passage["text"] for passage in candidates],
        instruction=SETTINGS["reranker_instruction"],
    )
    return select_passages(
        candidates, scores, top_k=SETTINGS["top_k"],
        max_passages_per_article=SETTINGS["max_passages_per_article"],
    )
