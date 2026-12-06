"""Offer the same local reranker one hundred candidates instead of fifty.

Only the shortlist size changes. All candidate searches, model settings, scoring
instruction, source passages and final result limits are reused from the separate
50-candidate method, whose code and settings remain unchanged.
"""

from copy import deepcopy
from pathlib import Path
import time

from .. import hybrid_rrf_rerank as base


SETTINGS = {**deepcopy(base.SETTINGS), "rerank_candidates": 100}


def prepare(instance_path: Path) -> dict:
    """Reuse validated indexes and the local model, recording the larger shortlist."""
    started = time.perf_counter()
    prepared = deepcopy(base.prepare(instance_path))
    prepared["method"] = "hybrid_rrf_rerank_100"
    prepared["settings"] = deepcopy(SETTINGS)
    prepared["preparation_elapsed_seconds"] = time.perf_counter() - started
    return prepared


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Score one hundred body-only candidates, then keep sixteen with cap six."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []

    # Candidate construction retains the original BM25/dense pools and RRF
    # settings. The article cap still applies only to final reranked results.
    candidates = base.get_candidates(question, instance_path, limit=SETTINGS["rerank_candidates"])
    if not candidates:
        return []
    scores = base._get_reranker().score(
        question, [passage["text"] for passage in candidates],
        instruction=SETTINGS["reranker_instruction"],
    )
    return base.select_passages(
        candidates, scores, top_k=SETTINGS["top_k"],
        max_passages_per_article=SETTINGS["max_passages_per_article"],
    )
