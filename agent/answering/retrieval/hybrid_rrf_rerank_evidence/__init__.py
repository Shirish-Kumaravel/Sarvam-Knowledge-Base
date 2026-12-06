"""Test an evidence-focused instruction on the same hundred reranking candidates.

Only the local reranker's instruction changes. Candidate construction, existing
vectors, original question, model weights, passage records and final result
limits are reused from the preserved hundred-candidate experiment.
"""

from copy import deepcopy
from pathlib import Path
import time

from .. import hybrid_rrf_rerank as base
from .. import hybrid_rrf_rerank_100 as previous


EVIDENCE_INSTRUCTION = (
    "Retrieve passages that help verify or refute any specific factual condition "
    "in the question. A passage can be useful even when it covers only one "
    "condition and cannot answer the whole question. Prefer direct factual "
    "evidence over general discussion of the topic."
)
SETTINGS = {**deepcopy(previous.SETTINGS),
            "reranker_instruction": EVIDENCE_INSTRUCTION}


def prepare(instance_path: Path) -> dict:
    """Reuse the same indexes and model while recording the separate instruction."""
    started = time.perf_counter()
    prepared = deepcopy(previous.prepare(instance_path))
    prepared["method"] = "hybrid_rrf_rerank_evidence"
    prepared["settings"] = deepcopy(SETTINGS)
    prepared["preparation_elapsed_seconds"] = time.perf_counter() - started
    return prepared


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Rank unchanged body passages for evidence supporting any question condition."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []

    # The original full question and exact same hundred candidates are used;
    # the instruction applies only to each local question/passage scoring pair.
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
