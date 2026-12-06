"""Choose complementary original passages from the unchanged hybrid candidates.

Preparation reuses the existing aligned BM25 and body-only mLateOn indexes.
Each question produces the same raw top-hundred lists as the saved hybrid.
Their complete union is selected collectively by additional query-token
coverage, rather than taking the first sixteen independent relevance scores.
No document encoding, generated preparation text, or new search index is used.
"""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

from .. import hybrid_bm25_mlateon as baseline
from ..passages import make_passage
from . import profiles
from .selection import select_collectively


METHOD = "collective_selection"
SETTINGS = {
    "candidate_pool_per_method": 100,
    "candidate_methods": ["bm25_capped_128", "late_interaction_mlateon"],
    "candidate_tie_order": "complete-uncapped-rrf-bm25-2-mlateon-1-k10",
    "selection": "greedy-additional-query-token-maxsim-coverage",
    "coverage_baseline": 0.0,
    "question_token_weights": "equal-all-retained-model-tokens",
    "zero_gain_policy": "fill-remaining-allowance-in-candidate-order",
    "top_k": 16,
    "max_passages_per_article": 6,
    "passage_words": 128,
    "overlap_words": 32,
    "embedded_fields": ["body"],
}


def prepare(instance_path: Path) -> dict:
    """Validate and reuse both original component indexes without rebuilding them."""
    started = time.perf_counter()
    expected = {"candidate_pool_per_method": 100, "weights": {"bm25": 2.0, "mlateon": 1.0},
                "rrf_k": 10, "passage_words": 128, "overlap_words": 32}
    if any(baseline.SETTINGS[key] != value for key, value in expected.items()):
        raise ValueError("The candidate generator differs from the declared saved hybrid")
    record = baseline.prepare(Path(instance_path))
    return {
        **record, "method": METHOD, "settings": deepcopy(SETTINGS),
        "candidate_generator_settings": deepcopy(baseline.SETTINGS),
        "document_embedding_calls": 0, "preparation_generation_calls": 0,
        "preparation_elapsed_seconds": time.perf_counter() - started,
    }


def _candidate_profiles(question: str, instance_path: Path, index: dict) -> tuple[list[tuple], np.ndarray]:
    """Produce the frozen hybrid candidate union and each token's semantic support.

    Use the unchanged scalar scorer for semantic candidate discovery, ensuring
    that changing selection does not also change the initial top-hundred list.
    Encode the question once, then reuse it to compute the candidate profiles.
    RRF orders exact collective-gain ties only; it adds no coverage reward.
    """
    encoder = baseline.mlate_search._get_encoder()
    query = baseline.mlate_search._checked_vectors(
        encoder.encode_query(question), encoder.identity["dimensions"])
    if not len(query):
        raise ValueError("The mLateOn question has no token vectors")
    scores = np.asarray(encoder.score(query, index["passage_vectors"]), dtype=np.float32)
    if scores.shape != (index["record"]["passage_count"],) or not np.isfinite(scores).all():
        raise ValueError("mLateOn returned invalid passage scores")
    order = np.argsort(-scores, kind="stable")[:SETTINGS["candidate_pool_per_method"]]
    semantic_rows = [(str(index["docids"][row]), int(index["starts"][row]), int(index["ends"][row]))
                     for row in order]
    word_rows = baseline._rank_bm25(question, instance_path)
    size = len(set(word_rows) | set(semantic_rows))
    if not size:
        return [], np.empty((0, len(query)), dtype=np.float32)
    # With the article allowance set to the union size, the original fusion
    # helper returns every unique candidate, without applying the final cap.
    rows = baseline.fuse_rankings(
        word_rows, semantic_rows, top_k=size, max_passages_per_article=size,
        rrf_k=baseline.SETTINGS["rrf_k"])
    positions = {(str(docid), int(start), int(end)): position
                 for position, (docid, start, end) in enumerate(
                     zip(index["docids"], index["starts"], index["ends"]))}
    try:
        vectors = [index["passage_vectors"][positions[row]] for row in rows]
    except KeyError as error:
        raise ValueError("A word-search candidate lacks aligned semantic vectors") from error
    return rows, profiles.token_profiles(query, vectors, encoder)


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Return sixteen collectively selected original passages with exact source locations."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    record = prepare(instance_path)
    if not record["passage_count"]:
        return []
    _, semantic_path = baseline._index_paths(instance_path)
    index = baseline.mlate_search._index(semantic_path)
    rows, matrix = _candidate_profiles(question, instance_path, index)
    selected, _ = select_collectively(
        rows, matrix, top_k=SETTINGS["top_k"],
        max_passages_per_article=SETTINGS["max_passages_per_article"])
    passages = []
    with closing(baseline.mlate_search._read_database(instance_path / "source.sqlite3")) as sources:
        for docid, start, end in selected:
            source = sources.execute("SELECT body, metadata FROM documents WHERE docid=?",
                                     (docid,)).fetchone()
            if source is None:
                raise ValueError("A selected passage has no matching original source")
            passages.append(make_passage(source["body"], json.loads(source["metadata"]), start, end))
    return passages
