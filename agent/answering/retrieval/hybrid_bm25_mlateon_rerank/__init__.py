"""Rerank short BM25/mLateOn candidates using the existing local Qwen model.

This method changes the candidate generator of the earlier reranking experiment
from BM25/Qwen dense to BM25/mLateOn. It reuses source records and both completed
indexes. Candidate ranking, numerical reranking and final selection remain
separate, with no early article cap or new document representations.
"""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import time

from .. import hybrid_bm25_mlateon as hybrid
from .. import hybrid_rrf_rerank as reranking
from ..hybrid_rrf_rerank.reranker import DEFAULT_INSTRUCTION
from ..passages import make_passage


METHOD = "hybrid_bm25_mlateon_rerank"
SETTINGS = {
    **deepcopy(hybrid.SETTINGS),
    "rerank_candidates": 100,
    "reranker_input": "body",
    "reranker_instruction": DEFAULT_INSTRUCTION,
}


def prepare(instance_path: Path) -> dict:
    """Validate both existing indexes and load the already-downloaded reranker.

    The base hybrid refuses absent or stale representations. It never calls
    component preparation here, so this experiment cannot start source encoding
    or repair a baseline index. Copy its record before adding experiment fields.
    """
    started = time.perf_counter()
    prepared = deepcopy(hybrid.prepare(Path(instance_path)))
    prepared.update({
        "method": METHOD,
        "settings": deepcopy(SETTINGS),
        "reranker": deepcopy(reranking._get_reranker().identity),
        "document_embedding_calls": 0,
        "preparation_generation_calls": 0,
        "preparation_elapsed_seconds": time.perf_counter() - started,
    })
    return prepared


def get_candidates(question: str, instance_path: Path, limit: int = 100) -> list[dict]:
    """Return the full short-passage shortlist before applying any article cap.

    Both raw branches keep their established hundred hits. Their exact-location
    union is fused with the base hybrid's 2:1 weights and constant ten. Setting
    the intermediate article allowance to the shortlist limit cannot remove a
    row before the reranker has evaluated it.
    """
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if type(limit) is not int or limit < 1:
        raise ValueError("Candidate limit must be a positive integer")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    rows = hybrid.fuse_rankings(
        hybrid._rank_bm25(question, instance_path),
        hybrid._rank_mlateon(question, instance_path),
        top_k=limit, max_passages_per_article=limit, rrf_k=SETTINGS["rrf_k"],
    )
    passages = []
    with closing(hybrid.mlate_search._read_database(instance_path / "source.sqlite3")) as sources:
        for docid, start, end in rows:
            document = sources.execute("SELECT body,metadata FROM documents WHERE docid=?",
                                       (docid,)).fetchone()
            if document is None:
                raise ValueError("A reranking candidate has no matching source document")
            passages.append(make_passage(document["body"], json.loads(document["metadata"]),
                                         start, end))
    return passages


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Score one hundred short body passages locally, then keep sixteen with cap six."""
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
    scores = reranking._get_reranker().score(
        question, [passage["text"] for passage in candidates],
        instruction=SETTINGS["reranker_instruction"],
    )
    return reranking.select_passages(
        candidates, scores, top_k=SETTINGS["top_k"],
        max_passages_per_article=SETTINGS["max_passages_per_article"],
    )
