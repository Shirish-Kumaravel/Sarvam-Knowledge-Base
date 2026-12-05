"""Fuse the existing BM25 and dense rankings with fixed 2:1 influence.

Only the fusion weights differ from hybrid_rrf. Its read-only index validation
and original top-100 candidate searches are reused, without changing that method,
the component indexes, the question embedding instruction or source storage.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import time

from .. import hybrid_rrf as equal_weight
from ..passages import make_passage


SETTINGS = {**deepcopy(equal_weight.SETTINGS),
            "weights": {"bm25": 2.0, "dense": 1.0}}


def prepare(instance_path: Path) -> dict:
    """Reuse both validated component indexes and record this method's weights.

    The shared preparation refuses missing or stale indexes; it does not build
    them. Copy its result before changing experiment metadata, so the original
    equal-weight method and its saved identity remain intact.
    """
    started = time.perf_counter()
    prepared = deepcopy(equal_weight.prepare(instance_path))
    prepared["method"] = "hybrid_rrf_weighted"
    prepared["settings"] = deepcopy(SETTINGS)
    prepared["preparation_elapsed_seconds"] = time.perf_counter() - started
    return prepared


def fuse_rankings(bm25_rows: list[tuple[str, int, int]],
                  dense_rows: list[tuple[str, int, int]], *, top_k: int = 16,
                  max_passages_per_article: int = 6,
                  rrf_k: int = 60) -> list[tuple[str, int, int]]:
    """Add twice the BM25 rank contribution, then apply the unchanged result limits.

    A candidate contributes at most once per list, at its first original rank.
    Missing candidates get no contribution from that list. Ties use the best
    component rank and then document/range order, exactly as in hybrid_rrf.
    """
    if (type(top_k) is not int or top_k < 1
            or type(max_passages_per_article) is not int or max_passages_per_article < 1
            or type(rrf_k) is not int or rrf_k < 0):
        raise ValueError("Fusion requires positive integer limits and a nonnegative integer RRF constant")
    scores, best_ranks = {}, {}
    for name, ranking in (("bm25", bm25_rows), ("dense", dense_rows)):
        weight = SETTINGS["weights"][name]
        seen = set()
        for rank, row in enumerate(ranking, 1):
            key = tuple(row)
            if key in seen:
                continue
            seen.add(key)
            # The only scoring change: BM25 contributes 2/(k+rank), dense 1/(k+rank).
            scores[key] = scores.get(key, 0.0) + weight / (rrf_k + rank)
            best_ranks[key] = min(best_ranks.get(key, rank), rank)

    ranked = sorted(scores, key=lambda row: (-scores[row], best_ranks[row], row))
    selected, counts = [], Counter()
    for row in ranked:
        if counts[row[0]] >= max_passages_per_article:
            continue
        selected.append(row)
        counts[row[0]] += 1
        if len(selected) == top_k:
            break
    return selected


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Return located body passages from the same candidates using weighted fusion."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []
    # Candidate retrieval stays identical to the preserved equal-weight method.
    rows = fuse_rankings(
        equal_weight._rank_bm25(question, instance_path),
        equal_weight._rank_dense(question, instance_path),
        top_k=SETTINGS["top_k"],
        max_passages_per_article=SETTINGS["max_passages_per_article"],
        rrf_k=SETTINGS["rrf_k"],
    )
    passages = []
    with closing(equal_weight.dense_search._read_database(instance_path / "source.sqlite3")) as sources:
        for docid, start, end in rows:
            document = sources.execute(
                "SELECT body, metadata FROM documents WHERE docid = ?", (docid,),
            ).fetchone()
            passages.append(make_passage(document["body"], json.loads(document["metadata"]), start, end))
    return passages
