"""Combine existing word-search and dense rankings with Reciprocal Rank Fusion.

This method owns candidate retrieval and fusion only. It requires the existing
128-word BM25 and body-only Qwen indexes; it never builds or duplicates them.
Original source text, baseline methods and their saved settings stay unchanged.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from ....instances.storage import source_summary
from .. import bm25_capped_128 as word_search
from .. import dense_qwen as dense_search
from ..bm25 import _query_expression
from ..passages import make_passage


SETTINGS = {
    "candidate_pool_per_method": 100,
    "rrf_k": 60,
    "top_k": 16,
    "max_passages_per_article": 6,
    "passage_words": 128,
    "overlap_words": 32,
}


def _index_paths(instance_path: Path) -> tuple[Path, Path]:
    """Locate the two existing component indexes without creating directories."""
    retrieval = Path(instance_path) / "retrieval"
    return (retrieval / "bm25_capped_128" / "index.sqlite3",
            retrieval / "dense_qwen" / "index.npz")


@lru_cache(maxsize=4)
def _check_alignment(word_path: str, word_modified_ns: int, word_size: int,
                     dense_path: str, dense_modified_ns: int, dense_size: int) -> None:
    """Verify shared passage identity once per saved pair of index files.

    A passage is the same candidate in both rankings only when its document and
    exact character range agree. File state in the cache key invalidates this
    check after an index replacement; it does not cache source-corpus validity.
    """
    with closing(word_search._read_database(Path(word_path))) as database:
        word_rows = [(str(row["docid"]), int(row["start_char"]), int(row["end_char"]))
                     for row in database.execute(
                         "SELECT docid, start_char, end_char FROM passages ORDER BY rowid")]
    index = dense_search._load_index(dense_path, dense_modified_ns)
    dense_rows = [(str(docid), int(start), int(end)) for docid, start, end in
                  zip(index["docids"], index["starts"], index["ends"])]
    if word_rows != dense_rows:
        raise ValueError("Hybrid retrieval requires aligned BM25 and dense passage locations")


def prepare(instance_path: Path) -> dict:
    """Validate and reuse both component indexes, refusing any missing/stale index."""
    started = time.perf_counter()
    instance_path = Path(instance_path)
    word_path, dense_path = _index_paths(instance_path)
    if not word_path.is_file() or not dense_path.is_file():
        raise ValueError("Hybrid retrieval requires existing BM25 and body-only dense indexes")

    with closing(dense_search._read_database(instance_path / "source.sqlite3")) as sources:
        summary = source_summary(sources)
    word_record = word_search._existing_index(word_path, summary["corpus_fingerprint"])
    if word_record is None:
        raise ValueError("The existing BM25 index is incompatible with the source corpus or settings")

    dense_record = dense_search._load_index(str(dense_path), dense_path.stat().st_mtime_ns)["record"]
    encoder = dense_search._get_encoder()
    if (dense_record["method"] != "dense_qwen"
            or dense_record["settings"] != dense_search.SETTINGS
            or dense_record["corpus_fingerprint"] != summary["corpus_fingerprint"]
            or dense_record["encoder"] != encoder.identity):
        raise ValueError("The existing dense index is incompatible with the source corpus, settings or model")
    for record in (word_record, dense_record):
        if (record["document_count"] != summary["document_count"]
                or record["settings"]["passage_words"] != SETTINGS["passage_words"]
                or record["settings"]["overlap_words"] != SETTINGS["overlap_words"]):
            raise ValueError("Hybrid retrieval requires matching source counts and passage settings")
    if word_record["passage_count"] != dense_record["passage_count"]:
        raise ValueError("Hybrid retrieval requires matching component passage counts")

    word_stat, dense_stat = word_path.stat(), dense_path.stat()
    _check_alignment(str(word_path), word_stat.st_mtime_ns, word_stat.st_size,
                     str(dense_path), dense_stat.st_mtime_ns, dense_stat.st_size)
    return {
        "method": "hybrid_rrf", "settings": deepcopy(SETTINGS), **summary,
        "passage_count": dense_record["passage_count"], "reused": True,
        "encoder": deepcopy(encoder.identity),
        "components": {"bm25": deepcopy(word_record), "dense": deepcopy(dense_record)},
        "preparation_elapsed_seconds": time.perf_counter() - started,
    }


def _rank_bm25(question: str, instance_path: Path) -> list[tuple[str, int, int]]:
    """Take raw BM25 candidates before applying the final article cap."""
    expression = _query_expression(question)
    if not expression:
        return []
    word_path, _ = _index_paths(instance_path)
    with closing(word_search._read_database(word_path)) as database:
        hits = database.execute(
            "SELECT docid, start_char, end_char FROM passages "
            "WHERE passages MATCH ? ORDER BY bm25(passages), rowid LIMIT ?",
            (expression, SETTINGS["candidate_pool_per_method"]),
        )
        return [(str(row["docid"]), int(row["start_char"]), int(row["end_char"])) for row in hits]


def _rank_dense(question: str, instance_path: Path) -> list[tuple[str, int, int]]:
    """Use the original question instruction and existing vectors for raw candidates."""
    _, dense_path = _index_paths(instance_path)
    index = dense_search._load_index(str(dense_path), dense_path.stat().st_mtime_ns)
    if not index["record"]["passage_count"]:
        return []
    query = dense_search._checked_vectors(
        [dense_search._get_encoder().encode_query(question)], 1,
        index["record"]["encoder"]["dimensions"],
    )[0]
    # All stored vectors are normalized, so dot product is exact cosine similarity.
    ranked = np.argsort(-(index["vectors"] @ query), kind="stable")
    return [(str(index["docids"][row]), int(index["starts"][row]), int(index["ends"][row]))
            for row in ranked[:SETTINGS["candidate_pool_per_method"]]]


def fuse_rankings(bm25_rows: list[tuple[str, int, int]],
                  dense_rows: list[tuple[str, int, int]], *, top_k: int = 16,
                  max_passages_per_article: int = 6,
                  rrf_k: int = 60) -> list[tuple[str, int, int]]:
    """Fuse equally weighted, one-based ranks, then enforce the final context allowance.

    Each distinct passage contributes at most once per component, at its first
    original rank. Ties use the best component rank, then document/range order.
    Component scores are never mixed because BM25 and cosine use different scales.
    """
    if (type(top_k) is not int or top_k < 1
            or type(max_passages_per_article) is not int or max_passages_per_article < 1
            or type(rrf_k) is not int or rrf_k < 0):
        raise ValueError("Fusion requires positive integer limits and a nonnegative integer RRF constant")
    scores, best_ranks = {}, {}
    for ranking in (bm25_rows, dense_rows):
        seen = set()
        for rank, row in enumerate(ranking, 1):
            key = tuple(row)
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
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
    """Return exact source passages from the fused BM25 and dense candidate rankings."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []
    rows = fuse_rankings(
        _rank_bm25(question, instance_path), _rank_dense(question, instance_path),
        top_k=SETTINGS["top_k"],
        max_passages_per_article=SETTINGS["max_passages_per_article"],
        rrf_k=SETTINGS["rrf_k"],
    )
    passages = []
    with closing(dense_search._read_database(instance_path / "source.sqlite3")) as sources:
        for docid, start, end in rows:
            document = sources.execute(
                "SELECT body, metadata FROM documents WHERE docid = ?", (docid,),
            ).fetchone()
            passages.append(make_passage(document["body"], json.loads(document["metadata"]), start, end))
    return passages
