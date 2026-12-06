"""Fuse existing BM25 and body-only mLateOn rankings without rebuilding indexes.

This experiment replaces the Qwen branch of the saved hybrid with mLateOn.
Both branches provide their raw top 100 before any article cap. Weighted RRF
combines their positions, then selects sixteen passages with at most six from
one article. Original sources, representations and other methods stay intact.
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
from .. import late_interaction_mlateon as mlate_search
from ..bm25 import _query_expression
from ..passages import make_passage


METHOD = "hybrid_bm25_mlateon"
SETTINGS = {
    "candidate_pool_per_method": 100,
    "weights": {"bm25": 2.0, "mlateon": 1.0},
    "rrf_k": 10,
    "top_k": 16,
    "max_passages_per_article": 6,
    "passage_words": 128,
    "overlap_words": 32,
    "embedded_fields": ["body"],
}


def _index_paths(instance_path: Path) -> tuple[Path, Path]:
    """Locate the two prepared component files without creating any new data."""
    directory = Path(instance_path) / "retrieval"
    return (directory / "bm25_capped_128" / "index.sqlite3",
            directory / "late_interaction_mlateon" / "index.npz")


@lru_cache(maxsize=4)
def _check_alignment(word_path: str, word_modified_ns: int, word_size: int,
                     mlate_path: str, mlate_modified_ns: int, mlate_size: int) -> None:
    """Check once per file version that both branches refer to identical passages."""
    with closing(word_search._read_database(Path(word_path))) as database:
        word_rows = [(str(row["docid"]), int(row["start_char"]), int(row["end_char"]))
                     for row in database.execute(
                         "SELECT docid, start_char, end_char FROM passages ORDER BY rowid")]
    index = mlate_search._index(Path(mlate_path))
    mlate_rows = [(str(docid), int(start), int(end)) for docid, start, end in
                  zip(index["docids"], index["starts"], index["ends"])]
    if word_rows != mlate_rows:
        raise ValueError("Hybrid retrieval requires aligned BM25 and mLateOn passage locations")


def prepare(instance_path: Path) -> dict:
    """Validate and reuse completed indexes, refusing to rebuild missing or stale data."""
    started = time.perf_counter()
    instance_path = Path(instance_path)
    word_path, mlate_path = _index_paths(instance_path)
    if not word_path.is_file() or not mlate_path.is_file():
        raise ValueError("BM25 + mLateOn requires both existing component indexes")

    with closing(mlate_search._read_database(instance_path / "source.sqlite3")) as sources:
        summary = source_summary(sources)
    word_record = word_search._existing_index(word_path, summary["corpus_fingerprint"])
    if word_record is None:
        raise ValueError("The existing BM25 index is incompatible with the source corpus or settings")
    # Read the existing representation directly. Calling component prepare()
    # here could silently regenerate embeddings, which this experiment forbids.
    mlate_record = mlate_search._index(mlate_path)["record"]
    encoder = mlate_search._get_encoder()
    if (mlate_record["method"] != "late_interaction_mlateon"
            or mlate_record["settings"] != mlate_search.SETTINGS
            or mlate_record["corpus_fingerprint"] != summary["corpus_fingerprint"]
            or mlate_record["encoder"] != encoder.identity):
        raise ValueError("The existing mLateOn index is incompatible with the source corpus, settings or model")
    for record in (word_record, mlate_record):
        if (record["document_count"] != summary["document_count"]
                or record["settings"]["passage_words"] != SETTINGS["passage_words"]
                or record["settings"]["overlap_words"] != SETTINGS["overlap_words"]):
            raise ValueError("Hybrid retrieval requires matching source counts and passage settings")
    if word_record["passage_count"] != mlate_record["passage_count"]:
        raise ValueError("Hybrid retrieval requires matching component passage counts")

    word_stat, mlate_stat = word_path.stat(), mlate_path.stat()
    _check_alignment(str(word_path), word_stat.st_mtime_ns, word_stat.st_size,
                     str(mlate_path), mlate_stat.st_mtime_ns, mlate_stat.st_size)
    return {
        "method": METHOD, "settings": deepcopy(SETTINGS), **summary,
        "passage_count": mlate_record["passage_count"], "reused": True,
        "encoder": deepcopy(encoder.identity),
        "components": {"bm25": deepcopy(word_record), "mlateon": deepcopy(mlate_record)},
        "preparation_elapsed_seconds": time.perf_counter() - started,
    }


def _rank_bm25(question: str, instance_path: Path) -> list[tuple[str, int, int]]:
    """Read the raw top hundred body matches before applying final result limits."""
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


def _rank_mlateon(question: str, instance_path: Path) -> list[tuple[str, int, int]]:
    """Encode the question once, score all saved token vectors, and take uncapped ranks."""
    _, mlate_path = _index_paths(instance_path)
    index = mlate_search._index(mlate_path)
    if not index["record"]["passage_count"]:
        return []
    encoder = mlate_search._get_encoder()
    query = mlate_search._checked_vectors(encoder.encode_query(question), encoder.identity["dimensions"])
    if not len(query):
        raise ValueError("The mLateOn question has no token vectors")
    scores = np.asarray(encoder.score(query, index["passage_vectors"]), dtype=np.float32)
    if scores.shape != (index["record"]["passage_count"],) or not np.isfinite(scores).all():
        raise ValueError("mLateOn returned invalid passage scores")
    ranked = np.argsort(-scores, kind="stable")
    return [(str(index["docids"][row]), int(index["starts"][row]), int(index["ends"][row]))
            for row in ranked[:SETTINGS["candidate_pool_per_method"]]]


def fuse_rankings(bm25_rows: list[tuple[str, int, int]],
                  mlateon_rows: list[tuple[str, int, int]], *, top_k: int = 16,
                  max_passages_per_article: int = 6,
                  rrf_k: int = 10) -> list[tuple[str, int, int]]:
    """Add weighted rank contributions, then apply the shared final article cap.

    BM25 contributes 2/(k+rank), mLateOn 1/(k+rank). Duplicate rows contribute
    once per branch at their first rank. Ties follow best component rank, then
    document/range order, matching the existing weighted-hybrid convention.
    """
    if (type(top_k) is not int or top_k < 1
            or type(max_passages_per_article) is not int or max_passages_per_article < 1
            or type(rrf_k) is not int or rrf_k < 0):
        raise ValueError("Fusion requires positive integer limits and a nonnegative integer RRF constant")
    scores, best_ranks = {}, {}
    for name, ranking in (("bm25", bm25_rows), ("mlateon", mlateon_rows)):
        weight = SETTINGS["weights"][name]
        seen = set()
        for rank, row in enumerate(ranking, 1):
            key = tuple(row)
            if key in seen:
                continue
            seen.add(key)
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
    """Fuse both raw rankings and return exact source passages with citation locations."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []
    rows = fuse_rankings(
        _rank_bm25(question, instance_path), _rank_mlateon(question, instance_path),
        top_k=SETTINGS["top_k"], max_passages_per_article=SETTINGS["max_passages_per_article"],
        rrf_k=SETTINGS["rrf_k"],
    )
    passages = []
    with closing(mlate_search._read_database(instance_path / "source.sqlite3")) as sources:
        for docid, start, end in rows:
            document = sources.execute("SELECT body, metadata FROM documents WHERE docid = ?",
                                       (docid,)).fetchone()
            if document is None:
                raise ValueError("A fused passage has no matching source document")
            passages.append(make_passage(document["body"], json.loads(document["metadata"]), start, end))
    return passages
