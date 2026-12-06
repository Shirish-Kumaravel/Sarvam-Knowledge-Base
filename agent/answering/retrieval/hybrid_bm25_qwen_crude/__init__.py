"""Untuned BM25 + Qwen reference using the original 256-word passage settings.

Both branches search body text only. Each supplies up to 100 candidates, equal
reciprocal-rank votes combine them, and the first eight passages reach the model.
There is no article cap, query planning, metadata ranking or reranking. This
separate experiment does not change the selected Cisco-planned default.
"""

from contextlib import closing
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from ....instances.storage import source_summary
from .. import bm25 as word_search
from .. import dense_qwen as dense_search
from ..passages import make_passage


SETTINGS = {"candidate_pool_per_method": 100, "rrf_k": 60, "top_k": 8,
            "max_passages_per_article": None, "passage_words": 256, "overlap_words": 32}
DENSE_METHOD = "dense_qwen_256"
DENSE_SETTINGS = {**deepcopy(dense_search.SETTINGS), "passage_words": 256,
                  "overlap_words": 32, "top_k": 8, "max_passages_per_article": None}


def _index_paths(instance_path: Path) -> tuple[Path, Path]:
    """Reuse original BM25 passages and keep the new dense representation separate."""
    retrieval = Path(instance_path) / "retrieval"
    return retrieval / "bm25/index.sqlite3", retrieval / DENSE_METHOD / "index.npz"


@lru_cache(maxsize=4)
def _check_alignment(word_path: str, word_modified_ns: int, word_size: int,
                     dense_path: str, dense_modified_ns: int, dense_size: int) -> None:
    """Verify exact shared document/range identities after either index changes."""
    with closing(word_search._read_database(Path(word_path))) as database:
        word_rows = [(str(row["docid"]), int(row["start_char"]), int(row["end_char"]))
                     for row in database.execute(
                         "SELECT docid, start_char, end_char FROM passages ORDER BY rowid")]
    index = dense_search._load_index(dense_path, dense_modified_ns)
    dense_rows = [(str(docid), int(start), int(end)) for docid, start, end in
                  zip(index["docids"], index["starts"], index["ends"])]
    if word_rows != dense_rows:
        raise ValueError("Crude hybrid requires matching 256-word BM25 and dense passage locations")


def _checked_components(instance_path: Path) -> dict:
    """Validate completed indexes without starting preparation during retrieval."""
    started = time.perf_counter()
    word_path, dense_path = _index_paths(instance_path)
    if not word_path.is_file() or not dense_path.is_file():
        raise ValueError("Prepare the crude hybrid's BM25 and 256-word dense indexes first")
    with closing(dense_search._read_database(instance_path / "source.sqlite3")) as sources:
        summary = source_summary(sources)
    word_record = word_search._existing_index(word_path, summary["corpus_fingerprint"])
    dense_record = dense_search._load_index(str(dense_path), dense_path.stat().st_mtime_ns)["record"]
    encoder = dense_search._get_encoder()
    if word_record is None:
        raise ValueError("Original BM25 index is incompatible with the source corpus or settings")
    if (dense_record["method"] != DENSE_METHOD or dense_record["settings"] != DENSE_SETTINGS
            or dense_record["corpus_fingerprint"] != summary["corpus_fingerprint"]
            or dense_record["encoder"] != encoder.identity):
        raise ValueError("256-word dense index is incompatible with the corpus, settings or model")
    if (word_record["passage_count"] != dense_record["passage_count"]
            or any(record["document_count"] != summary["document_count"]
                   for record in (word_record, dense_record))):
        raise ValueError("Crude hybrid component counts do not match")
    word_stat, dense_stat = word_path.stat(), dense_path.stat()
    _check_alignment(str(word_path), word_stat.st_mtime_ns, word_stat.st_size,
                     str(dense_path), dense_stat.st_mtime_ns, dense_stat.st_size)
    return {"method": "hybrid_bm25_qwen_crude", "settings": deepcopy(SETTINGS), **summary,
            "passage_count": dense_record["passage_count"], "reused": True,
            "encoder": deepcopy(encoder.identity),
            "components": {"bm25": deepcopy(word_record), "dense": deepcopy(dense_record)},
            "preparation_elapsed_seconds": time.perf_counter() - started}


def prepare(instance_path: Path) -> dict:
    """Build/reuse 256-word indexes explicitly, before timed question retrieval."""
    started = time.perf_counter()
    instance_path = Path(instance_path)
    word_record = word_search.prepare(instance_path)
    dense_record = dense_search._prepare_index(instance_path, DENSE_METHOD, DENSE_SETTINGS)
    record = _checked_components(instance_path)
    record["components"] = {"bm25": word_record, "dense": dense_record}
    record["reused"] = word_record["reused"] and dense_record["reused"]
    record["preparation_elapsed_seconds"] = time.perf_counter() - started
    return record


def _rank_bm25(question: str, instance_path: Path) -> list[tuple[str, int, int]]:
    """Take up to 100 uncapped body-only word matches using SQLite's original BM25."""
    expression = word_search._query_expression(question)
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
    """Rank all body-only vectors by exact cosine, using the official query instruction."""
    _, dense_path = _index_paths(instance_path)
    index = dense_search._load_index(str(dense_path), dense_path.stat().st_mtime_ns)
    if not index["record"]["passage_count"]:
        return []
    query = dense_search._checked_vectors(
        [dense_search._get_encoder().encode_query(question)], 1,
        index["record"]["encoder"]["dimensions"],
    )[0]
    ranked = np.argsort(-(index["vectors"] @ query), kind="stable")
    return [(str(index["docids"][row]), int(index["starts"][row]), int(index["ends"][row]))
            for row in ranked[:SETTINGS["candidate_pool_per_method"]]]


def fuse_rankings(bm25_rows: list[tuple[str, int, int]],
                  dense_rows: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Give each branch equal 1/(60 + rank) votes and keep eight, without an article cap."""
    scores, best_ranks = {}, {}
    for ranking in (bm25_rows, dense_rows):
        seen = set()
        for rank, row in enumerate(ranking, 1):
            key = tuple(row)
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (SETTINGS["rrf_k"] + rank)
            best_ranks[key] = min(best_ranks.get(key, rank), rank)
    ranked = sorted(scores, key=lambda row: (-scores[row], best_ranks[row], row))
    return ranked[:SETTINGS["top_k"]]


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Return eight exact source slices, with unchanged metadata and citation locations."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = _checked_components(instance_path)
    if not prepared["passage_count"]:
        return []
    rows = fuse_rankings(_rank_bm25(question, instance_path), _rank_dense(question, instance_path))
    with closing(dense_search._read_database(instance_path / "source.sqlite3")) as sources:
        passages = []
        for docid, start, end in rows:
            document = sources.execute("SELECT body, metadata FROM documents WHERE docid = ?",
                                       (docid,)).fetchone()
            passages.append(make_passage(document["body"], json.loads(document["metadata"]), start, end))
    return passages
