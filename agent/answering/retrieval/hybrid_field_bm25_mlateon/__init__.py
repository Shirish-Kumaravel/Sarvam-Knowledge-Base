"""Search article fields with weighted BM25, then fuse with existing mLateOn.

Only the word-search branch changes. This method builds its own small FTS5
index from the existing passage coordinates and authoritative source metadata.
It reuses mLateOn token vectors without regenerating embeddings. Every question
uses the same fields and weights; there is no publisher-specific query parser.
"""

from contextlib import closing
from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

from ....instances.storage import source_summary
from .. import hybrid_bm25_mlateon as base_hybrid
from ..bm25 import _query_expression
from ..passages import make_passage


METHOD = "hybrid_field_bm25_mlateon"
word_search = base_hybrid.word_search
mlate_search = base_hybrid.mlate_search
SETTINGS = {
    **deepcopy(base_hybrid.SETTINGS),
    "indexed_fields": ["body", "title", "publisher"],
    "field_weights": {"body": 1.0, "title": 2.0, "publisher": 2.0},
    "metadata_fields": {"title": "title", "publisher": "source"},
    "word_scoring": "sqlite_fts5_column_weighted_bm25",
    "tokenizer": word_search.SETTINGS["tokenizer"],
}


def _index_paths(instance_path: Path) -> tuple[Path, Path]:
    """Locate the new word index and existing neural index without creating them."""
    directory = Path(instance_path) / "retrieval"
    return (directory / METHOD / "index.sqlite3",
            directory / "late_interaction_mlateon" / "index.npz")


def _metadata_text(metadata: dict, field: str) -> str:
    """Index supplied string values only, leaving absent or non-string fields blank."""
    value = metadata.get(field)
    return value if isinstance(value, str) else ""


def _field_rows(sources: sqlite3.Connection, baseline: sqlite3.Connection):
    """Copy exact existing passage text/ranges and attach unchanged article fields."""
    documents = {row["docid"]: row for row in sources.execute(
        "SELECT docid, body, metadata FROM documents ORDER BY docid")}
    for row in baseline.execute(
            "SELECT text, docid, start_char, end_char FROM passages ORDER BY rowid"):
        document = documents.get(row["docid"])
        start, end = row["start_char"], row["end_char"]
        if (document is None or type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(document["body"])
                or row["text"] != document["body"][start:end]):
            raise ValueError("The existing word passage differs from its original source slice")
        metadata = json.loads(document["metadata"])
        yield (row["text"], _metadata_text(metadata, "title"),
               _metadata_text(metadata, "source"), row["docid"], start, end)


def _existing_index(path: Path, prepared: dict) -> dict | None:
    """Reuse only this method's complete field index for the exact source/index identity."""
    if not path.is_file():
        return None
    try:
        with closing(word_search._read_database(path)) as database:
            record = json.loads(database.execute("SELECT record FROM index_info").fetchone()[0])
        if (record["method"] == METHOD and record["settings"] == SETTINGS
                and record["corpus_fingerprint"] == prepared["corpus_fingerprint"]
                and record["document_count"] == prepared["document_count"]
                and record["passage_count"] == prepared["passage_count"]
                and record["source_word_index"] == prepared["components"]["bm25"]):
            return record
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError):
        # Only this method's disposable index may be replaced. The required
        # original word and mLateOn indexes are validated separately and never rebuilt.
        return None
    return None


def _prepare_field_index(instance_path: Path, prepared: dict) -> dict:
    """Atomically build the field index without changing sources or old representations."""
    started = time.perf_counter()
    path, _ = _index_paths(instance_path)
    baseline_path = instance_path / "retrieval/bm25_capped_128/index.sqlite3"
    existing = _existing_index(path, prepared)
    if existing is not None:
        return {**deepcopy(existing), "reused": True}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".index-{uuid4().hex}.sqlite3")
    try:
        with closing(word_search._read_database(instance_path / "source.sqlite3")) as sources, \
                closing(word_search._read_database(baseline_path)) as baseline:
            sources.execute("BEGIN")
            summary = source_summary(sources)
            if any(summary[key] != prepared[key] for key in summary):
                raise ValueError("Source content changed during field-index preparation")
            with closing(sqlite3.connect(temporary)) as index:
                with index:
                    index.execute(
                        "CREATE VIRTUAL TABLE passages USING fts5("
                        "body, title, publisher, docid UNINDEXED, start_char UNINDEXED, end_char UNINDEXED, "
                        "tokenize='porter unicode61 remove_diacritics 2')")
                    count = 0
                    for values in _field_rows(sources, baseline):
                        index.execute("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)", values)
                        count += 1
                    if count != prepared["passage_count"]:
                        raise ValueError("Field-index passage count differs from existing representations")
                    record = {"method": METHOD, "settings": deepcopy(SETTINGS), **summary,
                              "passage_count": count,
                              "source_word_index": deepcopy(prepared["components"]["bm25"]),
                              "sqlite_version": sqlite3.sqlite_version,
                              "build_elapsed_seconds": time.perf_counter() - started}
                    index.execute("CREATE TABLE index_info (record TEXT NOT NULL)")
                    index.execute("INSERT INTO index_info VALUES (?)", (json.dumps(record),))
        # Partial construction stays private. A failure preserves any previously
        # completed field index as well as both original representations.
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {**deepcopy(record), "reused": False}


@lru_cache(maxsize=4)
def _check_alignment(field_path: str, field_modified_ns: int, field_size: int,
                     baseline_path: str, baseline_modified_ns: int, baseline_size: int,
                     source_path: str, source_modified_ns: int, source_size: int) -> None:
    """Check all stored fields and source coordinates once per published file version."""
    with closing(word_search._read_database(Path(source_path))) as sources, \
            closing(word_search._read_database(Path(baseline_path))) as baseline, \
            closing(word_search._read_database(Path(field_path))) as index:
        expected = list(_field_rows(sources, baseline))
        actual = [tuple(row) for row in index.execute(
            "SELECT body,title,publisher,docid,start_char,end_char FROM passages ORDER BY rowid")]
    if actual != expected:
        raise ValueError("Field-index text, metadata or passage coordinates differ from original sources")


def prepare(instance_path: Path) -> dict:
    """Validate existing embeddings and prepare only the additional word-search index."""
    started = time.perf_counter()
    instance_path = Path(instance_path)
    # This existing hybrid prepare() is read-only: missing or stale components
    # fail rather than triggering embedding generation or source ingestion.
    prepared = base_hybrid.prepare(instance_path)
    field = _prepare_field_index(instance_path, prepared)
    field_path, _ = _index_paths(instance_path)
    baseline_path = instance_path / "retrieval/bm25_capped_128/index.sqlite3"
    source_path = instance_path / "source.sqlite3"
    signatures = []
    for path in (field_path, baseline_path, source_path):
        stat = path.stat()
        signatures.extend((str(path), stat.st_mtime_ns, stat.st_size))
    _check_alignment(*signatures)
    return {"method": METHOD, "settings": deepcopy(SETTINGS),
            "document_count": prepared["document_count"],
            "corpus_fingerprint": prepared["corpus_fingerprint"],
            "passage_count": prepared["passage_count"], "reused": field["reused"],
            "encoder": deepcopy(prepared["encoder"]),
            "components": {"bm25": field, "mlateon": deepcopy(prepared["components"]["mlateon"])},
            "preparation_elapsed_seconds": time.perf_counter() - started}


def _rank_bm25(question: str, instance_path: Path) -> list[tuple[str, int, int]]:
    """Search all three fields with fixed global weights and no question-specific filters."""
    expression = _query_expression(question)
    if not expression:
        return []
    path, _ = _index_paths(instance_path)
    weights = SETTINGS["field_weights"]
    with closing(word_search._read_database(path)) as database:
        hits = database.execute(
            "SELECT docid,start_char,end_char FROM passages WHERE passages MATCH ? "
            "ORDER BY bm25(passages, ?, ?, ?, 0.0, 0.0, 0.0), rowid LIMIT ?",
            (expression, weights["body"], weights["title"], weights["publisher"],
             SETTINGS["candidate_pool_per_method"]))
        return [(str(row["docid"]), int(row["start_char"]), int(row["end_char"])) for row in hits]


def _rank_mlateon(question: str, instance_path: Path) -> list[tuple[str, int, int]]:
    """Reuse the unchanged body-only mLateOn raw ranking and question encoding."""
    return base_hybrid._rank_mlateon(question, instance_path)


def fuse_rankings(bm25_rows: list[tuple[str, int, int]],
                  mlateon_rows: list[tuple[str, int, int]], *, top_k: int = 16,
                  max_passages_per_article: int = 6,
                  rrf_k: int = 10) -> list[tuple[str, int, int]]:
    """Keep the existing two-to-one RRF and final-cap policy exactly unchanged."""
    return base_hybrid.fuse_rankings(bm25_rows, mlateon_rows, top_k=top_k,
                                    max_passages_per_article=max_passages_per_article,
                                    rrf_k=rrf_k)


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Fuse raw top-100 rankings and return sixteen original, precisely located passages."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []
    rows = fuse_rankings(_rank_bm25(question, instance_path), _rank_mlateon(question, instance_path),
                         top_k=SETTINGS["top_k"],
                         max_passages_per_article=SETTINGS["max_passages_per_article"],
                         rrf_k=SETTINGS["rrf_k"])
    passages = []
    with closing(word_search._read_database(instance_path / "source.sqlite3")) as sources:
        for docid, start, end in rows:
            document = sources.execute("SELECT body,metadata FROM documents WHERE docid=?", (docid,)).fetchone()
            if document is None:
                raise ValueError("A fused passage has no matching source document")
            passages.append(make_passage(document["body"], json.loads(document["metadata"]), start, end))
    return passages
