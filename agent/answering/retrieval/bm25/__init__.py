"""Retrieve exact source passages with SQLite FTS5's built-in BM25 ranking.

Preparation reads source records without changing them and saves a disposable
search index beneath the instance. Queries search body text only: metadata is
returned for citations, but does not influence ranking. The settings below are
declared baseline choices, not an assertion that these values are optimal.
"""

from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from uuid import uuid4

from ....instances.storage import source_summary
from ..passages import make_passage


SETTINGS = {
    "implementation": "sqlite_fts5_bm25",
    "representation_version": 1,
    "indexed_fields": ["body"],
    "passage_words": 256,
    "overlap_words": 32,
    "top_k": 8,
    "tokenizer": "porter unicode61 remove_diacritics 2",
    "bm25_k1": 1.2,
    "bm25_b": 0.75,
    "query_operator": "OR",
    "tie_break": "passage_rowid_ascending",
}


def _read_database(path: Path) -> sqlite3.Connection:
    """Open an existing database read-only, without creating a file on a typo."""
    database = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    return database


def _ranges(body: str):
    """Cover every character in a nonblank body using overlapping word windows."""
    words = list(re.finditer(r"\S+", body))
    start_word = 0
    while start_word < len(words):
        end_word = min(start_word + SETTINGS["passage_words"], len(words))
        start_char = 0 if start_word == 0 else words[start_word].start()
        # Keep whitespace exactly as supplied, including leading/trailing
        # whitespace. A window ends where the next excluded word begins.
        end_char = len(body) if end_word == len(words) else words[end_word].start()
        yield start_char, end_char
        if end_word == len(words):
            break
        start_word = end_word - SETTINGS["overlap_words"]


def _existing_index(index_path: Path, fingerprint: str) -> dict | None:
    """Reuse an index only when both source content and representation settings match."""
    if not index_path.exists():
        return None
    try:
        with closing(_read_database(index_path)) as database:
            record = json.loads(database.execute("SELECT record FROM index_info").fetchone()[0])
        if record["corpus_fingerprint"] == fingerprint and record["settings"] == SETTINGS:
            return record
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
        # An incomplete or incompatible derived index can be rebuilt from the
        # unchanged source store. It must never cause source records to change.
        return None
    return None


def prepare(instance_path: Path) -> dict:
    """Build or reuse this instance's BM25 passages and report preparation separately."""
    started = time.perf_counter()
    instance_path = Path(instance_path)
    index_path = instance_path / "retrieval" / "bm25" / "index.sqlite3"
    with closing(_read_database(instance_path / "source.sqlite3")) as sources:
        # A read transaction keeps the fingerprint and indexed source records
        # in the same committed snapshot if another process ingests documents.
        sources.execute("BEGIN")
        summary = source_summary(sources)
        existing = _existing_index(index_path, summary["corpus_fingerprint"])
        if existing is not None:
            return {**existing, "reused": True,
                    "preparation_elapsed_seconds": time.perf_counter() - started}

        index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = index_path.with_name(f".index-{uuid4().hex}.sqlite3")
        try:
            with closing(sqlite3.connect(temporary)) as index:
                with index:
                    # Only text contributes to BM25. The other columns locate
                    # an exact slice in the authoritative source database.
                    index.execute(
                        "CREATE VIRTUAL TABLE passages USING fts5("
                        "text, docid UNINDEXED, start_char UNINDEXED, end_char UNINDEXED, "
                        "tokenize='porter unicode61 remove_diacritics 2')"
                    )
                    passage_count = 0
                    for document in sources.execute("SELECT docid, body FROM documents ORDER BY docid"):
                        for start_char, end_char in _ranges(document["body"]):
                            index.execute(
                                "INSERT INTO passages(text, docid, start_char, end_char) VALUES (?, ?, ?, ?)",
                                (document["body"][start_char:end_char], document["docid"],
                                 start_char, end_char),
                            )
                            passage_count += 1
                    record = {
                        "method": "bm25", "settings": json.loads(json.dumps(SETTINGS)),
                        **summary, "passage_count": passage_count,
                        "sqlite_version": sqlite3.sqlite_version,
                    }
                    index.execute("CREATE TABLE index_info (record TEXT NOT NULL)")
                    index.execute("INSERT INTO index_info VALUES (?)", (json.dumps(record),))
                # Publish only a complete index. If construction fails, the
                # previous prepared index and all original sources remain safe.
            os.replace(temporary, index_path)
        finally:
            temporary.unlink(missing_ok=True)
    return {**record, "reused": False,
            "preparation_elapsed_seconds": time.perf_counter() - started}


def _query_expression(question: str) -> str:
    """Quote every distinct query word as data, avoiding FTS query syntax injection."""
    # Underscores and punctuation are separators. Quoted words cannot become
    # FTS operators such as AND, NEAR, a column filter, or an unmatched quote.
    words = dict.fromkeys(re.findall(r"[^\W_]+", question.lower()))
    return " OR ".join('"' + word + '"' for word in words)


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Rank all matching passages and return up to eight exact, located body slices."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    expression = _query_expression(question)
    if not expression:
        return []
    instance_path = Path(instance_path)
    # Explicit preparation is available to benchmark runners. This check also
    # keeps direct CLI use correct after later source ingestion or reopening.
    prepare(instance_path)
    index_path = instance_path / "retrieval" / "bm25" / "index.sqlite3"
    with closing(_read_database(index_path)) as index:
        # FTS5 returns negative BM25 scores: smaller values rank first. Resolve
        # ties by insertion order to keep equal-score results reproducible.
        hits = index.execute(
            "SELECT docid, start_char, end_char FROM passages "
            "WHERE passages MATCH ? ORDER BY bm25(passages), rowid LIMIT ?",
            (expression, SETTINGS["top_k"]),
        ).fetchall()
    passages = []
    with closing(_read_database(instance_path / "source.sqlite3")) as sources:
        for hit in hits:
            document = sources.execute(
                "SELECT body, metadata FROM documents WHERE docid = ?", (hit["docid"],)
            ).fetchone()
            passages.append(make_passage(document["body"], json.loads(document["metadata"]),
                                         hit["start_char"], hit["end_char"]))
    return passages
