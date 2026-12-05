"""Prepare 128-word BM25 passages and select sixteen, with at most six per article.

Only passage size differs from bm25_capped: overlap remains 32 words and the
selection rule remains sixteen results/six per article. A separate index keeps
the original 256-word baseline representation intact.
"""

from contextlib import closing
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from uuid import uuid4

from ....instances.storage import source_summary
from ..bm25 import _query_expression
from ..bm25_capped import SETTINGS as CAPPED_SETTINGS, select_passages


SETTINGS = {**deepcopy(CAPPED_SETTINGS), "passage_words": 128}


def _read_database(path: Path) -> sqlite3.Connection:
    """Open an existing index or source store read-only, never creating a file."""
    database = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    return database


def _ranges(body: str):
    """Cover a nonblank body with exact 128-word windows and 32-word overlap."""
    words = list(re.finditer(r"\S+", body))
    start_word = 0
    while start_word < len(words):
        end_word = min(start_word + SETTINGS["passage_words"], len(words))
        start_char = 0 if start_word == 0 else words[start_word].start()
        end_char = len(body) if end_word == len(words) else words[end_word].start()
        yield start_char, end_char
        if end_word == len(words):
            break
        start_word = end_word - SETTINGS["overlap_words"]


def _existing_index(index_path: Path, fingerprint: str) -> dict | None:
    """Accept only this method's completed index with current source and settings."""
    if not index_path.exists():
        return None
    try:
        with closing(_read_database(index_path)) as database:
            record = json.loads(database.execute("SELECT record FROM index_info").fetchone()[0])
        if (record["method"] == "bm25_capped_128"
                and record["corpus_fingerprint"] == fingerprint
                and record["settings"] == SETTINGS):
            return record
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
        # An unusable search index is replaceable; original sources stay intact.
        return None
    return None


def prepare(instance_path: Path) -> dict:
    """Build or reuse this method's separate 128-word representation atomically."""
    started = time.perf_counter()
    instance_path = Path(instance_path)
    index_path = instance_path / "retrieval" / "bm25_capped_128" / "index.sqlite3"
    with closing(_read_database(instance_path / "source.sqlite3")) as sources:
        # Keep source identity and indexed passages in the same read snapshot.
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
                                (document["body"][start_char:end_char], document["docid"], start_char, end_char),
                            )
                            passage_count += 1
                    record = {"method": "bm25_capped_128", "settings": deepcopy(SETTINGS),
                              **summary, "passage_count": passage_count,
                              "sqlite_version": sqlite3.sqlite_version}
                    index.execute("CREATE TABLE index_info (record TEXT NOT NULL)")
                    index.execute("INSERT INTO index_info VALUES (?)", (json.dumps(record),))
            # Publish only after every passage and its identity record are saved.
            os.replace(temporary, index_path)
        finally:
            temporary.unlink(missing_ok=True)
    return {**record, "reused": False,
            "preparation_elapsed_seconds": time.perf_counter() - started}


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Retrieve up to sixteen 128-word passages, with at most six from any article."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    expression = _query_expression(question)
    if not expression:
        return []
    instance_path = Path(instance_path)
    prepare(instance_path)
    return select_passages(
        expression, instance_path,
        instance_path / "retrieval" / "bm25_capped_128" / "index.sqlite3",
        top_k=SETTINGS["top_k"],
        max_passages_per_article=SETTINGS["max_passages_per_article"],
    )
