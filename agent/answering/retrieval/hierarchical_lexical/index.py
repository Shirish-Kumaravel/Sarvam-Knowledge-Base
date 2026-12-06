"""Build a model-free article/section/passage hierarchy in one SQLite file.

All indexed text comes from original source bodies and their supplied metadata.
Paragraph grouping and word windows are deterministic; no descriptions, model
weights or API calls are involved. Completed indexes are published atomically.
"""

from contextlib import closing
from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from uuid import uuid4

from ....instances.storage import document_hash, source_summary
from ..bm25 import _query_expression
from .sections import section_ranges


QUERY_KEYS = {"max_articles", "max_sections_per_article", "articles_per_route",
              "rrf_k", "max_input_tokens", "budget_counter"}


def read_database(path: Path) -> sqlite3.Connection:
    """Read an existing source/index database without creating or modifying it."""
    database = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    return database


def index_path(instance_path: Path) -> Path:
    """Keep this experiment separate from all existing representations."""
    return Path(instance_path) / "retrieval/hierarchical_lexical/index.sqlite3"


def read_summary(instance_path: Path) -> dict:
    """Identify the current authoritative source collection in a short read."""
    with closing(read_database(Path(instance_path) / "source.sqlite3")) as sources:
        return source_summary(sources)


def _representation_settings(settings: dict) -> dict:
    """Allow query-time policy changes without rebuilding the lexical hierarchy."""
    return {key: value for key, value in settings.items() if key not in QUERY_KEYS}


def leaf_ranges(body: str, words: int, overlap: int):
    """Cover one parent section completely using exact overlapping word windows."""
    if type(words) is not int or type(overlap) is not int or not 0 <= overlap < words:
        raise ValueError("Leaf overlap must be smaller than its positive word allowance")
    tokens = list(re.finditer(r"\S+", body))
    first = 0
    while first < len(tokens):
        last = min(first + words, len(tokens))
        start = 0 if first == 0 else tokens[first].start()
        end = len(body) if last == len(tokens) else tokens[last].start()
        yield start, end
        if last == len(tokens):
            break
        first = last - overlap


@lru_cache(maxsize=4)
def _load(path: str, modified_ns: int, size: int) -> dict:
    """Cache a validated immutable hierarchy, with all leaves inside their parents."""
    with closing(read_database(Path(path))) as database:
        record = json.loads(database.execute("SELECT record FROM index_info").fetchone()[0])
        if record.get("method") != "hierarchical_lexical" or record.get("index_format") != 1:
            raise ValueError("Unrecognised lexical hierarchy format")
        articles = {row["docid"]: {**dict(row), "metadata": json.loads(row["metadata"])}
                    for row in database.execute("SELECT * FROM articles ORDER BY docid")}
        sections = {row["section_id"]: dict(row) for row in database.execute(
            "SELECT * FROM sections ORDER BY section_id")}
        leaves = {row["leaf_id"]: dict(row) for row in database.execute(
            "SELECT * FROM leaves ORDER BY leaf_id")}
        counts = tuple(database.execute(f"SELECT COUNT(*) FROM {kind}_search").fetchone()[0]
                       for kind in ("article", "section", "leaf"))
    if (counts != (len(articles), len(sections), len(leaves))
            or len(articles) != record["document_count"]
            or len(sections) != record["section_count"]
            or len(leaves) != record["passage_count"]):
        raise ValueError("Lexical hierarchy row counts do not match the completed record")
    grouped = {docid: [] for docid in articles}
    for section in sections.values():
        if (section["docid"] not in articles or type(section["start_char"]) is not int
                or type(section["end_char"]) is not int
                or not 0 <= section["start_char"] < section["end_char"]
                <= articles[section["docid"]]["body_chars"]):
            raise ValueError("A lexical section has an invalid parent or source range")
        grouped[section["docid"]].append(section)
    for docid, children in grouped.items():
        cursor = 0
        for child in sorted(children, key=lambda row: row["start_char"]):
            if child["start_char"] != cursor:
                raise ValueError("Lexical parent sections omit or overlap original source text")
            cursor = child["end_char"]
        if children and cursor != articles[docid]["body_chars"]:
            raise ValueError("Lexical parent sections omit the end of a source")
    for leaf in leaves.values():
        parent = sections.get(leaf["section_id"])
        if (parent is None or leaf["docid"] != parent["docid"]
                or not parent["start_char"] <= leaf["start_char"] < leaf["end_char"]
                <= parent["end_char"]):
            raise ValueError("A lexical leaf crosses or lacks its parent section")
    return {"record": record, "articles": articles, "sections": sections, "leaves": leaves}


def load_index(instance_path: Path) -> dict:
    """Reload only when the completed method index has been replaced."""
    path = index_path(instance_path)
    stat = path.stat()
    return _load(str(path), stat.st_mtime_ns, stat.st_size)


def find_existing(instance_path: Path, settings: dict) -> dict | None:
    """Reuse a completed surface only for compatible sources and representation rules."""
    if not index_path(instance_path).is_file():
        return None
    record = load_index(instance_path)["record"]
    if (_representation_settings(record["settings"]) != _representation_settings(settings)
            or any(record[key] != value for key, value in read_summary(instance_path).items())):
        return None
    return record


def build_index(instance_path: Path, settings: dict) -> dict:
    """Prepare all three lexical levels without re-ingesting sources or calling models."""
    started = time.perf_counter()
    with closing(read_database(Path(instance_path) / "source.sqlite3")) as sources:
        sources.execute("BEGIN")
        summary = source_summary(sources)
        originals = [dict(row) for row in sources.execute(
            "SELECT docid,body,metadata,document_sha256 FROM documents ORDER BY docid")]
    path = index_path(instance_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".index-" + uuid4().hex + ".sqlite3")
    section_count = passage_count = 0
    try:
        with closing(sqlite3.connect(temporary)) as database:
            with database:
                database.execute("CREATE TABLE articles (docid TEXT PRIMARY KEY, document_sha256 TEXT, metadata TEXT, body_chars INTEGER)")
                database.execute("CREATE TABLE sections (section_id TEXT PRIMARY KEY, docid TEXT, start_char INTEGER, end_char INTEGER)")
                database.execute("CREATE TABLE leaves (leaf_id TEXT PRIMARY KEY, section_id TEXT, docid TEXT, start_char INTEGER, end_char INTEGER)")
                for kind in ("article", "section", "leaf"):
                    database.execute(f"CREATE VIRTUAL TABLE {kind}_search USING fts5(text, node_id UNINDEXED, tokenize='porter unicode61 remove_diacritics 2')")
                for article in originals:
                    body, docid = article["body"], article["docid"]
                    metadata = json.loads(article["metadata"])
                    if document_hash(body, metadata) != article["document_sha256"]:
                        raise ValueError("An original document differs from its saved hash")
                    database.execute("INSERT INTO articles VALUES (?,?,?,?)", (
                        docid, article["document_sha256"], article["metadata"], len(body)))
                    # Metadata contributes once at article level. It is never
                    # repeated on every fine-grained search row or rewritten.
                    directory = json.dumps(metadata, ensure_ascii=False, sort_keys=True) + "\n" + body
                    database.execute("INSERT INTO article_search VALUES (?,?)", (directory, docid))
                    parents = section_ranges(body, target_words=settings["target_section_words"],
                                             max_words=settings["max_section_words"])
                    for number, (start, end) in enumerate(parents, 1):
                        sid = f"{docid}/section-{number:06d}"
                        database.execute("INSERT INTO sections VALUES (?,?,?,?)", (sid, docid, start, end))
                        text = body[start:end]
                        database.execute("INSERT INTO section_search VALUES (?,?)", (text, sid))
                        section_count += 1
                        for ordinal, (a, b) in enumerate(leaf_ranges(
                                text, settings["leaf_words"], settings["overlap_words"]), 1):
                            lid = f"{sid}/passage-{ordinal:06d}"
                            database.execute("INSERT INTO leaves VALUES (?,?,?,?,?)", (
                                lid, sid, docid, start + a, start + b))
                            database.execute("INSERT INTO leaf_search VALUES (?,?)", (text[a:b], lid))
                            passage_count += 1
                record = {"method": "hierarchical_lexical", "index_format": 1,
                          "settings": deepcopy(settings), **summary,
                          "section_count": section_count, "passage_count": passage_count,
                          "model_calls": 0, "embedding_calls": 0, "network_requests": 0,
                          "sqlite_version": sqlite3.sqlite_version,
                          "build_elapsed_seconds": time.perf_counter() - started}
                database.execute("CREATE TABLE index_info (record TEXT NOT NULL)")
                database.execute("INSERT INTO index_info VALUES (?)", (json.dumps(record),))
        if read_summary(instance_path) != summary:
            raise ValueError("Sources changed while preparing the lexical hierarchy")
        stat = temporary.stat()
        _load(str(temporary), stat.st_mtime_ns, stat.st_size)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    load_index(instance_path)
    return record


def rank_nodes(question: str, instance_path: Path) -> tuple[list[str], list[str], list[str]]:
    """Rank all original article, parent and leaf text with consistent global BM25."""
    expression = _query_expression(question)
    if not expression:
        return [], [], []
    ranks = []
    with closing(read_database(index_path(instance_path))) as database:
        for kind in ("article", "section", "leaf"):
            table = kind + "_search"
            hits = database.execute(
                f"SELECT node_id FROM {table} WHERE {table} MATCH ? ORDER BY bm25({table}),rowid",
                (expression,))
            ranks.append([row[0] for row in hits])
    return tuple(ranks)


def source_articles(instance_path: Path, docids: list[str], loaded: dict) -> dict:
    """Fetch exact authoritative bodies for the selected article identities only."""
    articles = {}
    with closing(read_database(Path(instance_path) / "source.sqlite3")) as sources:
        for docid in docids:
            row = sources.execute("SELECT * FROM documents WHERE docid=?", (docid,)).fetchone()
            if row is None or row["document_sha256"] != loaded["articles"][docid]["document_sha256"]:
                raise ValueError("A selected source differs from the prepared hierarchy")
            metadata = json.loads(row["metadata"])
            if document_hash(row["body"], metadata) != row["document_sha256"]:
                raise ValueError("A selected source body or metadata differs from its fingerprint")
            articles[docid] = {"body": row["body"], "metadata": metadata}
    return articles
