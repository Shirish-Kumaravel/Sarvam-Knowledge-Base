"""Store and search a completed article/section hierarchy independently of sources.

One disposable SQLite file contains the hierarchy, FTS5 indexes and normalized
mLateOn vectors. Original bodies remain authoritative in source.sqlite3. A new
file is published only after every section/vector is valid and sources still
match the preparation snapshot. This module never calls an answering LLM.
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

import numpy as np

from ....instances.storage import document_hash, source_summary
from ..bm25 import _query_expression
from ..late_interaction_mlateon import _checked_vectors
from .search import fused_ranking


QUERY_SETTING_KEYS = {"max_articles", "max_sections_per_article", "articles_per_route",
                      "rrf_k", "node_weights", "article_route_weights",
                      "max_input_tokens", "budget_counter"}


def _representation_settings(settings: dict) -> dict:
    """Do not rebuild representations merely because question-time allowances change."""
    return {key: value for key, value in settings.items() if key not in QUERY_SETTING_KEYS}


def read_database(path: Path) -> sqlite3.Connection:
    """Open an existing source or completed index read-only without creating files."""
    database = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    return database


def read_source_summary(instance_path: Path) -> dict:
    """Read the current source identity without holding a transaction during inference."""
    with closing(read_database(Path(instance_path) / "source.sqlite3")) as sources:
        return source_summary(sources)


def index_path(instance_path: Path) -> Path:
    """Locate only this method's disposable representation beneath the instance."""
    return Path(instance_path) / "retrieval/hierarchical/index.sqlite3"


@lru_cache(maxsize=1)
def _load_index(path: str, modified_ns: int, size: int) -> dict:
    """Cache validated hierarchy records and zero-copy views of saved vector blobs."""
    with closing(read_database(Path(path))) as database:
        record = json.loads(database.execute("SELECT record FROM index_info").fetchone()[0])
        if record.get("method") != "hierarchical" or record.get("index_format") != 1:
            raise ValueError("Unrecognised hierarchical index format")
        articles = {}
        for row in database.execute("SELECT * FROM articles ORDER BY docid"):
            articles[row["docid"]] = {**dict(row), "metadata": json.loads(row["metadata"])}
        sections = {row["section_id"]: dict(row) for row in database.execute(
            "SELECT * FROM sections ORDER BY section_id")}
        vectors, keys = [], []
        for row in database.execute("SELECT * FROM vectors ORDER BY position"):
            if row["kind"] not in {"article", "section"} or row["token_count"] < 1:
                raise ValueError("Invalid hierarchy vector identity or length")
            nodes = articles if row["kind"] == "article" else sections
            if row["node_id"] not in nodes:
                raise ValueError("A hierarchy vector has no matching node")
            vector = np.frombuffer(row["payload"], dtype=np.float16).reshape(-1, 128)
            if len(vector) != row["token_count"]:
                raise ValueError("A hierarchy vector differs from its declared length")
            vectors.append(_checked_vectors(vector, 128))
            keys.append((row["kind"], row["node_id"]))
        word_counts = (database.execute("SELECT COUNT(*) FROM article_search").fetchone()[0],
                       database.execute("SELECT COUNT(*) FROM section_search").fetchone()[0])
    if (len(articles) != record["document_count"] or len(sections) != record["section_count"]
            or word_counts != (len(articles), len(sections))
            or len(vectors) != record["vector_count"]
            or sum(len(vector) for vector in vectors) != record["token_count"]
            or {node for kind, node in keys if kind == "article"} != set(articles)
            or {node for kind, node in keys if kind == "section"} != set(sections)):
        raise ValueError("Hierarchy node, word-index and vector counts do not align")
    for section in sections.values():
        if (section["docid"] not in articles or type(section["start_char"]) is not int
                or not 0 <= section["start_char"] < section["end_char"]):
            raise ValueError("A hierarchy section has an invalid parent or source range")
    return {"record": record, "articles": articles, "sections": sections,
            "vectors": vectors, "vector_keys": keys}


def load_index(instance_path: Path) -> dict:
    """Reload the immutable index when its published bytes change."""
    path = index_path(instance_path)
    stat = path.stat()
    return _load_index(str(path), stat.st_mtime_ns, stat.st_size)


def find_existing(instance_path: Path, settings: dict, encoder_identity: dict) -> dict | None:
    """Accept only a completed index for the current sources, model and settings."""
    if not index_path(instance_path).is_file():
        return None
    loaded = load_index(instance_path)
    record = loaded["record"]
    summary = read_source_summary(instance_path)
    if (_representation_settings(record["settings"]) != _representation_settings(settings)
            or record["encoder"] != encoder_identity
            or any(record[key] != value for key, value in summary.items())):
        return None
    return record


def _directory_parts(article: dict, tokenizer, limit: int) -> tuple[str, list[str]]:
    """Keep every directory entry searchable, packing long directories without truncation."""
    prefix = json.dumps(article["metadata"], ensure_ascii=False, sort_keys=True)
    entries = [section["label"] + ": " + section["description"]
               for section in article["sections"]]
    full = prefix + "\n" + "\n".join(entries)
    parts, current = [], prefix
    for entry in entries:
        candidate = current + "\n" + entry
        if len(tokenizer.encode("[D] " + candidate).ids) > limit:
            if current == prefix:
                raise ValueError("An article-directory entry exceeds the encoder window")
            parts.append(current)
            current = prefix + "\n" + entry
            if len(tokenizer.encode("[D] " + current).ids) > limit:
                raise ValueError("An article-directory entry exceeds the encoder window")
        else:
            current = candidate
    # A source without body text still has an article record, but never supplies
    # evidence. Keep its metadata representation structurally aligned as well.
    parts.append(current)
    return full, parts


def _validate_articles(prepared: dict) -> None:
    """Verify source fingerprints and complete, ordered original-section coverage."""
    seen_articles, seen_sections = set(), set()
    for article in prepared["articles"]:
        docid, body = article["docid"], article["body"]
        if docid in seen_articles or document_hash(body, article["metadata"]) != article["document_sha256"]:
            raise ValueError("Prepared article identity differs from the original source")
        seen_articles.add(docid)
        if not body.strip():
            if article["sections"]:
                raise ValueError("An empty source must not contain generated evidence sections")
            continue
        cursor = 0
        for section in article["sections"]:
            sid, start, end = section["section_id"], section["start_char"], section["end_char"]
            if (sid in seen_sections or type(start) is not int or type(end) is not int
                    or start != cursor or not start < end <= len(body)
                    or not section["label"].strip() or not section["description"].strip()):
                raise ValueError("Prepared sections must cover each original article exactly once")
            seen_sections.add(sid)
            cursor = end
        if cursor != len(body):
            raise ValueError("Prepared sections omit original article content")
    if len(seen_articles) != prepared["document_count"]:
        raise ValueError("Prepared article count differs from its source snapshot")


def build_index(instance_path: Path, prepared: dict, settings: dict, encoder, tokenizer) -> dict:
    """Build the complete lexical/neural surface atomically using local embeddings."""
    started = time.perf_counter()
    _validate_articles(prepared)
    summary = {key: prepared[key] for key in ("document_count", "corpus_fingerprint")}
    if read_source_summary(instance_path) != summary:
        raise ValueError("Sources changed during hierarchy preparation")
    path = index_path(instance_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".index-" + uuid4().hex + ".sqlite3")
    inputs, keys, section_count = [], [], 0
    vector_count = token_count = payload_bytes = 0
    try:
        with closing(sqlite3.connect(temporary)) as database:
            with database:
                database.execute("CREATE TABLE articles (docid TEXT PRIMARY KEY, document_sha256 TEXT, metadata TEXT, directory TEXT)")
                database.execute("CREATE TABLE sections (section_id TEXT PRIMARY KEY, docid TEXT, label TEXT, description TEXT, start_char INTEGER, end_char INTEGER)")
                database.execute("CREATE VIRTUAL TABLE article_search USING fts5(text, node_id UNINDEXED, tokenize='porter unicode61 remove_diacritics 2')")
                database.execute("CREATE VIRTUAL TABLE section_search USING fts5(text, node_id UNINDEXED, tokenize='porter unicode61 remove_diacritics 2')")
                database.execute("CREATE TABLE vectors (position INTEGER PRIMARY KEY, kind TEXT, node_id TEXT, token_count INTEGER, payload BLOB)")
                for article in prepared["articles"]:
                    directory, parts = _directory_parts(article, tokenizer, settings["encoder_max_tokens"])
                    database.execute("INSERT INTO articles VALUES (?,?,?,?)", (
                        article["docid"], article["document_sha256"],
                        json.dumps(article["metadata"], ensure_ascii=False), directory))
                    database.execute("INSERT INTO article_search VALUES (?,?)", (directory, article["docid"]))
                    for part in parts:
                        inputs.append(part)
                        keys.append(("article", article["docid"]))
                    for section in article["sections"]:
                        database.execute("INSERT INTO sections VALUES (?,?,?,?,?,?)", (
                            section["section_id"], article["docid"], section["label"],
                            section["description"], section["start_char"], section["end_char"]))
                        original = article["body"][section["start_char"]:section["end_char"]]
                        database.execute("INSERT INTO section_search VALUES (?,?)", (
                            section["label"] + "\n" + original, section["section_id"]))
                        inputs.append(section["label"] + "\n" + section["description"])
                        keys.append(("section", section["section_id"]))
                        section_count += 1
                for start in range(0, len(inputs), 64):
                    batch = inputs[start:start + 64]
                    encoded = encoder.encode_passages(batch)
                    if len(encoded) != len(batch):
                        raise ValueError("Hierarchy encoder returned the wrong number of nodes")
                    for offset, value in enumerate(encoded):
                        vector = _checked_vectors(value, 128)
                        if not len(vector):
                            raise ValueError("Hierarchy nodes need nonempty token vectors")
                        kind, node = keys[start + offset]
                        database.execute("INSERT INTO vectors VALUES (?,?,?,?,?)", (
                            vector_count, kind, node, len(vector), vector.tobytes()))
                        vector_count += 1
                        token_count += len(vector)
                        payload_bytes += vector.nbytes
                record = {"method": "hierarchical", "index_format": 1,
                          "settings": deepcopy(settings), **summary,
                          "passage_count": section_count, "section_count": section_count,
                          "encoder": deepcopy(encoder.identity), "vector_count": vector_count,
                          "token_count": token_count, "vector_payload_bytes": payload_bytes,
                          "preparation": deepcopy(prepared["preparation"]),
                          "index_build_elapsed_seconds": time.perf_counter() - started}
                database.execute("CREATE TABLE index_info (record TEXT NOT NULL)")
                database.execute("INSERT INTO index_info VALUES (?)", (json.dumps(record),))
        if read_source_summary(instance_path) != summary:
            raise ValueError("Sources changed while building the hierarchical index")
        # Validate the candidate before replacing any previous completed file.
        stat = temporary.stat()
        _load_index(str(temporary), stat.st_mtime_ns, stat.st_size)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    load_index(instance_path)
    return record


def rank_nodes(question: str, instance_path: Path, loaded: dict, encoder,
               settings: dict) -> tuple[list[str], list[str]]:
    """Score all directory/section nodes once; retain full ranks for tree allocation."""
    expression = _query_expression(question)
    words = {"article": [], "section": []}
    if expression:
        with closing(read_database(index_path(instance_path))) as database:
            for kind in words:
                table = kind + "_search"
                rows = database.execute(
                    f"SELECT node_id FROM {table} WHERE {table} MATCH ? ORDER BY bm25({table}), rowid",
                    (expression,))
                words[kind] = [row[0] for row in rows]
    if not loaded["vectors"]:
        return [], []
    query = _checked_vectors(encoder.encode_query(question), 128)
    if not len(query):
        raise ValueError("The question has no mLateOn token vectors")
    scores = np.asarray(encoder.score(query, loaded["vectors"]), dtype=np.float32)
    if scores.shape != (len(loaded["vectors"]),) or not np.isfinite(scores).all():
        raise ValueError("Hierarchy matching returned invalid node scores")
    semantic = {"article": {}, "section": {}}
    for (kind, node), value in zip(loaded["vector_keys"], scores):
        # Long directories can have several model-sized parts. The strongest
        # part supplies one article score, rather than several article votes.
        semantic[kind][node] = max(semantic[kind].get(node, -float("inf")), float(value))
    rankings = []
    for kind in ("article", "section"):
        neural = sorted(semantic[kind], key=lambda node: (-semantic[kind][node], node))
        rankings.append(fused_ranking(words[kind], neural,
                                     word_weight=settings["node_weights"]["bm25"],
                                     semantic_weight=settings["node_weights"]["mlateon"],
                                     rrf_k=settings["rrf_k"]))
    return rankings[0], rankings[1]


def source_articles(instance_path: Path, docids: list[str], loaded: dict) -> dict:
    """Fetch authoritative bodies only for selected articles and verify their versions."""
    articles = {}
    with closing(read_database(Path(instance_path) / "source.sqlite3")) as database:
        for docid in docids:
            row = database.execute("SELECT * FROM documents WHERE docid=?", (docid,)).fetchone()
            if row is None or row["document_sha256"] != loaded["articles"][docid]["document_sha256"]:
                raise ValueError("A selected hierarchical article differs from its prepared source")
            metadata = json.loads(row["metadata"])
            if document_hash(row["body"], metadata) != row["document_sha256"]:
                raise ValueError("A selected source body or metadata differs from its fingerprint")
            articles[docid] = {"body": row["body"], "metadata": metadata,
                               "document_sha256": row["document_sha256"]}
    return articles
