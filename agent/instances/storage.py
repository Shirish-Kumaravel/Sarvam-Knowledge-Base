"""Persist source documents and list-based ingestion batches in SQLite.

There are exactly two tables: documents and batches. This module owns SQL,
document hashing, internal IDs, and collection fingerprints. It creates no
search index and does not read or call an LLM provider.

Every connection is short-lived. The transaction context commits on success,
rolls back on an exception, and closes the connection in either case.
"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Iterator


def serialize_metadata(metadata: dict) -> str:
    """Validate and consistently serialize a JSON object without silently changing its types."""
    if not isinstance(metadata, dict):
        raise ValueError("Document metadata must be a JSON object")
    try:
        encoded = json.dumps(metadata, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False)
        # Round-tripping also rejects Python-only shapes that json.dumps would
        # silently change, such as tuples or dictionaries with numeric keys.
        if json.loads(encoded) != metadata:
            raise ValueError
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Document metadata must contain only valid JSON values with string keys") from None
    return encoded


def document_hash(body: str, metadata: dict) -> str:
    """Hash validated body and metadata, excluding agent IDs and ingestion history."""
    # Sort object keys recursively so metadata key order does not create a new
    # document. Preserve body whitespace, null values, and metadata list order.
    # Published dates and URLs are source metadata and do affect this identity;
    # our ingestion timestamps remain in batches and never enter this payload.
    payload = json.dumps({"metadata": metadata, "body": body}, sort_keys=True,
                         ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def create_store(database_path: Path) -> None:
    """Initialize a new source database inside a newly created instance directory."""
    if database_path.exists():
        raise FileExistsError("The source database already exists")
    connection = sqlite3.connect(database_path)
    try:
        with connection:
            connection.execute(
                "CREATE TABLE documents ("
                "docid TEXT PRIMARY KEY, "
                "metadata TEXT NOT NULL, "
                "body TEXT NOT NULL, "
                "document_sha256 TEXT NOT NULL UNIQUE)"
            )
            # document_ids contains a JSON list, not a second membership table.
            # The ingestion timestamp belongs to this batch, not its documents.
            connection.execute(
                "CREATE TABLE batches ("
                "batch_id TEXT PRIMARY KEY, "
                "ingested_at TEXT NOT NULL, "
                "document_ids TEXT NOT NULL)"
            )
    finally:
        connection.close()


@contextmanager
def connect(database_path: Path) -> Iterator[sqlite3.Connection]:
    """Open an existing database and reliably finish its transaction and connection."""
    # mode=rw is deliberate: reopening a missing database must report an error,
    # rather than silently create an empty SQLite file at a mistaken path.
    database_uri = database_path.resolve().as_uri() + "?mode=rw"
    connection = sqlite3.connect(database_uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def validate_store(database_path: Path) -> None:
    """Recognize the current source shape without migrating or rewriting older instances."""
    with connect(database_path) as database:
        columns = {row["name"] for row in database.execute("PRAGMA table_info(documents)")}
        if {"text", "url"} <= columns and "body" not in columns:
            raise ValueError("This instance uses the older text/url format; create a fresh instance for body/metadata")
        if columns != {"docid", "metadata", "body", "document_sha256"}:
            raise ValueError("The instance source database does not use the current body/metadata format")
        database.execute("SELECT batch_id, ingested_at, document_ids FROM batches LIMIT 0")


def source_summary(database: sqlite3.Connection) -> dict:
    """Describe the current source collection, excluding its ingestion history."""
    digest = hashlib.sha256()
    count = 0
    for document in database.execute("SELECT docid, document_sha256 FROM documents ORDER BY docid"):
        # Each document hash already incorporates its body and metadata. Include
        # its internal ID too, so the fingerprint identifies the saved ID mapping.
        entry = json.dumps([document["docid"], document["document_sha256"]], separators=(",", ":"))
        digest.update((entry + "\n").encode("utf-8"))
        count += 1
    return {"document_count": count, "corpus_fingerprint": digest.hexdigest()}


def read_summary(database_path: Path) -> dict:
    """Read committed source counts and fingerprint without caching stale state."""
    with connect(database_path) as database:
        return source_summary(database)


def read_document_hashes(database_path: Path) -> set[str]:
    """Read source identities without depending on internal IDs or ingestion order."""
    with connect(database_path) as database:
        return {document["document_sha256"] for document in
                database.execute("SELECT document_sha256 FROM documents")}


def get_or_add_document(database: sqlite3.Connection, document: dict) -> tuple[str, bool]:
    """Reuse a matching hash or insert a new document; return its ID and whether it is new."""
    existing = database.execute(
        "SELECT docid FROM documents WHERE document_sha256 = ?", (document["document_sha256"],)
    ).fetchone()
    if existing is not None:
        return existing["docid"], False

    # The caller holds a write transaction, so two ingestions cannot allocate
    # the same next ID. There is no document deletion operation at this stage.
    next_number = database.execute("SELECT COALESCE(MAX(rowid), 0) + 1 FROM documents").fetchone()[0]
    docid = f"doc-{next_number:06d}"
    database.execute(
        "INSERT INTO documents(rowid, docid, metadata, body, document_sha256) VALUES (?, ?, ?, ?, ?)",
        (next_number, docid, serialize_metadata(document["metadata"]),
         document["body"], document["document_sha256"]),
    )
    return docid, True


def insert_batch(database: sqlite3.Connection, document_ids: list[str], ingested_at: str) -> dict:
    """Save one timestamp and an ordered list of unique document IDs for this call."""
    next_number = database.execute("SELECT COALESCE(MAX(rowid), 0) + 1 FROM batches").fetchone()[0]
    batch = {"batch_id": f"batch-{next_number:06d}", "ingested_at": ingested_at,
             "document_ids": list(dict.fromkeys(document_ids))}
    database.execute(
        "INSERT INTO batches(rowid, batch_id, ingested_at, document_ids) VALUES (?, ?, ?, ?)",
        (next_number, batch["batch_id"], ingested_at, json.dumps(batch["document_ids"])),
    )
    return batch


def document_metadata(database: sqlite3.Connection, document_ids: list[str]) -> list[dict]:
    """Return metadata in input order, deriving each document's history from batches."""
    if not document_ids:
        return []
    histories = {docid: [] for docid in document_ids}
    for batch in database.execute("SELECT batch_id, ingested_at, document_ids FROM batches ORDER BY rowid"):
        for docid in json.loads(batch["document_ids"]):
            if docid in histories:
                histories[docid].append({"batch_id": batch["batch_id"], "ingested_at": batch["ingested_at"]})

    results = []
    for docid in document_ids:
        document = database.execute(
            "SELECT docid, metadata, document_sha256 FROM documents WHERE docid = ?", (docid,)
        ).fetchone()
        # Repeat metadata for repeated input records, while the batch itself
        # lists each ID only once. Body text stays in the source database; source
        # metadata leaves the storage layer as a JSON object, not an encoded string.
        results.append({"docid": document["docid"], "metadata": json.loads(document["metadata"]),
                        "document_sha256": document["document_sha256"], "batches": histories[docid]})
    return results
