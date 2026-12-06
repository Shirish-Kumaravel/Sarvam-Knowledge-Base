"""Prepare a small, replaceable metadata catalogue beside the existing indexes.

Source documents, ingestion batches and passage representations remain owned by
their existing modules. This projection only accelerates publisher/date lookup;
missing or malformed metadata is retained as an unknown field, not rejected.
"""

from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

from ....instances.storage import source_summary
from ..bm25 import _read_database
from .question import publisher_key


SCHEMA_VERSION = 1


def catalogue_path(instance_path: Path) -> Path:
    """Locate only this method's derived catalogue within the chosen instance."""
    return Path(instance_path) / "retrieval/metadata_aware/catalogue.sqlite3"


def _publication_fields(value) -> tuple[str | None, str | None]:
    """Keep the original calendar day and normalize only timezone-aware timestamps.

    A date in a publication-date query refers to the source's recorded calendar
    day. Changing timezone must not silently move that day. Naive timestamps
    cannot establish UTC ordering, so their UTC projection remains unknown.
    """
    if not isinstance(value, str) or not value.strip():
        return None, None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None, None
    utc = parsed.astimezone(timezone.utc).isoformat() if parsed.tzinfo else None
    return utc, parsed.date().isoformat()


def _existing_record(path: Path, fingerprint: str) -> dict | None:
    """Reuse a completed catalogue only for the current source snapshot/schema."""
    if not path.is_file():
        return None
    try:
        with closing(_read_database(path)) as database:
            record = json.loads(database.execute("SELECT record FROM index_info").fetchone()[0])
            if (record["schema_version"] == SCHEMA_VERSION
                    and record["corpus_fingerprint"] == fingerprint):
                return record
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError):
        pass
    return None


def prepare_catalogue(instance_path: Path, fingerprint: str) -> dict:
    """Build metadata atomically, without writing the source or existing indexes."""
    started = time.perf_counter()
    path = catalogue_path(instance_path)
    with closing(_read_database(Path(instance_path) / "source.sqlite3")) as sources:
        # Read identity and metadata from the same source transaction. A stale
        # caller cannot accidentally publish a catalogue for mixed source data.
        sources.execute("BEGIN")
        summary = source_summary(sources)
        if summary["corpus_fingerprint"] != fingerprint:
            raise ValueError("Source content changed before metadata preparation")
        existing = _existing_record(path, fingerprint)
        if existing is not None:
            return {**existing, "reused": True}

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".catalogue-{uuid4().hex}.sqlite3")
        try:
            with closing(sqlite3.connect(temporary)) as database:
                with database:
                    database.execute(
                        "CREATE TABLE articles (docid TEXT PRIMARY KEY, "
                        "publisher TEXT, publisher_key TEXT, publication_utc TEXT, "
                        "publication_day TEXT)"
                    )
                    missing_publishers, missing_dates = 0, 0
                    for row in sources.execute("SELECT docid, metadata FROM documents ORDER BY docid"):
                        metadata = json.loads(row["metadata"])
                        publisher = metadata.get("source")
                        if not isinstance(publisher, str) or not publisher.strip():
                            publisher = None
                        key = (publisher_key(publisher) or None) if publisher is not None else None
                        utc, day = _publication_fields(metadata.get("published_at"))
                        missing_publishers += int(not key)
                        missing_dates += int(day is None)
                        database.execute("INSERT INTO articles VALUES (?, ?, ?, ?, ?)",
                                         (row["docid"], publisher, key, utc, day))
                    database.execute("CREATE INDEX article_publisher_day ON articles(publisher_key, publication_day)")
                    count = database.execute(
                        "SELECT COUNT(DISTINCT publisher_key) FROM articles WHERE publisher_key IS NOT NULL"
                    ).fetchone()[0]
                    record = {"schema_version": SCHEMA_VERSION, **summary,
                              "publisher_count": count,
                              "missing_publisher_count": missing_publishers,
                              "missing_publication_day_count": missing_dates,
                              "publication_day_policy": "original_source_calendar_day",
                              "build_elapsed_seconds": time.perf_counter() - started}
                    database.execute("CREATE TABLE index_info (record TEXT NOT NULL)")
                    database.execute("INSERT INTO index_info VALUES (?)", (json.dumps(record),))
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return {**record, "reused": False}


def publisher_names(instance_path: Path) -> list[str]:
    """Read publisher labels from documents, never from benchmark references."""
    with closing(_read_database(catalogue_path(instance_path))) as database:
        return [row[0] for row in database.execute(
            "SELECT DISTINCT publisher FROM articles WHERE publisher_key IS NOT NULL ORDER BY publisher"
        )]
