"""Save one complete ingestion batch using the shared source-storage helpers.

The flow is validate all records, begin a write transaction, reuse or add
documents, save the batch, and return committed metadata. No search
representation or model request is created as a side effect.
"""

from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from ..instances import storage
from .readers import prepare_documents


def ingest_documents(database_path: Path, documents: Iterable[dict]) -> dict:
    """Persist one all-or-nothing batch, including repeated documents or an empty list."""
    # Fully consume and validate generators before writing. A malformed later
    # record must not leave earlier records from that same call in the database.
    prepared = prepare_documents(documents)
    added, reingested = 0, 0
    document_ids = []
    with storage.connect(database_path) as database:
        # Reserve the writer before looking up hashes or assigning sequential
        # IDs. All document changes and the batch membership commit together.
        database.execute("BEGIN IMMEDIATE")
        ingested_at = datetime.now(timezone.utc).isoformat()
        for document in prepared:
            docid, is_new = storage.get_or_add_document(database, document)
            added += int(is_new)
            reingested += int(not is_new)
            document_ids.append(docid)
        batch = storage.insert_batch(database, document_ids, ingested_at)
        documents_metadata = storage.document_metadata(database, document_ids)
        summary = storage.source_summary(database)

    # Reaching here means the transaction has committed. Counts describe input
    # records; the batch's document_ids list contains each resulting ID once.
    return {"batch": batch, "added": added, "reingested": reingested,
            **summary, "documents": documents_metadata}
