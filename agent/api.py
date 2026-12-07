"""Small public interface for instance lifecycle, source ingestion, and independent questions.

The CLI and future benchmark engine use this same API. This layer routes work
to the appropriate activity and saves its records. It contains no SQL, provider
configuration, search implementation, or prompt construction.
"""

from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .answering.workflow import AnsweringError, answer_question, prepare_search
from .ingestion.readers import prepare_documents, read_documents
from .ingestion.workflow import ingest_documents
from .instances import manager, storage
from .instances.records import append_event, record_query


class KnowledgeAgent:
    """One handle to a saved source collection; each question has its own context."""

    def __init__(self, path: Path):
        """Keep the selected instance path; databases open only for individual operations."""
        self.path = path
        self.instance_id = path.name
        self._closed = False

    def _ensure_open(self) -> None:
        """Prevent accidental reuse of a closed handle; reopening keeps all saved data."""
        if self._closed:
            raise RuntimeError("This instance handle is closed; use open_instance to reopen it")

    @property
    def document_count(self) -> int:
        """Read the current saved document count rather than an in-memory cached count."""
        self._ensure_open()
        return storage.read_summary(self.path / "source.sqlite3")["document_count"]

    @property
    def corpus_fingerprint(self) -> str:
        """Identify saved source content independently of repeated ingestion history."""
        self._ensure_open()
        return storage.read_summary(self.path / "source.sqlite3")["corpus_fingerprint"]

    def matches_corpus(self, documents: Iterable[dict]) -> bool:
        """Check exact body/metadata content without ingesting or changing this instance."""
        self._ensure_open()
        # Ingestion uses the same validation and canonical hashes. Compare sets
        # because input order, repeated submissions, IDs and batch history do
        # not change which source documents belong to the collection.
        expected = {document["document_sha256"] for document in prepare_documents(documents)}
        return storage.read_document_hashes(self.path / "source.sqlite3") == expected

    def ingest(self, documents: Iterable[dict]) -> dict:
        """Save {body, metadata} records as a new batch and record the result."""
        self._ensure_open()
        try:
            result = ingest_documents(self.path / "source.sqlite3", documents)
        except Exception as error:
            # Record the error type, not supplied documents or exception text.
            # Supplier IDs and ignored extra top-level fields stay out of logs.
            append_event(self.path, "error", operation="ingest", error_type=type(error).__name__)
            raise
        append_event(self.path, "ingest", batch=result["batch"], added=result["added"],
                     reingested=result["reingested"], document_count=result["document_count"],
                     corpus_fingerprint=result["corpus_fingerprint"])
        return result

    def ingest_file(self, path: str | Path) -> dict:
        """Read a supported file, then reuse record ingestion and its batch rules."""
        self._ensure_open()
        try:
            source_file = Path(path).expanduser().resolve()
            documents = read_documents(source_file)
        except Exception as error:
            append_event(self.path, "error", operation="ingest_file", error_type=type(error).__name__)
            raise
        result = self.ingest(documents)
        append_event(self.path, "ingest_file", source_file=str(source_file),
                     batch_id=result["batch"]["batch_id"])
        return result

    def prepare_search(self) -> dict:
        """Build or reuse the selected search representation before timing questions."""
        self._ensure_open()
        try:
            result = prepare_search(self.path)
        except Exception as error:
            append_event(self.path, "error", operation="prepare_search",
                         error_type=type(error).__name__)
            raise
        # Source ingestion remains independent. Benchmarks prepare explicitly;
        # the selected retriever also ensures freshness for ordinary CLI asks.
        append_event(self.path, "prepare_search", **result)
        return result

    def ask(self, question: str, *, on_progress: Callable[[str], None] | None = None) -> dict:
        """Answer independently; optionally report preparation, search and answer phases.

        The callback is for a caller's progress display. It is never included
        in model inputs, the returned response or the saved query record.
        """
        self._ensure_open()
        query_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
        try:
            if on_progress is None:
                result = answer_question(question, self.path)
            else:
                result = answer_question(question, self.path, on_progress=on_progress)
        except Exception as error:
            # Keep the question and safe failure details for inspection, never
            # raw provider errors. Logs are not used as future question context.
            details = {"error_type": type(error).__name__}
            if isinstance(error, AnsweringError):
                details.update(code=error.code, stage=error.stage, http_status=error.http_status)
            append_event(self.path, "error", operation="ask", query_id=query_id,
                         question=question if isinstance(question, str) else None,
                         **details)
            raise

        return record_query(self.path, {
            "instance_id": self.instance_id, "query_id": query_id,
            "question": question, **result,
        })

    def close(self) -> None:
        """Close this handle while retaining its source database and activity records."""
        # Database connections already close after each operation. Mark this
        # handle closed without deleting any persisted sources or query logs.
        self._closed = True


def create_instance(*, instances_dir: str | Path | None = None) -> KnowledgeAgent:
    """Create and return an empty instance without loading any model credentials."""
    return KnowledgeAgent(manager.create_instance(instances_dir=instances_dir))


def list_instances(*, instances_dir: str | Path | None = None) -> list[dict]:
    """Return saved instance identities, source counts, fingerprints, and locations."""
    return manager.list_instances(instances_dir=instances_dir)


def open_instance(instance_id: str, *, instances_dir: str | Path | None = None) -> KnowledgeAgent:
    """Return a fresh handle to an existing saved instance."""
    return KnowledgeAgent(manager.open_instance(instance_id, instances_dir=instances_dir))
