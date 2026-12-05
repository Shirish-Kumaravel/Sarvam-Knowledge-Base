"""Record shared instance activity and individual questions and responses.

events.jsonl summarizes operations; each query also has its own JSON record
with the exact prepared messages, answer, and model statistics. These logs do
not become source documents or context for subsequent questions.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import warnings


def append_event(instance_path: Path, event: str, **fields) -> None:
    """Append a UTC-stamped event; a logging failure must not undo or obscure ingestion."""
    entry = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    log_path = instance_path / "logs" / "events.jsonl"
    try:
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as error:
        # SQLite is authoritative. An ingestion event is written after commit;
        # reporting that ingestion as failed could cause an unnecessary retry.
        # Likewise, failure to log an input error must not replace that error.
        warnings.warn(
            f"Could not log instance event '{event}' ({type(error).__name__}). "
            "A log failure does not roll back saved documents or batches.",
            RuntimeWarning,
            stacklevel=2,
        )


def record_query(instance_path: Path, response: dict) -> dict:
    """Save an answering result and link it from the shared instance event log."""
    response_path = instance_path / "logs" / (response["query_id"] + ".json")
    record = {**response, "response_log": str(response_path)}
    try:
        response_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError as error:
        # A returned model reply must not look like a failed model call merely
        # because its local log could not be written. The CLI can show the reply.
        record["response_log"] = None
        warnings.warn(
            f"Could not save the query record ({type(error).__name__}); the model reply is still returned.",
            RuntimeWarning,
            stacklevel=2,
        )
    append_event(instance_path, "query", query_id=record["query_id"], status=record["status"],
                 stats=record["stats"], response_log=response_path.name if record["response_log"] else None)
    return record
