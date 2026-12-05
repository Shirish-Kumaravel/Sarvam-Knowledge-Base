"""Embed article identity with each body passage, using the shared local Qwen engine.

Only the embedding input changes from dense_qwen. Body chunking, model, query
instruction, cosine ranking and top-16/cap-six selection remain identical.
Returned text is always the original body slice, without the added prefix.
"""

from copy import deepcopy
import json
from pathlib import Path

from ..dense_qwen import SETTINGS as BODY_SETTINGS, _prepare_index, _retrieve_index


SETTINGS = {
    **deepcopy(BODY_SETTINGS),
    "embedded_fields": ["title", "source", "published_at", "body"],
    "embedding_template": "Title: {title}\nPublisher: {source}\nPublished: {published_at}\n\n{body}",
}


def _field_text(metadata: dict, name: str) -> str:
    """Preserve strings, leave missing values blank, and render other JSON consistently."""
    value = metadata.get(name)
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)


def _format_passage(body_passage: str, metadata: dict) -> str:
    """Add known article identity to encoding input without inventing source content."""
    return SETTINGS["embedding_template"].format(
        title=_field_text(metadata, "title"), source=_field_text(metadata, "source"),
        published_at=_field_text(metadata, "published_at"), body=body_passage,
    )


def prepare(instance_path: Path) -> dict:
    """Build/reuse this method's separate metadata-enriched passage vectors."""
    return _prepare_index(instance_path, "dense_qwen_metadata", SETTINGS, _format_passage)


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Return exact body passages ranked by metadata-enriched cosine similarity."""
    return _retrieve_index(question, instance_path, "dense_qwen_metadata", SETTINGS, prepare)
