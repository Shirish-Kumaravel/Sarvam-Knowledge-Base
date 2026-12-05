"""Read supported text files and validate records before any database writes.

Records contain a body string and an optional metadata JSON object. Supplier IDs
and extra top-level fields are discarded. Metadata is preserved structurally;
body text keeps empty strings, whitespace, and original line endings.
"""

from collections.abc import Iterable
import json
from pathlib import Path

from ..instances.storage import document_hash, serialize_metadata


def read_documents(path: Path) -> list[dict]:
    """Read one UTF-8 text/Markdown file or a JSONL collection of document records."""
    if path.suffix.lower() not in {".txt", ".md", ".jsonl"}:
        raise ValueError("Supported files are UTF-8 .txt, .md, and .jsonl")
    # Reading bytes and decoding explicitly avoids universal-newline conversion
    # of CRLF to LF, which would silently change text and its document hash.
    text = path.read_bytes().decode("utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return [{"body": text, "metadata": {"url": path.as_uri()}}]


def prepare_documents(documents: Iterable[dict]) -> list[dict]:
    """Validate the entire batch and retain only the fields our source model owns."""
    if isinstance(documents, (str, bytes, dict)):
        raise ValueError("documents must be an iterable of document dictionaries")
    try:
        iterator = iter(documents)
    except TypeError:
        raise ValueError("documents must be an iterable of document dictionaries") from None

    prepared = []
    for document in iterator:
        if not isinstance(document, dict) or not isinstance(document.get("body"), str):
            raise ValueError("Each document must contain body as a string")
        encoded_metadata = serialize_metadata(document.get("metadata", {}))
        # Detach nested values from caller-owned objects. A generator might
        # mutate its dictionaries after yielding them; the accepted record and
        # its hash must continue to describe the same metadata snapshot.
        metadata = json.loads(encoded_metadata)
        body = document["body"]
        prepared.append({"body": body, "metadata": metadata,
                         "document_sha256": document_hash(body, metadata)})
    return prepared
