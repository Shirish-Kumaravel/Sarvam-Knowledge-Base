"""Build located passages without modifying the original ingested documents.

The source object preserves arbitrary document metadata. Location is separate
inside the returned metadata, so source fields named source or location cannot
be overwritten. Character offsets address the exact stored Python string:
zero-based Unicode code points, start inclusive and end exclusive.
"""

import json

from ...instances.storage import document_hash, serialize_metadata


def make_passage(body: str, source_metadata: dict, start_char: int, end_char: int) -> dict:
    """Copy an exact body slice and attach its source version and character range."""
    if not isinstance(body, str):
        raise ValueError("The source body must be a string")
    if (type(start_char) is not int or type(end_char) is not int
            or not 0 <= start_char < end_char <= len(body)):
        raise ValueError("A passage needs a nonempty character range within its source body")
    # Snapshot the original metadata, including nested values. These fields
    # stay unchanged in source storage and retain their original document hash.
    source = json.loads(serialize_metadata(source_metadata))
    return {
        "text": body[start_char:end_char],
        "metadata": {
            "source": source,
            "location": {
                "document_sha256": document_hash(body, source),
                "start_char": start_char,
                "end_char": end_char,
            },
        },
    }
