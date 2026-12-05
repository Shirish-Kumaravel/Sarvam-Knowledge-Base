"""House interchangeable retrieval methods used by the answering workflow.

Each method exports retrieve(question, instance_path) and returns a list of
passages shaped as {"text": str, "metadata": {"source": dict, "location": dict}}.
source is the complete original document metadata. location identifies its
document version and exact character range. Storage IDs stay internal.

Use make_passage(body, source_metadata, start_char, end_char) to build this
shape consistently. It copies a slice without rewriting or ingesting sources.

Choose the method through the import in answering/workflow.py. This package
does not select methods, prepare search indexes, or access source storage.
"""

from .passages import make_passage

__all__ = ["make_passage"]
