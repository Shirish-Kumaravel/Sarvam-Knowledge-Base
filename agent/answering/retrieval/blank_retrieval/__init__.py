"""Provide an empty retrieval method while the answering pipeline is connected.

This method follows the same interface as future retrieval methods, but reads
no sources, creates no search representations, and makes no model calls.
"""

from pathlib import Path


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Return no passages; accept the question and selected instance for a common API."""
    # An empty list means no source evidence was found or supplied. Keep both
    # arguments so another method can replace this import without changing
    # how the workflow calls retrieval.
    return []
