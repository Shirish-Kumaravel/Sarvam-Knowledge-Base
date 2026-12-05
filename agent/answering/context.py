"""Assemble context for one independent question.

The user's question and the retrieved passages are separate entries. Retrieval
owns choosing the passages; this module only places them in the request.
Previous questions are not carried forward; sources are not read here.
"""


def build_context(question: str, passages: list[dict]) -> list[dict]:
    """Place this question and its {text, metadata} passages in labelled entries."""
    # Keep the search entry even for an empty list, so the model can see that
    # no source evidence was supplied. Do not read stored documents implicitly.
    return [
        {"role": "user", "content": question},
        {"role": "search", "results": passages},
    ]
