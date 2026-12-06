"""Coordinate one question: retrieval, context, prompt, one model call, and stats.

This workflow has no source-storage access and does not manage instance files.
It returns the exact prepared messages so the common recorder can save them.
Each question is independent; previous query records are not context inputs.
"""

import time
from pathlib import Path

from .context import build_context
from .prompts import build_messages
from .retrieval import hybrid_bm25_mlateon as search

# Experiments can substitute this pair of functions without changing the
# context, prompt or answering model. The default pair uses BM25 + mLateOn.
retrieve = search.retrieve


def prepare(instance_path: Path) -> dict:
    """Prepare the default's components, then validate their combined representation.

    Each component reuses its completed index when sources and settings match.
    New or changed sources need preparation before the strict hybrid retriever
    can read them. Keeping that step here leaves the saved retrieval algorithm
    unchanged and keeps index construction outside question retrieval timing.
    """
    started = time.perf_counter()
    word_record = search.word_search.prepare(instance_path)
    mlate_record = search.mlate_search.prepare(instance_path)
    record = search.prepare(instance_path)
    record["components"] = {"bm25": word_record, "mlateon": mlate_record}
    record["reused"] = word_record["reused"] and mlate_record["reused"]
    record["preparation_elapsed_seconds"] = time.perf_counter() - started
    return record


def prepare_search(instance_path: Path) -> dict:
    """Prepare the selected method without asking a question or calling the answerer."""
    return prepare(instance_path)


class AnsweringError(RuntimeError):
    """Provider-independent failure with only safe diagnostic fields for the API and CLI."""

    def __init__(self, code: str, *, stage: str, http_status: int | None = None):
        """Expose sanitized provider diagnostics without leaking its exception or response body."""
        self.code = code
        self.stage = stage
        self.http_status = http_status
        suffix = f" (HTTP {http_status})" if http_status is not None else ""
        super().__init__(f"{stage}: {code}{suffix}")


def answer_question(question: str, instance_path: Path) -> dict:
    """Retrieve passages for the selected instance and answer one independent question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("The message must be a non-empty string")
    started = time.perf_counter()
    # Direct CLI/API questions also work after first ingestion or adding data.
    # Benchmarks prepare explicitly before their questions; this then reuses
    # those artifacts. Construction/model loading is not retrieval latency.
    prepare(instance_path)
    retrieval_started = time.perf_counter()
    # Stop this timer before context construction or the answering model call.
    passages = retrieve(question, instance_path)
    retrieval_elapsed_seconds = time.perf_counter() - retrieval_started
    context = build_context(question, passages)
    messages = build_messages(context)

    # Delay the provider import until an actual question. Instance creation
    # and source ingestion continue to work without model credentials or SDKs.
    from llm_provider import LLMError, call_llm

    try:
        reply = call_llm(messages)
    except LLMError as error:
        # Keep provider-specific error types inside this boundary. The CLI and
        # recorder can explain a timeout or HTTP failure using safe fields.
        raise AnsweringError(error.code, stage=error.stage, http_status=error.http_status) from None
    return {
        "answer": reply.text,
        "status": reply.status,
        # Keep readable user/search context entries beside the exact serialized
        # messages in the query record, using the same data as the model request.
        "context": context,
        "messages": messages,
        "finish_reason": reply.finish_reason,
        "response_id": reply.response_id,
        "stats": {
            "elapsed_seconds": time.perf_counter() - started,
            "retrieval_elapsed_seconds": retrieval_elapsed_seconds,
            "model_elapsed_seconds": reply.elapsed_seconds,
            "model_calls": 1,
            # Count the retrieval invocation even when the selected method is
            # blank and returns no passages.
            "search_calls": 1,
            "provider": reply.provider,
            "requested_model": reply.requested_model,
            "model": reply.model,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
        },
    }
