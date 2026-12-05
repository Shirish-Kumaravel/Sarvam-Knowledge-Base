"""Standard OpenAI API-key authentication and the stateless Responses API."""

import httpx2 as httpx
from openai import OpenAI

from .config import Config
from .types import LLMError, LLMResponse, Message, token_counts


def call(config: Config, messages: list[Message], max_output_tokens: int) -> LLMResponse:
    """Translate the common request into OpenAI's body and reply format."""
    options = {"reasoning": {"effort": config.reasoning_effort}} if config.reasoning_effort else {}
    with OpenAI(api_key=config.api_key, base_url="https://api.openai.com/v1", organization="", project="",
                timeout=config.timeout_seconds, max_retries=0,
                http_client=httpx.Client(timeout=config.timeout_seconds, follow_redirects=False)) as client:
        raw = client.responses.with_raw_response.create(
            model=config.model, input=messages, max_output_tokens=max_output_tokens, store=False, **options)
        payload = raw.http_response.json()

    status = payload["status"]
    reason = "stop"
    if status == "incomplete":
        reason = payload["incomplete_details"]["reason"]
        if reason != "max_output_tokens":
            raise LLMError("unconfirmed_completion", stage="response")
    elif status != "completed":
        raise LLMError("unconfirmed_completion", stage="response")

    texts = []
    for item in payload["output"]:
        if item["type"] == "reasoning":
            continue
        if item["type"] != "message" or item.get("role") != "assistant":
            raise LLMError("unexpected_output", stage="response")
        if item.get("status") not in ({"completed"} if status == "completed" else {"completed", "incomplete"}):
            raise LLMError("unconfirmed_completion", stage="response")
        for part in item["content"]:
            if part["type"] == "refusal":
                raise LLMError("refusal", stage="response")
            if part["type"] != "output_text" or not isinstance(part.get("text"), str):
                raise LLMError("unexpected_output", stage="response")
            texts.append(part["text"])
    input_tokens, output_tokens = token_counts(payload.get("usage"), "input_tokens", "output_tokens")
    return LLMResponse(text="".join(texts), provider="openai", requested_model=config.model, model=payload.get("model"),
                       input_tokens=input_tokens, output_tokens=output_tokens,
                       status="truncated" if status == "incomplete" else "completed", finish_reason=reason,
                       response_id=payload.get("id"))
