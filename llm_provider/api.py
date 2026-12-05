"""Common entry point: validate messages, select the provider, and measure the call."""

import time
from collections.abc import Sequence
from dataclasses import replace

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

from . import cisco, openai
from .config import load_config
from .types import LLMError, LLMResponse, Message


def call_llm(messages: Sequence[Message], *, max_output_tokens: int | None = None) -> LLMResponse:
    """Make one text-generation request using the current llm_provider/.env settings."""
    clean_messages = _validate_messages(messages)
    if max_output_tokens is not None and (type(max_output_tokens) is not int or max_output_tokens <= 0):
        raise ValueError("max_output_tokens must be a positive integer")
    config = load_config()
    limit = config.max_output_tokens if max_output_tokens is None else max_output_tokens
    started = time.perf_counter()
    try:
        backend = cisco if config.provider == "cisco" else openai
        result = backend.call(config, clean_messages, limit)
        _validate_response(result)
    except APITimeoutError:
        raise LLMError("timeout") from None
    except APIStatusError as exc:
        raise LLMError("http_error", http_status=exc.status_code) from None
    except APIConnectionError:
        raise LLMError("connection_error") from None
    except APIError:
        raise LLMError("invalid_provider_response", stage="response") from None
    except (KeyError, TypeError, AttributeError, ValueError):
        raise LLMError("invalid_provider_response", stage="response") from None
    return replace(result, elapsed_seconds=time.perf_counter() - started)


def _validate_messages(messages: Sequence[Message]) -> list[Message]:
    """Accept a deliberately small, portable text-message contract for both APIs."""
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        raise ValueError("messages must be a non-empty list of role/content dictionaries")
    cleaned = []
    for message in messages:
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] not in ("system", "user", "assistant")
                or not isinstance(message["content"], str) or not message["content"].strip()):
            raise ValueError("Each message needs a system/user/assistant role and non-empty text content")
        cleaned.append({"role": message["role"], "content": message["content"]})
    return cleaned


def _validate_response(result: LLMResponse) -> None:
    """Do not confuse missing text or malformed metadata with a successful reply."""
    if not isinstance(result.text, str) or (result.status == "completed" and not result.text.strip()):
        raise LLMError("empty_or_invalid_text", stage="response")
    for value in (result.model, result.response_id):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise LLMError("invalid_provider_response", stage="response")
