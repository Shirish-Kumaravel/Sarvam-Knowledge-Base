"""Provider-independent message, response, and error contracts."""

from dataclasses import dataclass
from typing import Literal, TypedDict


class Message(TypedDict):
    """One text message; callers supply all context needed for this call."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMResponse:
    """Text and comparable statistics, regardless of the selected provider."""

    text: str
    provider: str
    requested_model: str
    model: str | None
    input_tokens: int | None
    output_tokens: int | None
    status: Literal["completed", "truncated"]
    finish_reason: str
    response_id: str | None
    elapsed_seconds: float = 0.0


class LLMError(RuntimeError):
    """Safe error details without credentials, prompts, or upstream error bodies."""

    def __init__(self, code: str, *, stage: str = "inference", http_status: int | None = None):
        """Keep a small, inspectable error contract for callers and future logs."""
        self.code = code
        self.stage = stage
        self.http_status = http_status
        suffix = f" (HTTP {http_status})" if http_status is not None else ""
        super().__init__(f"{stage}: {code}{suffix}")


def token_counts(usage: dict | None, input_key: str, output_key: str) -> tuple[int | None, int | None]:
    """Map provider token names; missing usage stays unknown rather than zero."""
    if usage is None:
        return None, None
    if not isinstance(usage, dict):
        raise LLMError("invalid_usage", stage="response")
    counts = usage.get(input_key), usage.get(output_key)
    if any(value is not None and (type(value) is not int or value < 0) for value in counts):
        raise LLMError("invalid_usage", stage="response")
    return counts
