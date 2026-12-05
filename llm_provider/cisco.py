"""Cisco OAuth authentication and the gateway's Azure-shaped Chat Completions API."""

import json
import math
import threading
import time

import httpx2 as httpx
from openai import AzureOpenAI

from .config import Config
from .types import LLMError, LLMResponse, Message, token_counts

TOKEN_URL = "https://id.cisco.com/oauth2/default/v1/token"
GATEWAY_URL = "https://chat-ai.cisco.com"
_token_cache: dict = {}
_token_lock = threading.Lock()


def _access_token(config: Config) -> str:
    """Reuse a token in this process, refreshing early or when credentials change."""
    credentials = (config.client_id, config.client_secret)
    with _token_lock:
        if (_token_cache.get("credentials") == credentials
                and time.monotonic() < _token_cache.get("expires_at", 0)):
            return _token_cache["token"]
        try:
            with httpx.Client(timeout=config.timeout_seconds, follow_redirects=False) as client:
                response = client.post(TOKEN_URL, auth=httpx.BasicAuth(*credentials),
                                       data={"grant_type": "client_credentials"})
                response.raise_for_status()
        except httpx.TimeoutException:
            raise LLMError("timeout", stage="authentication") from None
        except httpx.HTTPStatusError as exc:
            raise LLMError("http_error", stage="authentication", http_status=exc.response.status_code) from None
        except httpx.HTTPError:
            raise LLMError("connection_error", stage="authentication") from None
        try:
            payload = response.json()
            token, lifetime = payload["access_token"], payload["expires_in"]
            if not isinstance(token, str) or not token.strip() or isinstance(lifetime, bool):
                raise ValueError
            lifetime = float(lifetime)
            if not math.isfinite(lifetime) or lifetime <= 0:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise LLMError("invalid_token_response", stage="authentication") from None
        _token_cache.clear()
        _token_cache.update(credentials=credentials, token=token,
                            expires_at=time.monotonic() + lifetime - min(60, lifetime * 0.1))
        return token


def call(config: Config, messages: list[Message], max_output_tokens: int) -> LLMResponse:
    """Translate the common request into Cisco's headers, body, and reply format."""
    token = _access_token(config)
    options = {"reasoning_effort": config.reasoning_effort} if config.reasoning_effort else {}
    with AzureOpenAI(api_key=token, azure_endpoint=GATEWAY_URL, api_version=config.api_version,
                     organization="", project="", timeout=config.timeout_seconds, max_retries=0,
                     http_client=httpx.Client(timeout=config.timeout_seconds, follow_redirects=False)) as client:
        raw = client.chat.completions.with_raw_response.create(
            model=config.model, messages=messages, max_completion_tokens=max_output_tokens,
            user=json.dumps({"appkey": config.application_key, "prompt_truncate": "no"}), **options)
        payload = raw.http_response.json()

    choices = payload["choices"]
    if not isinstance(choices, list) or len(choices) != 1:
        raise LLMError("unexpected_choices", stage="response")
    choice = choices[0]
    message, finish = choice["message"], choice["finish_reason"]
    if message.get("refusal"):
        raise LLMError("refusal", stage="response")
    if finish not in {"stop", "length"} or message.get("role") != "assistant":
        raise LLMError("unconfirmed_completion", stage="response")
    text = message.get("content")
    if text is None and finish == "length":
        text = ""
    input_tokens, output_tokens = token_counts(payload.get("usage"), "prompt_tokens", "completion_tokens")
    return LLMResponse(text=text, provider="cisco", requested_model=config.model, model=payload.get("model"),
                       input_tokens=input_tokens, output_tokens=output_tokens,
                       status="truncated" if finish == "length" else "completed", finish_reason=finish,
                       response_id=payload.get("id"))
