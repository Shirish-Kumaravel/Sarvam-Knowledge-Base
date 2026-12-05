"""Read this folder's .env on each call; configuration never contacts a model."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parent / ".env"


class ConfigurationError(ValueError):
    """Invalid settings, reported by name without revealing their values."""


@dataclass(frozen=True)
class Config:
    """Only settings needed by these two transports; secrets are hidden in repr."""

    provider: str
    model: str
    max_output_tokens: int
    timeout_seconds: float
    reasoning_effort: str | None
    api_version: str = "2025-01-01-preview"
    api_key: str = field(default="", repr=False)
    client_id: str = field(default="", repr=False)
    client_secret: str = field(default="", repr=False)
    application_key: str = field(default="", repr=False)


def load_config() -> Config:
    """File values override shell values, including blanks; never mutate os.environ."""
    values = dict(os.environ)
    if ENV_FILE.exists():
        values.update({key: value or "" for key, value in dotenv_values(ENV_FILE, interpolate=False).items()})

    def read(key: str, default: str = "") -> str:
        """Read a setting without interpolating shell expressions or other secrets."""
        return values.get(key, default).strip()

    def required(key: str) -> str:
        """Reject missing credentials before any request is made."""
        value = read(key)
        if not value:
            raise ConfigurationError(f"Fill {key} in llm_provider/.env")
        return value

    provider = required("MODEL_PROVIDER").lower()
    if provider not in {"cisco", "openai"}:
        raise ConfigurationError("MODEL_PROVIDER must be cisco or openai")
    model = required("MODEL_NAME")
    try:
        limit = int(read("MODEL_MAX_OUTPUT_TOKENS", "1024"))
        timeout = float(read("MODEL_TIMEOUT_SECONDS", "120"))
    except ValueError:
        raise ConfigurationError("Check MODEL_MAX_OUTPUT_TOKENS and MODEL_TIMEOUT_SECONDS") from None
    if limit <= 0 or not math.isfinite(timeout) or timeout <= 0:
        raise ConfigurationError("Output tokens and timeout must be positive finite numbers")

    common = dict(provider=provider, model=model, max_output_tokens=limit,
                  timeout_seconds=timeout, reasoning_effort=read("MODEL_REASONING_EFFORT") or None)
    if provider == "openai":
        return Config(**common, api_key=required("OPENAI_API_KEY"))
    return Config(**common, client_id=required("AZURE_CLIENT_ID"),
                  client_secret=required("AZURE_CLIENT_SECRET"),
                  application_key=required("AZURE_OPENAI_API_APP_KEY"),
                  api_version=read("AZURE_OPENAI_API_VERSION", "2025-01-01-preview") or "2025-01-01-preview")
