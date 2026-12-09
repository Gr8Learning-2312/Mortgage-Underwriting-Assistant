"""Factories for the chat model and the embedding model.

One place builds every model client from `Settings`, so the model name, temperature and endpoint
are never hard-coded elsewhere. `OPENAI_BASE_URL` is optional: leave it empty for OpenAI, or set it
for an OpenAI-compatible proxy.
"""

from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import Settings, get_settings
from app.errors import MissingAPIKeyError


def _client_kwargs(settings: Settings) -> dict[str, Any]:
    if not settings.has_api_key:
        raise MissingAPIKeyError("No OpenAI API key is configured.")
    kwargs: dict[str, Any] = {"api_key": settings.openai_api_key}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return kwargs


def get_llm(settings: Settings | None = None) -> ChatOpenAI:
    """Return the chat model used by every agent (deterministic: temperature from settings, 0 by default)."""
    settings = settings or get_settings()
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
        max_retries=2,
        **_client_kwargs(settings),
    )


def get_embeddings(settings: Settings | None = None) -> OpenAIEmbeddings:
    """Return the embedding model used to index and query the policy manual."""
    settings = settings or get_settings()
    return OpenAIEmbeddings(model=settings.embedding_model, **_client_kwargs(settings))
