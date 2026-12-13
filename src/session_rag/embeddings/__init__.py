"""Embedding provider factory and public exports."""

from __future__ import annotations

import httpx

from session_rag.config import AppConfig
from session_rag.embeddings.base import (
    EmbeddingConfigError,
    EmbeddingConnectionError,
    EmbeddingError,
    EmbeddingProvider,
    l2_normalize,
    prepare_text_for_embedding,
)
from session_rag.embeddings.llama_cpp import (
    LlamaCppEmbedder,
    LlamaCppServerManager,
)
from session_rag.embeddings.openai_compat import OpenAICompatibleEmbedder

__all__ = [
    "EmbeddingConfigError",
    "EmbeddingConnectionError",
    "EmbeddingError",
    "EmbeddingProvider",
    "LlamaCppEmbedder",
    "LlamaCppServerManager",
    "OpenAICompatibleEmbedder",
    "create_embedder",
    "l2_normalize",
    "prepare_text_for_embedding",
]


def create_embedder(
    cfg: AppConfig,
    *,
    for_query: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    provider = cfg.embeddings.provider
    if provider == "llama_cpp":
        return LlamaCppEmbedder(cfg, for_query=for_query, transport=transport)
    if provider == "openai_compatible":
        return OpenAICompatibleEmbedder(
            cfg.embeddings,
            for_query=for_query,
            transport=transport,
        )
    raise EmbeddingConfigError(f"Unsupported embedding provider: {provider!r}")
