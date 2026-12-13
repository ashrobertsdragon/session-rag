"""Embedding provider protocol, errors, and text/vector helpers."""

from __future__ import annotations

import math
from typing import Any, Protocol

from session_rag.chunking import TokenCounter, get_token_counter


class EmbeddingError(RuntimeError):
    """Base error raised by embedding providers."""


class EmbeddingConnectionError(EmbeddingError):
    """Raised when an embedding endpoint or local server cannot be reached."""


class EmbeddingConfigError(EmbeddingError):
    """Raised when embedding configuration is incomplete or invalid."""


class EmbeddingProvider(Protocol):
    """Unified interface for API and local embedding providers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        ...

    def health_check(self) -> dict[str, Any]:
        """Report provider health and endpoint status."""
        ...

    def close(self) -> None:
        """Release the provider's network resources."""
        ...

    def __enter__(self) -> EmbeddingProvider:
        """Return the provider for use as a context manager."""
        ...

    def __exit__(self, *args: Any) -> None:
        """Close the provider on context manager exit."""
        ...


def l2_normalize(vec: list[float]) -> list[float]:
    """Return an L2-normalized copy of a vector.

    Returns the copy unchanged when the norm is 0.
    """
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return list(vec)
    return [x / norm for x in vec]


def prepare_text_for_embedding(
    text: str,
    prefix: str,
    max_input_tokens: int,
    counter: TokenCounter | None = None,
) -> tuple[str, bool]:
    """Prepend a prefix and truncate to max_input_tokens.

    Returns the prepared text and whether truncation occurred.
    """
    combined = f"{prefix}{text}" if prefix else text
    if max_input_tokens <= 0:
        return combined, False

    tok_counter = counter or get_token_counter()
    if tok_counter.count(combined) <= max_input_tokens:
        return combined, False

    if tok_counter._enc is not None:
        toks = tok_counter._enc.encode(combined, disallowed_special=())
        if len(toks) <= max_input_tokens:
            return combined, False
        return tok_counter._enc.decode(toks[:max_input_tokens]), True

    max_chars = max(1, max_input_tokens * 4)
    return combined[:max_chars], True
