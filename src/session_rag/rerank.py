"""Cross-encoder reranking over a candidate shortlist.

A reranker scores each (query, passage) pair jointly, unlike independently
embedded query/document vectors, and typically repairs ranking errors where
lexical overlap misorders the shortlist. Reranking is a refinement stage: it
reorders candidates produced by FTS5/vector fusion and must never lose
results, so every failure degrades to the unranked fusion order.

Wire formats (inspected against vendor docs):
- llama-server ``POST /v1/rerank`` (requires ``--reranking`` + a GGUF rerank
  model): Jina-style ``{"query", "documents"}`` returns
  ``{"results": [{"index", "relevance_score"}]}``; TEI-style ``{"query",
  "texts"}`` returns a bare ``[{"index", "score"}]`` list.
- Cohere ``POST {base}/rerank``: ``{"model", "query", "documents"}`` returns
  ``{"results": [{"index", "relevance_score"}]}``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from session_rag.config import AppConfig, RerankConfig

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class RerankError(RuntimeError):
    """Base error raised by reranking providers."""


class RerankConnectionError(RerankError):
    """Rerank endpoint connection failure.

    Raised when an endpoint cannot be reached or returns invalid data.
    """


class RerankConfigError(RerankError):
    """Raised when rerank configuration is incomplete or invalid."""


@dataclass(slots=True)
class RerankHit:
    """Relevance score for one candidate, referencing its input position."""

    index: int
    score: float


class Reranker(Protocol):
    """Unified interface for cross-encoder rerank providers."""

    def rerank(self, query: str, documents: list[str]) -> list[RerankHit]:
        """Score documents against the query."""
        ...

    def close(self) -> None:
        """Release the provider's network resources."""
        ...

    def __enter__(self) -> Reranker:
        """Return the reranker as a context manager."""
        ...

    def __exit__(self, *args: Any) -> None:
        """Close the reranker on context manager exit."""
        ...


def _is_localhost(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in _LOCAL_HOSTS


def _parse_result_items(payload: Any) -> list[RerankHit]:
    """Parse rerank result items into RerankHit records.

    Handles llama-server Jina/TEI and Cohere response shapes.
    """
    items: Any = (
        payload.get("results", []) if isinstance(payload, dict) else payload
    )
    if not isinstance(items, list):
        raise RerankConnectionError(
            f"Unexpected rerank response shape: {type(payload).__name__}"
        )
    hits: list[RerankHit] = []
    for item in items:
        if not isinstance(item, dict) or "index" not in item:
            continue
        raw_score = item.get("relevance_score", item.get("score", 0.0))
        try:
            hits.append(
                RerankHit(index=int(item["index"]), score=float(raw_score))
            )
        except (TypeError, ValueError):
            continue
    return hits


class _BaseHttpReranker:
    """Shared HTTP lifecycle and retry logic for rerank clients."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None,
        timeout_seconds: float,
        max_retries: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._max_retries = max(0, max_retries)
        self._client = httpx.Client(
            timeout=timeout_seconds, headers=headers, transport=transport
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> _BaseHttpReranker:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _retry_delay(
        self, attempt: int, resp: httpx.Response | None = None
    ) -> float:
        if resp is not None:
            ra = resp.headers.get("Retry-After")
            if ra:
                try:
                    return min(30.0, max(0.1, float(ra)))
                except ValueError:
                    pass
        return min(10.0, 0.5 * (2**attempt))

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        url = f"{self.base_url}{path}"
        attempt = 0
        while True:
            try:
                resp = self._client.post(url, json=payload)
            except httpx.HTTPError as exc:
                if (
                    isinstance(
                        exc, (httpx.ConnectError, httpx.TimeoutException)
                    )
                    and attempt < self._max_retries
                ):
                    time.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                raise RerankConnectionError(
                    f"Rerank request to {url} failed: {exc}"
                ) from exc
            if resp.status_code in (401, 403):
                raise RerankConfigError(
                    f"Rerank endpoint {url} rejected credentials "
                    f"(HTTP {resp.status_code})"
                )
            if (
                resp.status_code in _RETRYABLE_STATUS_CODES
                and attempt < self._max_retries
            ):
                time.sleep(self._retry_delay(attempt, resp))
                attempt += 1
                continue
            if resp.status_code >= 400:
                raise RerankError(
                    f"Rerank endpoint {url} returned "
                    f"HTTP {resp.status_code}: {resp.text[:200]}"
                )
            try:
                return resp.json()
            except ValueError as exc:
                raise RerankConnectionError(
                    f"Rerank endpoint {url} returned invalid JSON"
                ) from exc


class LlamaCppReranker(_BaseHttpReranker):
    """Client for llama-server reranking.

    Uses ``POST /v1/rerank`` with the Jina-style ``documents`` format.
    """

    def __init__(
        self,
        cfg: RerankConfig,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Configure the llama-server rerank client."""
        super().__init__(
            cfg.effective_base_url(),
            api_key=cfg.resolve_api_key(),
            timeout_seconds=cfg.timeout_seconds,
            max_retries=cfg.max_retries,
            transport=transport,
        )
        self.cfg = cfg

    def rerank(self, query: str, documents: list[str]) -> list[RerankHit]:
        """Rerank documents by relevance, best first."""
        if not documents:
            return []
        payload: dict[str, Any] = {"query": query, "documents": documents}
        if self.cfg.model:
            payload["model"] = self.cfg.model
        data = self._post("/v1/rerank", payload)
        hits = _parse_result_items(data)
        return sorted(hits, key=lambda h: h.score, reverse=True)


class CohereCompatibleReranker(_BaseHttpReranker):
    """Client for Cohere-compatible ``POST /rerank`` endpoints."""

    def __init__(
        self,
        cfg: RerankConfig,
        *,
        require_api_key: bool | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Configure the Cohere-compatible rerank client."""
        base_url = cfg.effective_base_url()
        if not cfg.model:
            raise RerankConfigError(
                "rerank.model is required for the cohere_compatible provider"
            )
        need_key = (
            (not _is_localhost(base_url))
            if require_api_key is None
            else require_api_key
        )
        api_key = cfg.resolve_api_key()
        if need_key and not api_key:
            env_hint = cfg.api_key_env or "COHERE_API_KEY"
            raise RerankConfigError(
                f"API key required for rerank endpoint {base_url}; "
                f"set environment variable {env_hint} or configure "
                "rerank.api_key."
            )
        super().__init__(
            base_url,
            api_key=api_key,
            timeout_seconds=cfg.timeout_seconds,
            max_retries=cfg.max_retries,
            transport=transport,
        )
        self.cfg = cfg

    def rerank(self, query: str, documents: list[str]) -> list[RerankHit]:
        """Rerank documents by relevance, best first."""
        if not documents:
            return []
        data = self._post(
            "/rerank",
            {"model": self.cfg.model, "query": query, "documents": documents},
        )
        hits = _parse_result_items(data)
        return sorted(hits, key=lambda h: h.score, reverse=True)


def create_reranker(
    cfg: AppConfig, *, transport: httpx.BaseTransport | None = None
) -> Reranker | None:
    """Build the configured reranker, or None when reranking is disabled."""
    rcfg = cfg.rerank
    if not rcfg.enabled:
        return None
    if rcfg.provider == "llama_cpp":
        return LlamaCppReranker(rcfg, transport=transport)
    if rcfg.provider == "cohere_compatible":
        return CohereCompatibleReranker(rcfg, transport=transport)
    raise RerankConfigError(f"Unknown rerank provider {rcfg.provider!r}")
