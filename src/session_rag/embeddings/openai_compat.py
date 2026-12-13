"""OpenAI-compatible embeddings HTTP provider.

Supports OpenAI, OpenRouter, Ollama, vLLM, and llama-server.
"""

from __future__ import annotations

import logging
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from session_rag.chunking import get_token_counter
from session_rag.config import EmbeddingsConfig
from session_rag.embeddings.base import (
    EmbeddingConfigError,
    EmbeddingConnectionError,
    EmbeddingError,
    l2_normalize,
    prepare_text_for_embedding,
)

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _is_localhost(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in _LOCAL_HOSTS


class OpenAICompatibleEmbedder:
    """Client for OpenAI-compatible `/embeddings` endpoints."""

    def __init__(
        self,
        cfg: EmbeddingsConfig,
        *,
        base_url: str | None = None,
        require_api_key: bool | None = None,
        for_query: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Configure the endpoint client, auth headers, and retries."""
        self.cfg = cfg
        self.base_url = (base_url or cfg.effective_base_url()).rstrip("/")
        self.for_query = for_query
        self.counter = get_token_counter()

        need_key = (
            (
                not _is_localhost(self.base_url)
                and cfg.provider == "openai_compatible"
            )
            if require_api_key is None
            else require_api_key
        )
        api_key = cfg.resolve_api_key()
        if need_key and not api_key:
            env_hint = cfg.api_key_env or "OPENAI_API_KEY"
            raise EmbeddingConfigError(
                f"API key required for embedding endpoint {self.base_url}; "
                f"set environment variable {env_hint} or configure "
                "embeddings.api_key."
            )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        timeout = (
            cfg.query_timeout_seconds if for_query else cfg.timeout_seconds
        )
        self._max_retries = 0 if for_query else max(0, cfg.max_retries)
        self._client = httpx.Client(
            timeout=timeout,
            headers=headers,
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> OpenAICompatibleEmbedder:
        """Return this embedder as a context manager."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Close the embedder on context manager exit."""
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

    def _post_embeddings(self, batch: list[str]) -> list[list[float]]:
        url = f"{self.base_url}/embeddings"
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "input": batch,
        }
        if self.cfg.dimensions is not None:
            payload["dimensions"] = self.cfg.dimensions

        last_exc: Exception | None = None
        resp: httpx.Response | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.post(url, json=payload)
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(self._retry_delay(attempt))
                    continue
                raise EmbeddingConnectionError(
                    f"Failed to connect to embedding endpoint {url}: {exc}"
                ) from exc

            if resp.status_code == 200:
                break

            if (
                resp.status_code in _RETRYABLE_STATUS_CODES
                and attempt < self._max_retries
            ):
                time.sleep(self._retry_delay(attempt, resp))
                continue

            body_preview = resp.text[:300].strip()
            raise EmbeddingError(
                f"Embedding request to {url} failed "
                f"with HTTP {resp.status_code}: {body_preview}"
            )
        else:
            raise EmbeddingConnectionError(
                f"Failed to connect to embedding endpoint {url}: {last_exc}"
            )

        assert resp is not None
        try:
            body = resp.json()
        except ValueError as exc:
            raise EmbeddingError(
                f"Invalid JSON from embedding endpoint {url}: {exc}"
            ) from exc

        data = body.get("data")
        if not isinstance(data, list) or len(data) != len(batch):
            got = len(data) if isinstance(data, list) else type(data).__name__
            raise EmbeddingError(
                f"Embedding response count mismatch from {url}: "
                f"expected {len(batch)}, got {got}"
            )

        indexed: list[tuple[int, list[float]]] = []
        for pos, item in enumerate(data):
            if not isinstance(item, dict) or not isinstance(
                item.get("embedding"), list
            ):
                raise EmbeddingError(
                    f"Malformed embedding item at position {pos} from {url}"
                )
            raw_vec = [float(x) for x in item["embedding"]]
            if not raw_vec:
                raise EmbeddingError(
                    f"Empty embedding vector returned "
                    f"at position {pos} from {url}"
                )
            idx = int(item.get("index", pos))
            indexed.append((idx, raw_vec))

        indexed.sort(key=lambda pair: pair[0])
        vectors = [vec for _, vec in indexed]

        expected_dim = self.cfg.dimensions or len(vectors[0])
        for pos, vec in enumerate(vectors):
            if len(vec) != expected_dim:
                raise EmbeddingError(
                    f"Embedding dimension mismatch at item {pos}: "
                    f"expected {expected_dim}, got {len(vec)}"
                )

        if self.cfg.normalize:
            vectors = [l2_normalize(v) for v in vectors]
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents with prefixing and batching."""
        if not texts:
            return []

        prepared: list[str] = []
        truncated_count = 0
        for txt in texts:
            prep, was_trunc = prepare_text_for_embedding(
                txt,
                self.cfg.document_prefix,
                self.cfg.max_input_tokens,
                self.counter,
            )
            if was_trunc:
                truncated_count += 1
            prepared.append(prep)

        if truncated_count:
            logger.debug(
                "Truncated %d chunk(s) to max_input_tokens=%d before embedding",
                truncated_count,
                self.cfg.max_input_tokens,
            )

        out: list[list[float]] = []
        bs = max(1, self.cfg.batch_size)
        for start in range(0, len(prepared), bs):
            out.extend(self._post_embeddings(prepared[start : start + bs]))
        return out

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query with the query prefix."""
        prep, _ = prepare_text_for_embedding(
            text,
            self.cfg.query_prefix,
            self.cfg.max_input_tokens,
            self.counter,
        )
        return self._post_embeddings([prep])[0]

    def health_check(self) -> dict[str, Any]:
        """Probe the /models endpoint and report status."""
        url = f"{self.base_url}/models"
        try:
            resp = self._client.get(url, timeout=self.cfg.query_timeout_seconds)
            ok = 200 <= resp.status_code < 400
            return {
                "ok": ok,
                "provider": self.cfg.provider,
                "base_url": self.base_url,
                "status_code": resp.status_code,
            }
        except httpx.HTTPError as exc:
            return {
                "ok": False,
                "provider": self.cfg.provider,
                "base_url": self.base_url,
                "error": str(exc),
            }
