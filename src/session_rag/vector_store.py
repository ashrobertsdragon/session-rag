"""Qdrant REST vector store client.

Uses one multitenant per-profile collection via httpx.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

import httpx

from session_rag.config import QdrantConfig
from session_rag.filters import normalize_search_bound
from session_rag.models import ChunkRecord, SearchFilters
from session_rag.project_resolver import GLOBAL_SLUG


class VectorStoreError(RuntimeError):
    """Base error raised by the Qdrant vector store client."""


class VectorStoreConnectionError(VectorStoreError):
    """Raised when Qdrant cannot be reached or times out."""


class VectorStoreDimensionError(VectorStoreError):
    """Qdrant collection vector dimension mismatch.

    Raised when an existing collection disagrees with the embedder.
    """


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Map a chunk_id to a deterministic UUID string for Qdrant point IDs."""
    if len(chunk_id) == 32:
        try:
            return str(uuid.UUID(hex=chunk_id))
        except ValueError:
            pass
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"session-rag:{chunk_id}"))


def chunk_to_qdrant_payload(
    chunk: ChunkRecord | dict[str, Any],
) -> dict[str, Any]:
    """Build a compact filter/provenance payload.

    Full text stays in catalog.sqlite; only metadata is stored.
    """
    if isinstance(chunk, ChunkRecord):
        return {
            "chunk_id": chunk.chunk_id,
            "project_slug": chunk.project_slug,
            "harness": chunk.harness,
            "profile": chunk.profile,
            "record_kind": chunk.record_kind,
            "session_uid": chunk.session_uid,
            "artifact_uid": chunk.artifact_uid,
            "title": chunk.title,
            "artifact_name": chunk.artifact_name,
            "git_branch": chunk.git_branch,
            "timestamp_start": chunk.timestamp_start,
            "timestamp_end": chunk.timestamp_end,
            "content_hash": chunk.content_hash,
            "token_count": chunk.token_count,
            "context_version": chunk.context_version,
        }
    return {
        "chunk_id": chunk["chunk_id"],
        "project_slug": chunk["project_slug"],
        "harness": chunk["harness"],
        "profile": chunk["profile"],
        "record_kind": chunk["record_kind"],
        "session_uid": chunk.get("session_uid"),
        "artifact_uid": chunk.get("artifact_uid"),
        "title": chunk.get("title"),
        "artifact_name": chunk.get("artifact_name"),
        "git_branch": chunk.get("git_branch"),
        "timestamp_start": chunk.get("timestamp_start"),
        "timestamp_end": chunk.get("timestamp_end"),
        "content_hash": chunk.get("content_hash"),
        "token_count": chunk.get("token_count"),
        "context_version": chunk.get("context_version"),
    }


def build_qdrant_filter(
    project_slug: str, filters: SearchFilters
) -> dict[str, Any]:
    """Build Qdrant REST filter matching Fts5Retriever semantics."""
    must: list[dict[str, Any]] = []
    if filters.include_global and project_slug != GLOBAL_SLUG:
        must.append(
            {
                "key": "project_slug",
                "match": {"any": [project_slug, GLOBAL_SLUG]},
            }
        )
    else:
        must.append({"key": "project_slug", "match": {"value": project_slug}})

    if filters.harnesses:
        must.append(
            {"key": "harness", "match": {"any": list(filters.harnesses)}}
        )
    if filters.record_kinds:
        must.append(
            {"key": "record_kind", "match": {"any": list(filters.record_kinds)}}
        )
    for bound, operator in (
        (normalize_search_bound(filters.since), "gte"),
        (normalize_search_bound(filters.until, end_of_day=True), "lte"),
    ):
        if bound:
            columns = ("timestamp_end", "timestamp_start")
            if operator == "lte":
                columns = columns[::-1]
            must.append(
                {
                    "should": [
                        {"key": key, "range": {operator: bound}}
                        for key in columns
                    ]
                }
            )
    out: dict[str, Any] = {"must": must}
    if filters.excludes_subagents():
        out["must_not"] = [
            {"key": "record_kind", "match": {"value": "subagent_transcript"}}
        ]
    return out


class QdrantVectorStore:
    """REST client for Qdrant collections.

    Manages multitenant payload indexes and point search.
    """

    def __init__(
        self,
        qdrant_cfg: QdrantConfig,
        collection_name: str,
        *,
        for_query: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Configure the client for one collection."""
        self.cfg = qdrant_cfg
        self.collection_name = collection_name
        self.base_url = qdrant_cfg.url.rstrip("/")

        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = qdrant_cfg.resolve_api_key()
        if api_key:
            headers["api-key"] = api_key

        timeout = (
            qdrant_cfg.query_timeout_seconds
            if for_query
            else qdrant_cfg.timeout_seconds
        )
        self._client = httpx.Client(
            timeout=timeout,
            headers=headers,
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> QdrantVectorStore:
        """Return this store as a context manager."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Close the store on context manager exit."""
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        allow_404: bool = False,
        timeout: float | None = None,
    ) -> httpx.Response:
        url = f"{self.base_url}{path}"
        try:
            resp = self._client.request(
                method,
                url,
                json=json_body,
                timeout=timeout
                if timeout is not None
                else self._client.timeout,
            )
        except httpx.TransportError as exc:
            raise VectorStoreConnectionError(
                f"Failed to connect to Qdrant at {self.base_url}: {exc}"
            ) from exc

        if resp.status_code == 404 and allow_404:
            return resp
        if not (200 <= resp.status_code < 300):
            preview = resp.text[:300].strip()
            raise VectorStoreError(
                f"Qdrant {method} {path} failed "
                f"with HTTP {resp.status_code}: {preview}"
            )
        return resp

    def health_check(self) -> dict[str, Any]:
        """Check Qdrant /readyz and inspect target collection state."""
        try:
            ready = self._client.get(
                f"{self.base_url}/readyz",
                timeout=self.cfg.query_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            return {
                "ok": False,
                "url": self.base_url,
                "collection_name": self.collection_name,
                "error": str(exc),
            }

        if ready.status_code != 200:
            return {
                "ok": False,
                "url": self.base_url,
                "collection_name": self.collection_name,
                "status_code": ready.status_code,
            }

        col_resp = self._request(
            "GET",
            f"/collections/{self.collection_name}",
            allow_404=True,
            timeout=self.cfg.query_timeout_seconds,
        )
        if col_resp.status_code == 404:
            return {
                "ok": True,
                "url": self.base_url,
                "collection_name": self.collection_name,
                "collection_exists": False,
                "points_count": 0,
                "vector_size": None,
            }

        result = col_resp.json().get("result") or {}
        vectors_cfg = ((result.get("config") or {}).get("params") or {}).get(
            "vectors"
        ) or {}
        vec_size = (
            vectors_cfg.get("size") if isinstance(vectors_cfg, dict) else None
        )
        return {
            "ok": True,
            "url": self.base_url,
            "collection_name": self.collection_name,
            "collection_exists": True,
            "points_count": int(result.get("points_count") or 0),
            "vector_size": vec_size,
        }

    def _ensure_payload_indexes(self) -> None:
        indexes: list[dict[str, Any]] = [
            {
                "field_name": "project_slug",
                "field_schema": {"type": "keyword", "is_tenant": True},
            },
            {"field_name": "harness", "field_schema": "keyword"},
            {"field_name": "record_kind", "field_schema": "keyword"},
            {"field_name": "timestamp_start", "field_schema": "datetime"},
            {"field_name": "timestamp_end", "field_schema": "datetime"},
            {"field_name": "chunk_id", "field_schema": "keyword"},
        ]
        for idx_spec in indexes:
            self._request(
                "PUT",
                f"/collections/{self.collection_name}/index?wait=true",
                json_body=idx_spec,
            )

    def ensure_collection(self, vector_size: int) -> bool:
        """Create the collection and payload indexes if missing.

        Verifies vector_size against an existing collection.
        """
        resp = self._request(
            "GET", f"/collections/{self.collection_name}", allow_404=True
        )
        if resp.status_code == 200:
            result = resp.json().get("result") or {}
            vectors_cfg = (
                (result.get("config") or {}).get("params") or {}
            ).get("vectors") or {}
            existing_size = (
                vectors_cfg.get("size")
                if isinstance(vectors_cfg, dict)
                else None
            )
            if existing_size is not None and int(existing_size) != vector_size:
                raise VectorStoreDimensionError(
                    f"Qdrant collection '{self.collection_name}' "
                    f"has vector size {existing_size}, "
                    f"but embedder produced size {vector_size}."
                )
            self._ensure_payload_indexes()
            return False

        self._request(
            "PUT",
            f"/collections/{self.collection_name}",
            json_body={
                "vectors": {"size": vector_size, "distance": "Cosine"},
                "hnsw_config": {"payload_m": 16, "m": 0},
            },
        )
        self._ensure_payload_indexes()
        return True

    def upsert_chunks(
        self,
        chunks: Sequence[ChunkRecord | dict[str, Any]],
        vectors: list[list[float]],
    ) -> int:
        """Upsert chunks and vectors in batches.

        Returns the total number of upserted points.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk/vector count mismatch: {len(chunks)} chunks "
                f"vs {len(vectors)} vectors"
            )
        if not chunks:
            return 0

        bs = max(1, self.cfg.upsert_batch_size)
        total = 0
        for start in range(0, len(chunks), bs):
            chunk_batch = chunks[start : start + bs]
            vec_batch = vectors[start : start + bs]
            points = []
            for chunk, vec in zip(chunk_batch, vec_batch, strict=True):
                payload = chunk_to_qdrant_payload(chunk)
                points.append(
                    {
                        "id": chunk_id_to_point_id(str(payload["chunk_id"])),
                        "vector": vec,
                        "payload": payload,
                    }
                )
            self._request(
                "PUT",
                f"/collections/{self.collection_name}/points?wait=true",
                json_body={"points": points},
            )
            total += len(points)
        return total

    def delete_chunk_ids(self, chunk_ids: list[str]) -> int:
        """Delete points by chunk_id in batches.

        Ignores 404 when the collection does not exist.
        """
        if not chunk_ids:
            return 0
        bs = max(1, self.cfg.upsert_batch_size)
        total = 0
        for start in range(0, len(chunk_ids), bs):
            batch = chunk_ids[start : start + bs]
            point_ids = [chunk_id_to_point_id(cid) for cid in batch]
            resp = self._request(
                "POST",
                f"/collections/{self.collection_name}/points/delete?wait=true",
                json_body={"points": point_ids},
                allow_404=True,
            )
            if resp.status_code == 404:
                return total
            total += len(batch)
        return total

    def delete_project(self, project_slug: str) -> None:
        """Delete all points for one project_slug.

        No-op when the collection is missing.
        """
        self._request(
            "POST",
            f"/collections/{self.collection_name}/points/delete?wait=true",
            json_body={
                "filter": {
                    "must": [
                        {
                            "key": "project_slug",
                            "match": {"value": project_slug},
                        }
                    ]
                }
            },
            allow_404=True,
        )

    def count_points(self, project_slug: str | None = None) -> int:
        """Return exact point count for the collection or one project_slug."""
        body: dict[str, Any] = {"exact": True}
        if project_slug is not None:
            body["filter"] = {
                "must": [
                    {"key": "project_slug", "match": {"value": project_slug}}
                ]
            }
        resp = self._request(
            "POST",
            f"/collections/{self.collection_name}/points/count",
            json_body=body,
            allow_404=True,
        )
        if resp.status_code == 404:
            return 0
        result = resp.json().get("result") or {}
        return int(result.get("count") or 0)

    def search(
        self,
        query_vector: list[float],
        project_slug: str,
        filters: SearchFilters,
        limit: int,
        score_threshold: float | None = None,
    ) -> list[tuple[str, str, float]]:
        """Run filtered vector search.

        Returns (chunk_id, project_slug, score) tuples.
        """
        body: dict[str, Any] = {
            "query": query_vector,
            "filter": build_qdrant_filter(project_slug, filters),
            "limit": limit,
            "with_payload": ["chunk_id", "project_slug"],
        }
        if score_threshold is not None:
            body["score_threshold"] = score_threshold

        resp = self._request(
            "POST",
            f"/collections/{self.collection_name}/points/query",
            json_body=body,
            allow_404=True,
        )
        if resp.status_code == 404:
            return []

        result = resp.json().get("result")
        if isinstance(result, dict):
            points = result.get("points") or []
        elif isinstance(result, list):
            points = result
        else:
            points = []

        hits: list[tuple[str, str, float]] = []
        for pt in points:
            if not isinstance(pt, dict):
                continue
            payload = pt.get("payload") or {}
            cid = payload.get("chunk_id")
            if not cid:
                continue
            slug = str(payload.get("project_slug") or project_slug)
            score = float(pt.get("score") or 0.0)
            hits.append((str(cid), slug, score))
        return hits
