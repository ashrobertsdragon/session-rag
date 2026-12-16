"""Sync catalog chunks into Qdrant vectors incrementally."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
from collections.abc import Generator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from session_rag.config import AppConfig, default_config_path
from session_rag.embeddings import (
    EmbeddingProvider,
    LlamaCppServerManager,
    create_embedder,
)
from session_rag.enrichment import embed_text
from session_rag.late_chunking import (
    STRATEGY_LATE_WINDOW,
    LateChunkItem,
    late_window_inputs,
)
from session_rag.models import ChangelogEntry, ChunkRecord
from session_rag.project_resolver import ProjectResolver
from session_rag.store import (
    ProjectCatalog,
    RegistryStore,
    chmod_private_file,
    ensure_private_dir,
)
from session_rag.vector_store import QdrantVectorStore


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat().replace("+00:00", "Z")


@contextlib.contextmanager
def embed_lock(project_dir: Path) -> Generator[None, None, None]:
    """Acquire an exclusive per-project embedding lock."""
    ensure_private_dir(project_dir.parent)
    ensure_private_dir(project_dir)
    lock_path = project_dir / ".embed.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_f:
        chmod_private_file(lock_path)
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def embed_enabled_hint(cfg: AppConfig) -> str:
    """Explain how to activate freshly written vectors for hybrid search."""
    path = cfg.config_path or default_config_path()
    return (
        "vectors were written while [embeddings] enabled=false; set "
        f"enabled=true in {path} so query/MCP hybrid search uses them"
    )


def _destination_fingerprint(cfg: AppConfig) -> str:
    destination = (cfg.qdrant.url.rstrip("/"), cfg.qdrant_collection_name())
    return hashlib.sha256(json.dumps(destination).encode()).hexdigest()


def watermark_seq_key(profile_fp: str, cfg: AppConfig) -> str:
    """Build the changelog-seq watermark key for a profile and destination."""
    return f"qdrant_sync_seq:{profile_fp}:{_destination_fingerprint(cfg)}"


def watermark_meta_key(profile_fp: str, cfg: AppConfig) -> str:
    """Build the sync-metadata watermark key for a profile and destination."""
    return f"qdrant_sync_meta:{profile_fp}:{_destination_fingerprint(cfg)}"


def _chunk_field(chunk: Any, name: str) -> Any:
    if isinstance(chunk, dict):
        return chunk.get(name)
    return getattr(chunk, name)


def _late_siblings(
    chunks: list[ChunkRecord],
) -> dict[tuple[str | None, str | None], list[tuple[str, int, str]]]:
    siblings: dict[
        tuple[str | None, str | None], list[tuple[str, int, str]]
    ] = {}
    for chunk in chunks:
        owner = (chunk.session_uid, chunk.artifact_uid)
        if owner != (None, None):
            siblings.setdefault(owner, []).append(
                (chunk.chunk_id, chunk.chunk_index, chunk.text)
            )
    return siblings


def _changed_owner_chunks(
    cat: ProjectCatalog, entries: list[ChangelogEntry]
) -> list[ChunkRecord]:
    owners = dict.fromkeys(
        (entry.session_uid, entry.artifact_uid) for entry in entries
    )
    if any(
        entry.op == "delete"
        and entry.session_uid is None
        and entry.artifact_uid is None
        for entry in entries
    ):
        return cat.iter_chunks()
    return [chunk for owner in owners for chunk in cat.owner_chunks(*owner)]


def read_project_embedding_status(
    catalog: ProjectCatalog, cfg: AppConfig
) -> dict[str, Any]:
    """Read a project's embedding watermark and pending delta count."""
    fp = cfg.embeddings.profile_fingerprint()
    raw_seq = catalog.get_meta(watermark_seq_key(fp, cfg))
    synced_seq = int(raw_seq) if raw_seq is not None else 0
    latest_seq = catalog.latest_changelog_seq()
    raw_meta = catalog.get_meta(watermark_meta_key(fp, cfg))
    meta: dict[str, Any] | None = None
    if raw_meta:
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(raw_meta)
            if isinstance(parsed, dict):
                meta = parsed

    if synced_seq > 0:
        pending_deltas = len(catalog.get_changes(since_seq=synced_seq))
    else:
        pending_deltas = catalog.stats()["chunk_count"]

    return {
        "enabled": cfg.embeddings.enabled,
        "provider": cfg.embeddings.provider,
        "model": cfg.embeddings.model,
        "profile_fingerprint": fp,
        "collection_name": cfg.qdrant_collection_name(),
        "synced_seq": synced_seq,
        "latest_changelog_seq": latest_seq,
        "pending_deltas": pending_deltas,
        "meta": meta,
    }


@dataclass(slots=True)
class EmbedProjectReport:
    """Per-project embedding sync outcome."""

    project_slug: str
    collection_name: str
    profile_fingerprint: str
    mode: str
    chunks_upserted: int = 0
    chunks_deleted: int = 0
    previous_seq: int = 0
    new_seq: int = 0
    vector_dimensions: int | None = None
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-serializable dict."""
        return {
            "project_slug": self.project_slug,
            "collection_name": self.collection_name,
            "profile_fingerprint": self.profile_fingerprint,
            "mode": self.mode,
            "chunks_upserted": self.chunks_upserted,
            "chunks_deleted": self.chunks_deleted,
            "previous_seq": self.previous_seq,
            "new_seq": self.new_seq,
            "vector_dimensions": self.vector_dimensions,
            "dry_run": self.dry_run,
        }


@dataclass(slots=True)
class EmbedReport:
    """Multi-project embedding sync outcome."""

    collection_name: str
    profile_fingerprint: str
    provider: str
    model: str
    dry_run: bool = False
    projects: list[EmbedProjectReport] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def total_upserted(self) -> int:
        """Return the total upserted chunk count."""
        return sum(p.chunks_upserted for p in self.projects)

    @property
    def total_deleted(self) -> int:
        """Return the total deleted chunk count."""
        return sum(p.chunks_deleted for p in self.projects)

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-serializable dict."""
        return {
            "collection_name": self.collection_name,
            "profile_fingerprint": self.profile_fingerprint,
            "provider": self.provider,
            "model": self.model,
            "dry_run": self.dry_run,
            "total_upserted": self.total_upserted,
            "total_deleted": self.total_deleted,
            "projects": [p.to_dict() for p in self.projects],
            "errors": list(self.errors),
        }


class EmbeddingSyncer:
    """Syncs per-project SQLite chunks & changelog deltas into Qdrant."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        embedder: EmbeddingProvider | None = None,
        vector_store: QdrantVectorStore | None = None,
    ) -> None:
        """Store config and optional injected clients."""
        self.cfg = cfg
        self._injected_embedder = embedder
        self._injected_store = vector_store

    def _acquire_clients(
        self,
    ) -> tuple[EmbeddingProvider, QdrantVectorStore, bool, bool]:
        emb = self._injected_embedder or create_embedder(
            self.cfg, for_query=False
        )
        store = self._injected_store or QdrantVectorStore(
            self.cfg.qdrant,
            self.cfg.qdrant_collection_name(),
            for_query=False,
        )
        return (
            emb,
            store,
            self._injected_embedder is None,
            self._injected_store is None,
        )

    def _embed_input_texts(
        self,
        chunks: list[Any],
        siblings: dict[
            tuple[str | None, str | None], list[tuple[str, int, str]]
        ],
    ) -> list[str]:
        if self.cfg.embeddings.chunking_strategy != STRATEGY_LATE_WINDOW:
            return [
                embed_text(
                    _chunk_field(c, "text"),
                    _chunk_field(c, "context_text") or "",
                )
                for c in chunks
            ]
        items = [
            LateChunkItem(
                owner=(
                    _chunk_field(c, "session_uid"),
                    _chunk_field(c, "artifact_uid"),
                ),
                chunk_id=str(_chunk_field(c, "chunk_id")),
                chunk_index=int(_chunk_field(c, "chunk_index") or 0),
                text=str(_chunk_field(c, "text")),
                context_text=str(_chunk_field(c, "context_text") or ""),
            )
            for c in chunks
        ]
        return late_window_inputs(
            items,
            siblings,
            self.cfg.embeddings.late_context_tokens,
            max_input_tokens=self.cfg.embeddings.max_input_tokens,
            document_prefix=self.cfg.embeddings.document_prefix,
        )

    def _embed_project_with_clients(
        self,
        slug: str,
        *,
        embedder: EmbeddingProvider | None,
        vector_store: QdrantVectorStore | None,
        rebuild: bool = False,
        dry_run: bool = False,
        collection_ready: bool = False,
    ) -> tuple[EmbedProjectReport, bool]:
        fp = self.cfg.embeddings.profile_fingerprint()
        collection = self.cfg.qdrant_collection_name()
        proj_dir = self.cfg.project_dir(slug)
        if not (proj_dir / "catalog.sqlite").is_file():
            return (
                EmbedProjectReport(
                    project_slug=slug,
                    collection_name=collection,
                    profile_fingerprint=fp,
                    mode="missing",
                    dry_run=dry_run,
                ),
                collection_ready,
            )

        seq_key = watermark_seq_key(fp, self.cfg)
        meta_key = watermark_meta_key(fp, self.cfg)
        batch_size = max(1, self.cfg.embeddings.batch_size)
        late_window = (
            self.cfg.embeddings.chunking_strategy == STRATEGY_LATE_WINDOW
        )

        with embed_lock(proj_dir), ProjectCatalog(proj_dir, slug) as cat:
            raw_seq = cat.get_meta(seq_key)
            since_seq = int(raw_seq) if raw_seq is not None else 0

            cat.con.execute("BEGIN")
            if rebuild or since_seq == 0:
                snapshot_seq = cat.latest_changelog_seq()
                live_chunks = cat.iter_chunks()
                cat.con.commit()
                if dry_run:
                    return (
                        EmbedProjectReport(
                            project_slug=slug,
                            collection_name=collection,
                            profile_fingerprint=fp,
                            mode="dry_run",
                            chunks_upserted=len(live_chunks),
                            previous_seq=since_seq,
                            new_seq=snapshot_seq,
                            dry_run=True,
                        ),
                        collection_ready,
                    )

                assert embedder is not None and vector_store is not None

                if rebuild or (
                    since_seq == 0 and cat.get_meta(f"qdrant_sync_seq:{fp}")
                ):
                    cat.set_meta(seq_key, "0")
                    vector_store.delete_project(slug)

                if not live_chunks:
                    cat.set_meta(seq_key, str(snapshot_seq))
                    return (
                        EmbedProjectReport(
                            project_slug=slug,
                            collection_name=collection,
                            profile_fingerprint=fp,
                            mode="rebuild" if rebuild else "noop",
                            previous_seq=since_seq,
                            new_seq=snapshot_seq,
                        ),
                        collection_ready,
                    )

                vec_dim: int | None = None
                total_upserted = 0
                siblings = _late_siblings(live_chunks) if late_window else {}
                for start in range(0, len(live_chunks), batch_size):
                    batch = live_chunks[start : start + batch_size]
                    vectors = embedder.embed_documents(
                        self._embed_input_texts(batch, siblings)
                    )
                    if not collection_ready:
                        vec_dim = len(vectors[0])
                        vector_store.ensure_collection(vec_dim)
                        collection_ready = True
                    elif vec_dim is None and vectors:
                        vec_dim = len(vectors[0])
                    total_upserted += vector_store.upsert_chunks(batch, vectors)

                cat.set_meta(seq_key, str(snapshot_seq))
                cat.set_meta(
                    meta_key,
                    json.dumps(
                        {
                            "collection_name": collection,
                            "provider": self.cfg.embeddings.provider,
                            "model": self.cfg.embeddings.model,
                            "dimensions": vec_dim,
                            "last_embedded_at": _utc_now(),
                            "embedded_chunk_count": len(live_chunks),
                        },
                        sort_keys=True,
                    ),
                )
                return (
                    EmbedProjectReport(
                        project_slug=slug,
                        collection_name=collection,
                        profile_fingerprint=fp,
                        mode="rebuild" if rebuild else "backfill",
                        chunks_upserted=total_upserted,
                        previous_seq=since_seq,
                        new_seq=snapshot_seq,
                        vector_dimensions=vec_dim,
                    ),
                    collection_ready,
                )

            entries = cat.get_changes(since_seq=since_seq)
            if not entries:
                return (
                    EmbedProjectReport(
                        project_slug=slug,
                        collection_name=collection,
                        profile_fingerprint=fp,
                        mode="noop",
                        previous_seq=since_seq,
                        new_seq=since_seq,
                        dry_run=dry_run,
                    ),
                    collection_ready,
                )

            deletes = [
                entry.chunk_id for entry in entries if entry.op == "delete"
            ]
            changed_chunks = [
                entry.chunk
                for entry in entries
                if entry.op == "upsert" and entry.chunk is not None
            ]
            upserts = changed_chunks
            siblings = {}
            if late_window:
                sibling_chunks = _changed_owner_chunks(cat, entries)
                siblings = _late_siblings(sibling_chunks)
                affected_ids = {chunk.chunk_id for chunk in sibling_chunks}
                upserts = [
                    *sibling_chunks,
                    *(
                        chunk
                        for chunk in changed_chunks
                        if chunk["chunk_id"] not in affected_ids
                    ),
                ]
            live_count = int(
                cat.con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            )
            cat.con.commit()
            last_seq = entries[-1].seq

            if dry_run:
                return (
                    EmbedProjectReport(
                        project_slug=slug,
                        collection_name=collection,
                        profile_fingerprint=fp,
                        mode="dry_run",
                        chunks_upserted=len(upserts),
                        chunks_deleted=len(deletes),
                        previous_seq=since_seq,
                        new_seq=last_seq,
                        dry_run=True,
                    ),
                    collection_ready,
                )

            assert embedder is not None and vector_store is not None
            total_upserted = 0
            vec_dim = None

            for start in range(0, len(upserts), batch_size):
                batch = upserts[start : start + batch_size]
                vectors = embedder.embed_documents(
                    self._embed_input_texts(batch, siblings)
                )
                if not collection_ready:
                    vec_dim = len(vectors[0])
                    vector_store.ensure_collection(vec_dim)
                    collection_ready = True
                elif vec_dim is None and vectors:
                    vec_dim = len(vectors[0])
                total_upserted += vector_store.upsert_chunks(batch, vectors)

            total_deleted = (
                vector_store.delete_chunk_ids(deletes) if deletes else 0
            )
            cat.set_meta(seq_key, str(last_seq))

            cat.set_meta(
                meta_key,
                json.dumps(
                    {
                        "collection_name": collection,
                        "provider": self.cfg.embeddings.provider,
                        "model": self.cfg.embeddings.model,
                        "dimensions": vec_dim,
                        "last_embedded_at": _utc_now(),
                        "embedded_chunk_count": live_count,
                    },
                    sort_keys=True,
                ),
            )
            return (
                EmbedProjectReport(
                    project_slug=slug,
                    collection_name=collection,
                    profile_fingerprint=fp,
                    mode="incremental",
                    chunks_upserted=total_upserted,
                    chunks_deleted=total_deleted,
                    previous_seq=since_seq,
                    new_seq=last_seq,
                    vector_dimensions=vec_dim,
                ),
                collection_ready,
            )

    def embed_project(
        self,
        slug: str,
        *,
        rebuild: bool = False,
        dry_run: bool = False,
    ) -> EmbedProjectReport:
        """Embed one project incrementally (or full backfill / rebuild)."""
        if dry_run:
            report, _ = self._embed_project_with_clients(
                slug,
                embedder=None,
                vector_store=None,
                rebuild=rebuild,
                dry_run=True,
            )
            return report

        emb, store, owns_emb, owns_store = self._acquire_clients()
        try:
            report, _ = self._embed_project_with_clients(
                slug,
                embedder=emb,
                vector_store=store,
                rebuild=rebuild,
                dry_run=False,
            )
            return report
        finally:
            if owns_emb:
                emb.close()
            if owns_store:
                store.close()

    def embed_all(
        self,
        *,
        target_project: str | None = None,
        rebuild: bool = False,
        dry_run: bool = False,
    ) -> EmbedReport:
        """Embed a target project or every registered project."""
        with RegistryStore(self.cfg.store_dir) as registry:
            if target_project:
                resolver = ProjectResolver(
                    explicit_mappings=self.cfg.projects,
                    existing_slugs_by_root=registry.existing_slugs_by_root(),
                )
                slugs = [
                    resolver.resolve_slug_or_path(target_project).project_slug
                ]
            else:
                slugs = [p["project_slug"] for p in registry.list_projects()]

        report = EmbedReport(
            collection_name=self.cfg.qdrant_collection_name(),
            profile_fingerprint=self.cfg.embeddings.profile_fingerprint(),
            provider=self.cfg.embeddings.provider,
            model=self.cfg.embeddings.model,
            dry_run=dry_run,
        )
        if not slugs:
            return report

        if dry_run:
            for slug in slugs:
                proj_rep, _ = self._embed_project_with_clients(
                    slug,
                    embedder=None,
                    vector_store=None,
                    rebuild=rebuild,
                    dry_run=True,
                )
                report.projects.append(proj_rep)
            return report

        emb, store, owns_emb, owns_store = self._acquire_clients()
        collection_ready = False
        try:
            for slug in slugs:
                proj_rep, collection_ready = self._embed_project_with_clients(
                    slug,
                    embedder=emb,
                    vector_store=store,
                    rebuild=rebuild,
                    dry_run=False,
                    collection_ready=collection_ready,
                )
                report.projects.append(proj_rep)
        finally:
            if owns_emb:
                emb.close()
            if owns_store:
                store.close()

        return report

    def status(self, *, target_project: str | None = None) -> dict[str, Any]:
        """Report Qdrant health and per-project embed lag.

        Include the local llama-server status when configured.
        """
        with RegistryStore(self.cfg.store_dir) as registry:
            if target_project:
                resolver = ProjectResolver(
                    explicit_mappings=self.cfg.projects,
                    existing_slugs_by_root=registry.existing_slugs_by_root(),
                )
                slugs = [
                    resolver.resolve_slug_or_path(target_project).project_slug
                ]
            else:
                slugs = [p["project_slug"] for p in registry.list_projects()]

        store = self._injected_store or QdrantVectorStore(
            self.cfg.qdrant,
            self.cfg.qdrant_collection_name(),
            for_query=True,
        )
        try:
            qdrant_health = store.health_check()
        finally:
            if self._injected_store is None:
                store.close()

        llama_status: dict[str, Any] | None = None
        if self.cfg.embeddings.provider == "llama_cpp":
            mgr = LlamaCppServerManager(
                self.cfg.embeddings.llama_cpp, self.cfg.runtime_dir()
            )
            llama_status = mgr.status()

        project_statuses: list[dict[str, Any]] = []
        for slug in slugs:
            proj_dir = self.cfg.project_dir(slug)
            if not (proj_dir / "catalog.sqlite").is_file():
                continue
            with ProjectCatalog(proj_dir, slug) as cat:
                st = read_project_embedding_status(cat, self.cfg)
                st["project_slug"] = slug
                project_statuses.append(st)

        return {
            "enabled": self.cfg.embeddings.enabled,
            "auto_embed_on_sync": self.cfg.embeddings.auto_embed_on_sync,
            "provider": self.cfg.embeddings.provider,
            "model": self.cfg.embeddings.model,
            "profile_fingerprint": self.cfg.embeddings.profile_fingerprint(),
            "collection_name": self.cfg.qdrant_collection_name(),
            "qdrant": qdrant_health,
            "llama_cpp": llama_status,
            "projects": project_statuses,
        }
