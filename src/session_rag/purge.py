"""Delete per-project stores, registry rows, and vectors for a clean rebuild."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from session_rag.config import AppConfig
from session_rag.store import RegistryStore, project_lock
from session_rag.vector_store import QdrantVectorStore, VectorStoreError


class PurgeError(RuntimeError):
    """Raised when a purge target is unknown or vector cleanup fails."""


def _contained_project_dir(cfg: AppConfig, slug: str) -> Path:
    """Return the project dir, refusing path traversal outside the store."""
    proj_dir = cfg.project_dir(slug)
    root = cfg.projects_dir.resolve()
    if not proj_dir.resolve().is_relative_to(root):
        raise PurgeError(f"Refusing to purge outside the store: {slug!r}")
    return proj_dir


def purge_project(
    cfg: AppConfig,
    slug: str,
    *,
    include_vectors: bool = False,
    vector_store_factory: Callable[[], QdrantVectorStore] | None = None,
) -> dict[str, Any]:
    """Delete one project's store, registry rows, and optionally its vectors.

    Returns a report with removed file counts, registry row counts, and
    the vector cleanup outcome. Raises PurgeError when the slug has
    neither a registry entry nor a project directory.
    """
    proj_dir = _contained_project_dir(cfg, slug)
    with RegistryStore(cfg.store_dir) as registry:
        registered = registry.get_project(slug) is not None
        if not registered and not proj_dir.is_dir():
            raise PurgeError(f"Unknown project: {slug!r}")
        with project_lock(proj_dir):
            files_removed = 0
            if proj_dir.is_dir():
                files_removed = sum(
                    1 for p in proj_dir.rglob("*") if p.is_file()
                )
                shutil.rmtree(proj_dir)
            registry_rows = registry.delete_project(slug)

    vectors = "skipped"
    if include_vectors:
        factory = vector_store_factory or (
            lambda: QdrantVectorStore(cfg.qdrant, cfg.qdrant_collection_name())
        )
        try:
            with factory() as store:
                store.delete_project(slug)
        except VectorStoreError as exc:
            raise PurgeError(
                f"Purged local data for {slug!r} but vector cleanup "
                f"failed: {exc}"
            ) from exc
        vectors = "removed"

    return {
        "project_slug": slug,
        "project_dir": str(proj_dir),
        "files_removed": files_removed,
        "registry_rows_removed": registry_rows,
        "vectors": vectors,
    }
