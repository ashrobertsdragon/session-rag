"""Tests for project purge and rebuild."""

from __future__ import annotations

import io
import json
import sys
from typing import Any

import pytest

from session_rag.cli import main as cli_main
from session_rag.pipeline import SyncPipeline
from session_rag.purge import PurgeError, purge_project
from session_rag.store import ProjectCatalog, RegistryStore
from session_rag.vector_store import VectorStoreError

ALPHA = "acme-alpha-app"


def _sync_alpha(env) -> None:
    SyncPipeline(env.cfg).sync(ALPHA, use_agf=False, export_formats=())


def _catalog_stats(cfg, slug: str) -> dict[str, Any]:
    with ProjectCatalog(cfg.project_dir(slug), slug, read_only=True) as catalog:
        return catalog.stats()


class _FakeVectorStore:
    """Record delete_project calls with a context manager protocol."""

    def __init__(self) -> None:
        self.deleted: list[str] = []

    def __enter__(self) -> _FakeVectorStore:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def delete_project(self, project_slug: str) -> None:
        self.deleted.append(project_slug)


def test_purge_project_removes_store_and_registry_rows(synthetic_env) -> None:
    env = synthetic_env
    _sync_alpha(env)
    proj_dir = env.cfg.project_dir(ALPHA)
    assert (proj_dir / "catalog.sqlite").is_file()
    with RegistryStore(env.cfg.store_dir, read_only=True) as registry:
        assert registry.get_project(ALPHA) is not None

    report = purge_project(env.cfg, ALPHA)

    assert report["project_slug"] == ALPHA
    assert report["files_removed"] > 0
    assert report["registry_rows_removed"]["projects"] == 1
    assert report["vectors"] == "skipped"
    assert not proj_dir.exists()
    with RegistryStore(env.cfg.store_dir, read_only=True) as registry:
        assert registry.get_project(ALPHA) is None
        remaining = registry.con.execute(
            "SELECT count(*) FROM source_files WHERE project_slug = ?",
            (ALPHA,),
        ).fetchone()[0]
        assert remaining == 0


def test_purge_unknown_project_raises(synthetic_env) -> None:
    with pytest.raises(PurgeError, match="Unknown project"):
        purge_project(synthetic_env.cfg, "no-such-slug")


def test_purge_refuses_path_traversal(synthetic_env) -> None:
    with pytest.raises(PurgeError, match="outside the store"):
        purge_project(synthetic_env.cfg, "..")


def test_purge_include_vectors_deletes_points(synthetic_env) -> None:
    env = synthetic_env
    _sync_alpha(env)
    fake = _FakeVectorStore()
    report = purge_project(
        env.cfg, ALPHA, include_vectors=True, vector_store_factory=lambda: fake
    )
    assert report["vectors"] == "removed"
    assert fake.deleted == [ALPHA]


def test_purge_vector_failure_reports_after_local_purge(synthetic_env) -> None:
    env = synthetic_env
    _sync_alpha(env)

    class _FailingStore(_FakeVectorStore):
        def delete_project(self, project_slug: str) -> None:
            raise VectorStoreError("qdrant unreachable")

    with pytest.raises(PurgeError, match="vector cleanup failed"):
        purge_project(
            env.cfg,
            ALPHA,
            include_vectors=True,
            vector_store_factory=_FailingStore,
        )
    assert not env.cfg.project_dir(ALPHA).exists()


def test_purge_then_sync_rebuilds_identical_store(synthetic_env) -> None:
    env = synthetic_env
    first = SyncPipeline(env.cfg).sync(
        ALPHA, use_agf=False, export_formats=("jsonl", "parquet")
    )
    before = _catalog_stats(env.cfg, ALPHA)
    assert before["session_count"] > 0

    purge_project(env.cfg, ALPHA)
    assert not env.cfg.project_dir(ALPHA).exists()

    second = SyncPipeline(env.cfg).sync(
        ALPHA, use_agf=False, export_formats=("jsonl", "parquet")
    )
    after = _catalog_stats(env.cfg, ALPHA)
    assert second.sessions_upserted == first.sessions_upserted
    assert after["session_count"] == before["session_count"]
    assert after["chunk_count"] == before["chunk_count"]
    assert (env.cfg.project_dir(ALPHA) / "exports" / "chunks.jsonl").is_file()


def test_cli_purge_confirmation_flow(
    synthetic_env, monkeypatch, capsys
) -> None:
    env = synthetic_env
    _sync_alpha(env)
    monkeypatch.setattr("session_rag.cli.load_config", lambda **kwargs: env.cfg)

    monkeypatch.setattr(sys, "stdin", io.StringIO("no\n"))
    assert cli_main(["purge", "--project", ALPHA]) == 1
    assert env.cfg.project_dir(ALPHA).exists()

    monkeypatch.setattr(sys, "stdin", io.StringIO("yes\n"))
    assert cli_main(["purge", "--project", ALPHA]) == 0
    assert not env.cfg.project_dir(ALPHA).exists()
    assert "Purged acme-alpha-app" in capsys.readouterr().out


def test_cli_purge_yes_and_all_json(synthetic_env, monkeypatch, capsys) -> None:
    env = synthetic_env
    SyncPipeline(env.cfg).sync(use_agf=False, export_formats=())
    monkeypatch.setattr("session_rag.cli.load_config", lambda **kwargs: env.cfg)
    assert cli_main(["purge", "--all", "--yes", "--json"]) == 0
    reports = json.loads(capsys.readouterr().out)
    assert set(reports) >= {ALPHA}
    with RegistryStore(env.cfg.store_dir, read_only=True) as registry:
        assert registry.list_projects() == []


def test_cli_purge_unknown_project_errors(
    synthetic_env, monkeypatch, capsys
) -> None:
    env = synthetic_env
    monkeypatch.setattr("session_rag.cli.load_config", lambda **kwargs: env.cfg)
    assert cli_main(["purge", "--project", "no-such-slug", "--yes"]) == 1
    assert "Unknown project" in capsys.readouterr().err
