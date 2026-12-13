"""Tests for project-first identity resolution, Git worktree unification, and XDG defaults."""

from __future__ import annotations

from pathlib import Path

import pytest

from session_rag.config import (
    ProjectMappingConfig,
    default_config_path,
    default_store_dir,
)
from session_rag.project_resolver import GLOBAL_SLUG, ProjectResolver


def test_xdg_default_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_cfg"))
    assert default_store_dir() == tmp_path / "xdg_data" / "session-rag"
    assert (
        default_config_path()
        == tmp_path / "xdg_cfg" / "session-rag" / "config.toml"
    )

    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    assert (
        default_store_dir() == Path.home() / ".local" / "share" / "session-rag"
    )
    assert (
        default_config_path()
        == Path.home() / ".config" / "session-rag" / "config.toml"
    )


def test_unifies_repo_worktree_and_subdir(synthetic_env) -> None:
    resolver = ProjectResolver()

    p_root = resolver.resolve(str(synthetic_env.alpha_repo))
    p_wt = resolver.resolve(f"file://{synthetic_env.alpha_worktree}")
    p_sub = resolver.resolve(str(synthetic_env.alpha_subdir))

    assert p_root.project_slug == p_wt.project_slug == p_sub.project_slug
    assert p_root.project_slug == "acme-alpha-app"
    assert p_wt.project_root == str(synthetic_env.alpha_repo.resolve())
    assert p_wt.worktree == str(synthetic_env.alpha_worktree.resolve())
    assert p_sub.raw_workspace_path == str(synthetic_env.alpha_subdir)


def test_deleted_worktree_collapses_to_main_repo(synthetic_env) -> None:
    resolver = ProjectResolver()
    deleted_wt = f"{synthetic_env.alpha_repo}/.worktrees/old-deleted-branch"
    info = resolver.resolve(deleted_wt)
    assert info.project_root == str(synthetic_env.alpha_repo.resolve())
    assert info.project_slug == "acme-alpha-app"
    assert info.worktree == deleted_wt


def test_explicit_mapping_aliases_and_globs(synthetic_env) -> None:
    mapping = ProjectMappingConfig(
        slug="alpha",
        root=str(synthetic_env.alpha_repo),
        name="Alpha Canonical",
        aliases=["/legacy/ChatGPT/Alpha"],
        globs=["/tmp/alpha-push-*"],
    )
    resolver = ProjectResolver(explicit_mappings=[mapping])

    assert resolver.resolve("/legacy/ChatGPT/Alpha/sub").project_slug == "alpha"
    assert resolver.resolve("/tmp/alpha-push-7e66bb6").project_slug == "alpha"
    assert (
        resolver.resolve(str(synthetic_env.alpha_subdir)).project_slug
        == "alpha"
    )


def test_home_and_empty_route_to_global() -> None:
    resolver = ProjectResolver()
    assert resolver.resolve(None).project_slug == GLOBAL_SLUG
    assert resolver.resolve("").project_slug == GLOBAL_SLUG
    assert resolver.resolve(str(Path.home())).project_slug == GLOBAL_SLUG
    assert resolver.resolve(str(Path.home())).is_global is True


def test_slug_collision_disambiguation(tmp_path: Path) -> None:
    p1 = tmp_path / "org1" / "service"
    p2 = tmp_path / "org2" / "service"
    p1.mkdir(parents=True)
    p2.mkdir(parents=True)

    resolver = ProjectResolver()
    r1 = resolver.resolve(str(p1))
    r2 = resolver.resolve(str(p2))
    assert r1.project_slug != r2.project_slug
    assert r1.project_slug == "org1-service"
    assert r2.project_slug == "org2-service"
