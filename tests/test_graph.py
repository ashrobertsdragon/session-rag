"""Tests for the deterministic activity graph: edges, rebuild, traversal, stats."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from session_rag.config import AppConfig
from session_rag.graph import build_artifact_edges, build_session_edges, edge_id
from session_rag.models import ArtifactRecord, SessionRecord
from session_rag.store import SCHEMA_VERSION, ProjectCatalog


def _session(uid: str, session_id: str, **overrides: object) -> SessionRecord:
    params: dict[str, object] = {
        "session_uid": uid,
        "harness": "muse",
        "profile": "default",
        "session_id": session_id,
        "record_kind": "transcript",
        "source_path": "eval://graph",
        "project_slug": "eval-graph",
    }
    params.update(overrides)
    return SessionRecord(**params)  # type: ignore[arg-type]


def _artifact(uid: str, **overrides: object) -> ArtifactRecord:
    params: dict[str, object] = {
        "artifact_uid": uid,
        "harness": "muse",
        "profile": "default",
        "record_kind": "artifact",
        "source_path": "eval://graph",
        "artifact_name": "notes.md",
        "project_slug": "eval-graph",
        "content": "hello",
    }
    params.update(overrides)
    return ArtifactRecord(**params)  # type: ignore[arg-type]


def _resolver(existing: set[str]) -> Callable[[str, str, str], str | None]:
    def resolve(harness: str, profile: str, session_id: str) -> str | None:
        uid = f"{harness}:{profile}:{session_id}"
        return uid if uid in existing else None

    return resolve


def test_edge_id_is_deterministic() -> None:
    first = edge_id("session", "a", "on_branch", "branch", "main")
    second = edge_id("session", "a", "on_branch", "branch", "main")
    other = edge_id("session", "a", "on_branch", "branch", "dev")
    assert first == second
    assert first != other


def test_build_session_edges_branch_and_subagent() -> None:
    child = _session(
        "muse:default:child",
        "child",
        is_subagent=True,
        parent_session_id="parent",
        git_branch="feat",
    )
    edges = build_session_edges(child, _resolver({"muse:default:parent"}))
    triples = {(e.source_id, e.relation, e.target_id) for e in edges}
    assert triples == {
        ("muse:default:child", "on_branch", "feat"),
        ("muse:default:parent", "spawned_subagent", "muse:default:child"),
    }


def test_build_session_edges_skips_dangling_parent() -> None:
    child = _session(
        "muse:default:orphan",
        "orphan",
        is_subagent=True,
        parent_session_id="ghost",
    )
    assert build_session_edges(child, _resolver(set())) == []
    plain = _session("muse:default:solo", "solo", parent_session_id="parent")
    assert build_session_edges(plain, _resolver({"muse:default:parent"})) == []


def test_build_artifact_edges_resolves_session() -> None:
    artifact = _artifact("muse:default:artifact:a1:notes.md", session_id="s1")
    edges = build_artifact_edges(artifact, _resolver({"muse:default:s1"}))
    assert [(e.source_id, e.relation, e.target_id) for e in edges] == [
        (
            "muse:default:artifact:a1:notes.md",
            "produced_during",
            "muse:default:s1",
        )
    ]
    assert build_artifact_edges(artifact, _resolver(set())) == []
    assert (
        build_artifact_edges(_artifact("u2"), _resolver({"muse:default:s1"}))
        == []
    )


def _catalog(tmp_path: Path) -> tuple[AppConfig, ProjectCatalog]:
    cfg = AppConfig(store_dir=tmp_path / "store")
    return cfg, ProjectCatalog(cfg.project_dir("eval-graph"), "eval-graph")


def test_upsert_builds_graph_edges(tmp_path: Path) -> None:
    _, catalog = _catalog(tmp_path)
    with catalog:
        assert catalog.get_meta("schema_version") == SCHEMA_VERSION
        catalog.upsert_session(
            _session("muse:default:p1", "p1", git_branch="main"), []
        )
        catalog.upsert_session(
            _session(
                "muse:default:c1",
                "c1",
                is_subagent=True,
                parent_session_id="p1",
                git_branch="main",
            ),
            [],
        )
        catalog.upsert_artifact(
            _artifact("muse:default:artifact:x:notes.md", session_id="p1"), []
        )
        out = catalog.graph_neighbors(
            "session", "muse:default:p1", direction="out"
        )
        assert {(e.relation, e.target_id) for e in out} == {
            ("on_branch", "main"),
            ("spawned_subagent", "muse:default:c1"),
        }
        inbound = catalog.graph_neighbors(
            "session", "muse:default:p1", direction="in"
        )
        assert [(e.source_id, e.relation) for e in inbound] == [
            ("muse:default:artifact:x:notes.md", "produced_during")
        ]
        branch = catalog.graph_neighbors("branch", "main", direction="in")
        assert sorted(e.source_id for e in branch) == [
            "muse:default:c1",
            "muse:default:p1",
        ]
        assert catalog.stats()["graph_edge_count"] == 4


def test_upsert_order_does_not_matter(tmp_path: Path) -> None:
    _, catalog = _catalog(tmp_path)
    with catalog:
        catalog.upsert_session(
            _session(
                "muse:default:c9",
                "c9",
                is_subagent=True,
                parent_session_id="p9",
            ),
            [],
        )
        catalog.upsert_artifact(_artifact("u9", session_id="p9"), [])
        assert catalog.graph_neighbors("session", "muse:default:c9") == []
        catalog.upsert_session(_session("muse:default:p9", "p9"), [])
        assert {
            (e.relation, e.target_id)
            for e in catalog.graph_neighbors(
                "session", "muse:default:p9", direction="out"
            )
        } == {("spawned_subagent", "muse:default:c9")}
        assert [
            (e.source_id, e.relation)
            for e in catalog.graph_neighbors(
                "session", "muse:default:p9", direction="in"
            )
        ] == [("u9", "produced_during")]


def test_rebuild_is_idempotent_and_refreshes_branch(tmp_path: Path) -> None:
    _, catalog = _catalog(tmp_path)
    with catalog:
        session = _session("muse:default:r1", "r1", git_branch="old")
        catalog.upsert_session(session, [])
        catalog.upsert_session(session, [])
        assert catalog.stats()["graph_edge_count"] == 1
        catalog.upsert_session(
            _session("muse:default:r1", "r1", git_branch="new"), []
        )
        out = catalog.graph_neighbors(
            "session", "muse:default:r1", direction="out"
        )
        assert [(e.relation, e.target_id) for e in out] == [
            ("on_branch", "new")
        ]
        assert catalog.graph_neighbors("branch", "old") == []


def test_neighbors_validates_inputs_and_filters_relations(
    tmp_path: Path,
) -> None:
    _, catalog = _catalog(tmp_path)
    with catalog:
        catalog.upsert_session(
            _session("muse:default:v1", "v1", git_branch="main"), []
        )
        filtered = catalog.graph_neighbors(
            "session", "muse:default:v1", relations=["on_branch"]
        )
        assert [e.relation for e in filtered] == ["on_branch"]
        assert (
            catalog.graph_neighbors(
                "session", "muse:default:v1", relations=["spawned_subagent"]
            )
            == []
        )
        with pytest.raises(ValueError, match="node type"):
            catalog.graph_neighbors("commit", "abc")
        with pytest.raises(ValueError, match="direction"):
            catalog.graph_neighbors(
                "session", "muse:default:v1", direction="sideways"
            )
        with pytest.raises(ValueError, match="relation"):
            catalog.graph_neighbors(
                "session", "muse:default:v1", relations=["mentions"]
            )
