"""Tests for composable filtered historical views across all retrieval paths."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from session_rag.cli import main as cli_main
from session_rag.config import AppConfig
from session_rag.mcp_server import create_mcp_server
from session_rag.models import (
    ArtifactRecord,
    ChunkRecord,
    SearchFilters,
    SessionRecord,
    TurnRecord,
)
from session_rag.retriever import HybridRetriever, ProjectReader
from session_rag.store import ProjectCatalog

SLUG = "eval-views"


def _chunk(
    chunk_id: str,
    text: str,
    session_uid: str | None,
    branch: str | None,
    model: str | None,
    profile: str,
    record_kind: str,
    turn_start: int | None,
    turn_end: int | None,
    tools: list[str],
    agent_role: str | None = None,
    session_id: str | None = None,
    artifact_uid: str | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        session_uid=session_uid,
        artifact_uid=artifact_uid,
        project_slug=SLUG,
        project_root="",
        project_name=SLUG,
        raw_workspace_path=None,
        worktree=None,
        text=text,
        content_hash=f"h-{chunk_id}",
        token_count=len(text.split()),
        char_count=len(text),
        chunk_index=0,
        total_chunks=1,
        record_kind=record_kind,
        harness="muse",
        profile=profile,
        session_id=session_id,
        parent_session_id=None,
        is_subagent=record_kind == "subagent_transcript",
        agent_role=agent_role,
        title="T",
        git_branch=branch,
        model=model,
        source_path="eval://views",
        artifact_name=None,
        turn_start=turn_start,
        turn_end=turn_end,
        timestamp_start=None,
        timestamp_end=None,
        has_thinking=False,
        has_tool_calls=bool(tools),
        tool_names=tools,
        redaction_count=0,
        collected_at="2026-01-01T00:00:00Z",
    )


def _session(
    uid: str,
    sid: str,
    branch: str | None,
    model: str | None,
    profile: str,
    texts: list[str],
    record_kind: str = "transcript",
    agent_role: str | None = None,
) -> tuple[SessionRecord, list[ChunkRecord]]:
    session = SessionRecord(
        session_uid=uid,
        harness="muse",
        profile=profile,
        session_id=sid,
        record_kind=record_kind,
        source_path="eval://views",
        project_slug=SLUG,
        is_subagent=record_kind == "subagent_transcript",
        agent_role=agent_role,
        title=f"quokka session {sid}",
        git_branch=branch,
        model=model,
        turns=[
            TurnRecord(
                turn_index=i,
                role="user" if i % 2 == 0 else "assistant",
                text=text,
            )
            for i, text in enumerate(texts)
        ],
    )
    per_turn_tools = [[], ["edit_file"] if sid == "va" else ["exec"]]
    chunks = [
        _chunk(
            f"{sid}-c{i}",
            text,
            uid,
            branch,
            model,
            profile,
            record_kind,
            i,
            i,
            per_turn_tools[i] if i < len(per_turn_tools) else [],
            agent_role,
            sid,
        )
        for i, text in enumerate(texts)
    ]
    return session, chunks


def _seed_views(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(store_dir=tmp_path / "store")
    va, va_chunks = _session(
        "muse:default:va",
        "va",
        "main",
        "m1",
        "default",
        ["quokka widget alpha", "quokka widget beta"],
    )
    vb, vb_chunks = _session(
        "muse:work:vb",
        "vb",
        "dev",
        "m2",
        "work",
        ["quokka widget gamma", "quokka widget delta"],
    )
    vc, vc_chunks = _session(
        "muse:default:vc",
        "vc",
        "main",
        "m1",
        "default",
        ["quokka widget epsilon"],
        record_kind="subagent_transcript",
        agent_role="researcher",
    )
    artifact = ArtifactRecord(
        artifact_uid="muse:default:artifact:views:notes.md",
        harness="muse",
        profile="default",
        record_kind="artifact",
        source_path="eval://views",
        artifact_name="notes.md",
        project_slug=SLUG,
        content="quokka widget zeta",
    )
    art_chunk = _chunk(
        "vz-c0",
        "quokka widget zeta",
        None,
        None,
        None,
        "default",
        "artifact",
        None,
        None,
        [],
        artifact_uid=artifact.artifact_uid,
    )
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(va, va_chunks)
        catalog.upsert_session(vb, vb_chunks)
        catalog.upsert_session(vc, vc_chunks)
        catalog.upsert_artifact(artifact, [art_chunk])
    return cfg


def _ids(cfg: AppConfig, filters: SearchFilters, **kwargs: Any) -> set[str]:
    hits = HybridRetriever(cfg).search(
        SLUG, "quokka widget", filters, limit=10, **kwargs
    )
    return {h.chunk_id for h in hits}


def test_branch_model_profile_filters(tmp_path: Path) -> None:
    cfg = _seed_views(tmp_path)
    assert _ids(cfg, SearchFilters(branches=["main"])) == {"va-c0", "va-c1"}
    assert _ids(cfg, SearchFilters(models=["m2"])) == {"vb-c0", "vb-c1"}
    assert _ids(cfg, SearchFilters(profiles=["work"])) == {"vb-c0", "vb-c1"}


def test_agent_role_and_roles_filters(tmp_path: Path) -> None:
    cfg = _seed_views(tmp_path)
    got = _ids(
        cfg, SearchFilters(agent_roles=["researcher"], include_subagents=True)
    )
    assert got == {"vc-c0"}
    assert _ids(cfg, SearchFilters(roles=["assistant"])) == {"va-c1", "vb-c1"}
    assert _ids(cfg, SearchFilters(roles=["user"])) == {"va-c0", "vb-c0"}


def test_tools_and_has_tools_filters(tmp_path: Path) -> None:
    cfg = _seed_views(tmp_path)
    assert _ids(cfg, SearchFilters(tools=["edit_file"])) == {"va-c1"}
    assert _ids(cfg, SearchFilters(has_tools=True)) == {"va-c1", "vb-c1"}
    assert _ids(cfg, SearchFilters(has_tools=False)) == {
        "va-c0",
        "vb-c0",
        "vz-c0",
    }


def test_exclude_sessions_by_uid_and_id(tmp_path: Path) -> None:
    cfg = _seed_views(tmp_path)
    assert _ids(cfg, SearchFilters()) == {
        "va-c0",
        "va-c1",
        "vb-c0",
        "vb-c1",
        "vz-c0",
    }
    no_va = _ids(cfg, SearchFilters(exclude_sessions=["muse:default:va"]))
    assert no_va == {"vb-c0", "vb-c1", "vz-c0"}
    no_vb = _ids(cfg, SearchFilters(exclude_sessions=["vb"]))
    assert no_vb == {"va-c0", "va-c1", "vz-c0"}


def test_view_filters_compose(tmp_path: Path) -> None:
    cfg = _seed_views(tmp_path)
    assert _ids(cfg, SearchFilters(branches=["main"], has_tools=True)) == {
        "va-c1"
    }
    assert _ids(cfg, SearchFilters(models=["m2"], roles=["user"])) == {"vb-c0"}


def test_session_level_applies_view_exists(tmp_path: Path) -> None:
    cfg = _seed_views(tmp_path)
    hits = HybridRetriever(cfg).search(
        SLUG,
        "quokka",
        SearchFilters(branches=["dev"]),
        limit=10,
        mode="fts5",
        level="session",
    )
    assert [h.session_uid for h in hits] == ["muse:work:vb"]


def test_passage_level_applies_view_filters(tmp_path: Path) -> None:
    cfg = _seed_views(tmp_path)
    assert _ids(
        cfg, SearchFilters(models=["m1"]), mode="fts5", level="passage"
    ) == {
        "va-c0",
        "va-c1",
    }


def test_external_results_enforced_against_catalog(
    tmp_path: Path, monkeypatch
) -> None:
    import subprocess

    cfg = _seed_views(tmp_path)
    cfg.retriever.external_command = "external-search"
    payload = json.dumps(
        [
            {"chunk_id": "va-c0", "score": 0.9},
            {"chunk_id": "vb-c0", "score": 0.8},
            {"chunk_id": "ghost", "score": 0.7},
        ]
    )

    class _Proc:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **kwargs) -> Any:
        proc = _Proc()
        proc.stdout = payload
        return proc

    monkeypatch.setattr(subprocess, "run", fake_run)
    hits = HybridRetriever(cfg).search(
        SLUG, "quokka", SearchFilters(branches=["dev"]), limit=5, mode="vector"
    )
    assert [h.chunk_id for h in hits] == ["vb-c0"]
    assert hits[0].source == "external"


def test_external_hint_payload_carries_view_filters(
    tmp_path: Path, monkeypatch
) -> None:
    import subprocess

    cfg = _seed_views(tmp_path)
    cfg.retriever.external_command = "external-search"
    seen: dict[str, Any] = {}

    class _Proc:
        returncode = 0
        stdout = "[]"
        stderr = ""

    def fake_run(cmd, **kwargs) -> Any:
        seen["payload"] = json.loads(kwargs["input"])
        return _Proc()

    monkeypatch.setattr(subprocess, "run", fake_run)
    HybridRetriever(cfg)._query_external(
        SLUG, "quokka", SearchFilters(branches=["dev"], has_tools=True), limit=4
    )
    assert seen["payload"]["filters"]["branches"] == ["dev"]
    assert seen["payload"]["filters"]["has_tools"] is True


def test_filter_helpers() -> None:
    assert SearchFilters().has_view_filters() is False
    assert SearchFilters(branches=["x"]).has_view_filters() is True
    assert SearchFilters(has_tools=False).has_view_filters() is True
    assert SearchFilters().needs_filter_pool() is False
    assert SearchFilters(harnesses=["muse"]).needs_filter_pool() is True
    assert SearchFilters(roles=["user"]).needs_filter_pool() is True


def test_list_sessions_branch_filter(tmp_path: Path) -> None:
    cfg = _seed_views(tmp_path)
    _, sessions = ProjectReader(cfg).list_sessions(SLUG, branches=["dev"])
    assert [s["session_uid"] for s in sessions] == ["muse:work:vb"]


def test_mcp_search_view_params(tmp_path: Path) -> None:
    cfg = _seed_views(tmp_path)
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> dict[str, Any]:
        result = await server.call_tool(
            "search_project_history",
            {
                "query": "quokka widget",
                "project_path": SLUG,
                "branches": ["dev"],
                "limit": 10,
            },
        )
        structured = getattr(result, "structured_content", None)
        if isinstance(structured, dict) and structured:
            return structured
        return json.loads(result.content[0].text)

    data = asyncio.run(_run())["data"]
    assert {h["chunk_id"] for h in data["hits"]} == {"vb-c0", "vb-c1"}


def test_cli_query_branch_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _seed_views(tmp_path)
    rc = cli_main(
        [
            "--store-dir",
            str(cfg.store_dir),
            "query",
            "quokka widget",
            "--project",
            SLUG,
            "--format",
            "json",
            "--branch",
            "dev",
            "--limit",
            "10",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert {h["chunk_id"] for h in out["hits"]} == {"vb-c0", "vb-c1"}
