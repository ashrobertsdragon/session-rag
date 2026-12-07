"""Tests for timestamp parsing, 0-indexed turn chunking, subagent filtering, and MCP tools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from session_rag.chunking import chunk_session, extract_body_snippet, strip_chunk_header
from session_rag.config import ChunkingConfig, CollectionConfig, ContentConfig, McpConfig
from session_rag.mcp_server import create_mcp_server
from session_rag.models import SearchFilters, SessionRecord, TurnRecord
from session_rag.parsers import parse_timestamp
from session_rag.parsers.codex import parse_codex_memory
from session_rag.parsers.muse import DiscoveredMuseSession, parse_muse_session
from session_rag.pipeline import SyncPipeline
from session_rag.retriever import HybridRetriever, ProjectReader
from session_rag.store import ProjectCatalog
from session_rag.vector_store import build_qdrant_filter


def test_parse_timestamp_handles_all_epoch_scales() -> None:
    # Seconds (2026-11-10)
    sec = parse_timestamp(1794364438)
    assert sec is not None and sec.startswith("2026-11-")
    # Milliseconds
    ms = parse_timestamp(1794364438625)
    assert ms is not None and ms.startswith("2026-11-")
    # Microseconds (Muse recorded_at)
    us = parse_timestamp(1794364438625559)
    assert us is not None and us.startswith("2026-11-")
    # Nanoseconds
    ns = parse_timestamp(1794364438625559000)
    assert ns is not None and ns.startswith("2026-11-")
    # ISO-8601 with offset
    iso = parse_timestamp("2026-11-24T20:14:56+00:00")
    assert iso == "2026-11-24T20:14:56Z"


def test_muse_parser_microsecond_timestamps_and_mtime_fallback(tmp_path: Path) -> None:
    sess_file = tmp_path / "session.jsonl"
    events = [
        {
            "recorded_at": 1794364438625559,
            "payload_type": "runtime.session.metadata",
            "payload": {"record": {"workspace_root": "/tmp/ws", "model_id": "muse-pro"}},
        },
        {
            "recorded_at": 1794364445000000,
            "payload_type": "runtime.user_intent.accepted",
            "payload": {"model_messages": [{"content": "Inspect timestamp parsing"}]},
        },
    ]
    sess_file.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    src = DiscoveredMuseSession(
        path=sess_file,
        profile="default",
        session_id="muse-us-1",
        is_subagent=False,
        parent_session_id=None,
    )
    sess = parse_muse_session(src, ContentConfig(), CollectionConfig())
    assert sess is not None
    assert sess.started_at is not None and sess.started_at.startswith("2026-11-")
    assert sess.ended_at is not None and sess.ended_at.startswith("2026-11-")
    assert sess.turns[0].timestamp is not None

    # Fallback to mtime when recorded_at is missing
    no_ts_file = tmp_path / "no_ts.jsonl"
    no_ts_file.write_text(
        json.dumps(
            {
                "payload_type": "runtime.user_intent.accepted",
                "payload": {"model_messages": [{"content": "No timestamps here"}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    src2 = DiscoveredMuseSession(
        path=no_ts_file,
        profile="default",
        session_id="muse-nots-1",
        is_subagent=False,
        parent_session_id=None,
    )
    sess2 = parse_muse_session(src2, ContentConfig(), CollectionConfig())
    assert sess2 is not None
    assert sess2.started_at is not None
    assert sess2.ended_at == sess2.started_at


def test_codex_memory_header_updated_at_and_body_isolation(tmp_path: Path) -> None:
    root = tmp_path / ".codex"
    mem_dir = root / "memories" / "rollout_summaries"
    mem_dir.mkdir(parents=True)

    # Plain leading key: value header (actual Codex format)
    p1 = mem_dir / "summary1.md"
    p1.write_text(
        "thread_id: 01a17f00-1d96-7792-9c93-32ba197240fd\n"
        "updated_at: 2026-11-24T20:14:56+00:00\n"
        "cwd: /projects/acme/alpha-app\n"
        "\n"
        "# Repaired dependency audits\n"
        "\n"
        "updated_at: 1999-01-01T00:00:00Z\n",
        encoding="utf-8",
    )
    art1 = parse_codex_memory(p1, "default", root)
    assert art1 is not None
    assert art1.updated_at == "2026-11-24T20:14:56Z"
    assert art1.session_id == "01a17f00-1d96-7792-9c93-32ba197240fd"
    assert art1.raw_workspace_path == "/projects/acme/alpha-app"

    # Body-only updated_at must NOT poison mtime fallback
    p2 = mem_dir / "summary2.md"
    p2.write_text(
        "# No header here\n\nSome text mentioning updated_at: 1999-01-01T00:00:00Z\n",
        encoding="utf-8",
    )
    art2 = parse_codex_memory(p2, "default", root)
    assert art2 is not None
    assert art2.updated_at is not None
    assert not art2.updated_at.startswith("1999-")


def test_zero_indexed_turn_headers_and_body_snippet() -> None:
    session = SessionRecord(
        session_uid="codex:default:zero-1",
        harness="codex",
        profile="default",
        session_id="zero-1",
        record_kind="transcript",
        source_path="/tmp/zero.jsonl",
        project_slug="acme-alpha-app",
        project_root="/projects/acme/alpha-app",
        project_name="alpha-app",
        title="Zero-based turn test",
        turns=[
            TurnRecord(turn_index=0, role="user", text="First prompt about quantum_flux_capacitor"),
            TurnRecord(turn_index=1, role="assistant", text="Second turn reply"),
        ],
    )
    chunks = chunk_session(session, ChunkingConfig(), ContentConfig())
    assert len(chunks) == 1
    assert chunks[0].turn_start == 0
    assert "### Turn 0 — User" in chunks[0].text
    assert "### Turn 1 — Assistant" in chunks[0].text

    stripped = strip_chunk_header(chunks[0].text)
    assert not stripped.startswith("[Project:")
    assert stripped.startswith("### Turn 0 — User")

    long_chunk = (
        "[Project: acme-alpha-app | Harness: codex | Kind: artifact | File: plan.md | Title: Long]\n"
        "Section: Intro > Deep\n\n"
        + ("preamble filler text " * 30)
        + "critical_needle_token lives right here in the middle "
        + ("trailing filler text " * 30)
    )
    snip = extract_body_snippet(long_chunk, query="where is critical_needle_token", max_chars=180)
    assert "[Project:" not in snip
    assert "Section:" not in snip
    assert "critical_needle_token" in snip


def test_subagent_filtering_fts_qdrant_and_vector_snippets(synthetic_env) -> None:
    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(use_agf=False)
    reader = ProjectReader(synthetic_env.cfg)

    # Confirm default search excludes subagent_transcript
    # First find a term present in a subagent transcript
    resolved = reader.resolve_project(str(synthetic_env.alpha_repo))
    slug = resolved["project_slug"]
    with ProjectCatalog(synthetic_env.cfg.project_dir(slug), slug) as cat:
        sub_row = cat.con.execute(
            "SELECT chunk_id, text FROM chunks WHERE record_kind = 'subagent_transcript' LIMIT 1"
        ).fetchone()
    assert sub_row is not None

    # Qdrant filter symmetry
    f_default = build_qdrant_filter(slug, SearchFilters())
    assert f_default["must_not"] == [
        {"key": "record_kind", "match": {"value": "subagent_transcript"}}
    ]

    f_inc = build_qdrant_filter(slug, SearchFilters(include_subagents=True))
    assert "must_not" not in f_inc

    f_explicit = build_qdrant_filter(
        slug, SearchFilters(include_subagents=False, record_kinds=["subagent_transcript"])
    )
    assert "must_not" not in f_explicit

    # Default FTS search never returns subagent_transcript
    _, default_hits = reader.search_history(
        str(synthetic_env.alpha_repo),
        query="reviewer OR burst OR pyrefly",
        limit=25,
        mode="fts5",
    )
    assert all(h.record_kind != "subagent_transcript" for h in default_hits)

    # Explicit record_kinds=['subagent_transcript'] returns subagent hits even when include_subagents=False
    _, sub_only_hits = reader.search_history(
        str(synthetic_env.alpha_repo),
        query="reviewer OR burst OR pyrefly OR session OR turn",
        record_kinds=["subagent_transcript"],
        include_subagents=False,
        limit=25,
        mode="fts5",
    )
    assert len(sub_only_hits) >= 1
    assert all(h.record_kind == "subagent_transcript" for h in sub_only_hits)

    # Pure vector mode strips synthetic header from snippet
    with ProjectCatalog(synthetic_env.cfg.project_dir(slug), slug) as cat:
        main_row = cat.con.execute(
            "SELECT chunk_id FROM chunks WHERE record_kind = 'transcript' LIMIT 1"
        ).fetchone()
    assert main_row is not None

    class _StubEmbedder:
        def embed_query(self, _q: str) -> list[float]:
            return [0.1, 0.2]

        def close(self) -> None:
            pass

    class _StubStore:
        def search(self, _vec, _slug, _filters, limit=8, score_threshold=None):
            return [(str(main_row["chunk_id"]), slug, 0.91)]

        def close(self) -> None:
            pass

    hybrid = HybridRetriever(
        synthetic_env.cfg,
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
        vector_store=_StubStore(),  # type: ignore[arg-type]
    )
    vec_hits = hybrid.search(slug, "pyrefly", SearchFilters(), limit=5, mode="vector")
    assert len(vec_hits) == 1
    assert vec_hits[0].source == "qdrant"
    assert not vec_hits[0].snippet.startswith("[Project:")


def test_mcp_schemas_validation_compact_lists_and_point_lookup_refresh(synthetic_env) -> None:
    assert McpConfig().refresh_cooldown_seconds == 60

    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(use_agf=False)

    # Seed a long artifact summary and agf_summaries in catalog to test compact list projections
    reader = ProjectReader(synthetic_env.cfg)
    resolved = reader.resolve_project(str(synthetic_env.alpha_repo))
    slug = resolved["project_slug"]
    long_summary = "Detailed architectural summary " * 15  # > 400 chars
    with ProjectCatalog(synthetic_env.cfg.project_dir(slug), slug) as cat:
        cat.con.execute(
            "UPDATE sessions SET agf_summaries_json = ? WHERE is_subagent = 0",
            (json.dumps(["First summary line", "Second summary line"]),),
        )
        cat.con.execute("UPDATE artifacts SET summary = ?", (long_summary,))
        cat.con.commit()
        sess_row = cat.con.execute(
            "SELECT session_uid FROM sessions WHERE is_subagent = 0 LIMIT 1"
        ).fetchone()
        art_row = cat.con.execute("SELECT artifact_uid FROM artifacts LIMIT 1").fetchone()
    assert sess_row is not None and art_row is not None

    # Compact list_sessions
    _, compact_sessions = reader.list_sessions(str(synthetic_env.alpha_repo))
    assert compact_sessions
    assert compact_sessions[0]["agf_summaries"] == []
    assert compact_sessions[0]["agf_summary_count"] == 2

    _, full_sessions = reader.list_sessions(str(synthetic_env.alpha_repo), include_summaries=True)
    assert full_sessions[0]["agf_summaries"] == ["First summary line", "Second summary line"]
    assert full_sessions[0]["agf_summary_count"] == 2

    # Compact list_artifacts
    _, compact_arts = reader.list_artifacts(str(synthetic_env.alpha_repo))
    assert compact_arts
    assert compact_arts[0]["summary_truncated"] is True
    assert len(compact_arts[0]["summary"]) <= 205

    _, full_arts = reader.list_artifacts(str(synthetic_env.alpha_repo), include_full_summary=True)
    assert full_arts[0]["summary_truncated"] is False
    assert full_arts[0]["summary"] == long_summary

    # MCP schema inspection + validation errors + point-lookup refresh skip
    server = create_mcp_server(
        synthetic_env.cfg,
        default_project=str(synthetic_env.alpha_repo),
        auto_refresh=True,
    )

    async def _run_mcp_checks() -> None:
        tools = {t.name: t for t in await server.list_tools()}

        # Check enums & descriptions in JSON Schema
        search_props = tools["search_project_history"].input_schema["properties"]
        assert "description" in search_props["mode"]
        mode_enums = [opt["enum"] for opt in search_props["mode"].get("anyOf", []) if "enum" in opt]
        assert mode_enums == [["hybrid", "fts5", "vector"]]
        assert "include_subagents" in search_props

        turns_props = tools["get_session_turns"].input_schema["properties"]
        assert "0-indexed" in turns_props["turn_start"]["description"]

        # Invalid enum raises ToolError naming valid values
        with pytest.raises(Exception, match="hybrid.*fts5.*vector"):
            await server.call_tool("search_project_history", {"query": "pyrefly", "mode": "fts"})
        with pytest.raises(Exception, match="codex"):
            await server.call_tool(
                "search_project_history", {"query": "pyrefly", "harnesses": ["bogus"]}
            )
        with pytest.raises(Exception, match="artifact.*memory"):
            await server.call_tool("list_project_artifacts", {"kinds": ["bogus"]})

        # Point lookups skip refresh on hit, retry once on miss
        with patch.object(SyncPipeline, "refresh_project_if_stale") as mock_refresh:
            await server.call_tool("get_artifact", {"artifact_uid": art_row["artifact_uid"]})
            await server.call_tool(
                "get_session_turns",
                {"session_uid": sess_row["session_uid"], "turn_start": 0, "turn_end": 0},
            )
            assert mock_refresh.call_count == 0

            await server.call_tool("get_artifact", {"artifact_uid": "nonexistent-artifact"})
            assert mock_refresh.call_count == 1

    asyncio.run(_run_mcp_checks())
