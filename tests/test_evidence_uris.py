"""Tests for stable evidence URIs: grammar, payloads, reads, MCP resources."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from session_rag.config import AppConfig
from session_rag.eval import build_eval_catalog, load_eval_set
from session_rag.mcp_server import create_mcp_server
from session_rag.models import SearchHit, SummaryHit
from session_rag.retriever import ProjectReader
from session_rag.uris import (
    artifact_uri,
    chunk_uri,
    parse_evidence_uri,
    session_turns_uri,
)


def test_proposal_example_parses() -> None:
    ref = parse_evidence_uri(
        "session-rag://rag/sessions/claude:default:abc123/turns/15-23"
    )
    assert ref.kind == "session_turns"
    assert ref.project_slug == "rag"
    assert ref.session_uid == "claude:default:abc123"
    assert (ref.turn_start, ref.turn_end) == (15, 23)


def test_builders_round_trip() -> None:
    whole = session_turns_uri("eval-history", "muse:default:s1")
    assert whole == "session-rag://eval-history/sessions/muse:default:s1"
    assert parse_evidence_uri(whole).turn_start is None
    ranged = session_turns_uri("eval-history", "muse:default:s1", 2, 9)
    assert ranged.endswith("/turns/2-9")
    parsed = parse_evidence_uri(ranged)
    assert (parsed.turn_start, parsed.turn_end) == (2, 9)
    chunk = chunk_uri("eval-history", "eval-a1")
    assert chunk == "session-rag://eval-history/chunks/eval-a1"
    assert parse_evidence_uri(chunk).chunk_id == "eval-a1"
    assert parse_evidence_uri(chunk_uri("s", "c1", "c1:p0")).chunk_id == "c1"
    art = artifact_uri(
        "eval-history", "codex:default:memory:notes/deep note.md"
    )
    assert (
        parse_evidence_uri(art).artifact_uid
        == "codex:default:memory:notes/deep note.md"
    )


def test_builders_reject_bad_ranges() -> None:
    with pytest.raises(ValueError, match="together"):
        session_turns_uri("s", "u", 1, None)
    with pytest.raises(ValueError, match="turn range"):
        session_turns_uri("s", "u", 9, 2)
    with pytest.raises(ValueError, match="turn range"):
        session_turns_uri("s", "u", -1, 2)


def test_parse_rejects_malformed() -> None:
    for bad in [
        "https://rag/sessions/u",
        "session-rag://only-slug",
        "session-rag://s/episodes/e1",
        "session-rag://s/sessions/u/turns/abc",
        "session-rag://s/sessions/u/turns/9-2",
        "session-rag://s/sessions/u/turns/1-2-3",
        "session-rag://s/chunks/",
        "session-rag:///chunks/c1",
        "session-rag://s/sessions//turns/1-2",
    ]:
        with pytest.raises(ValueError):
            parse_evidence_uri(bad)


def _hit() -> SearchHit:
    return SearchHit(
        chunk_id="eval-a1",
        score=1.0,
        source="fts",
        project_slug="eval-history",
        harness="muse",
        record_kind="transcript",
        session_uid="muse:default:eval-rate-limit",
        artifact_uid=None,
        session_id="eval-rate-limit",
        title=None,
        artifact_name=None,
        git_branch=None,
        model=None,
        turn_start=0,
        turn_end=1,
        timestamp_start=None,
        timestamp_end=None,
        snippet="s",
        text="t",
    )


def test_hit_payloads_carry_uris() -> None:
    assert (
        _hit().to_dict()["uri"] == "session-rag://eval-history/chunks/eval-a1"
    )
    session_hit = SummaryHit(
        summary_id="summary:session:x",
        level="session",
        score=1.0,
        source="fts",
        project_slug="eval-history",
        harness="muse",
        record_kind="transcript",
        session_uid="muse:default:s1",
        artifact_uid=None,
        title=None,
        timestamp_start=None,
        timestamp_end=None,
        snippet="s",
        text="t",
    )
    assert (
        session_hit.to_dict()["uri"]
        == "session-rag://eval-history/sessions/muse:default:s1"
    )
    artifact_hit = SummaryHit(
        summary_id="summary:artifact:x",
        level="session",
        score=1.0,
        source="fts",
        project_slug="eval-history",
        harness="codex",
        record_kind="artifact",
        session_uid=None,
        artifact_uid="codex:default:eval-global-memory",
        title=None,
        timestamp_start=None,
        timestamp_end=None,
        snippet="s",
        text="t",
    )
    assert artifact_hit.to_dict()["uri"] == (
        "session-rag://eval-history/artifacts/codex:default:eval-global-memory"
    )


def _eval_reader(tmp_path: Path) -> tuple[ProjectReader, str]:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("history_retrieval_v1")
    build_eval_catalog(eval_set, cfg)
    return ProjectReader(cfg), eval_set.project_slug


def test_get_chunk_found_and_missing(tmp_path: Path) -> None:
    reader, slug = _eval_reader(tmp_path)
    chunk = reader.get_chunk(slug, "eval-a1")
    assert chunk is not None
    assert chunk["uri"] == f"session-rag://{slug}/chunks/eval-a1"
    assert chunk["content_hash"]
    assert chunk["text"]
    assert reader.get_chunk(slug, "nope") is None


def test_read_evidence_uri_dispatches(tmp_path: Path) -> None:
    reader, slug = _eval_reader(tmp_path)
    _, sessions = reader.list_sessions(slug)
    uid = sessions[0]["session_uid"]
    assert sessions[0]["uri"] == session_turns_uri(slug, uid)
    whole = reader.read_evidence_uri(session_turns_uri(slug, uid))
    assert whole is not None
    assert whole["uri"] == session_turns_uri(slug, uid)
    ranged = reader.read_evidence_uri(session_turns_uri(slug, uid, 0, 0))
    assert ranged is not None
    assert ranged["uri"] == session_turns_uri(slug, uid, 0, 0)
    assert all(t["turn_index"] == 0 for t in ranged["turns"])
    chunk = reader.read_evidence_uri(chunk_uri(slug, "eval-a1"))
    assert chunk is not None and chunk["chunk_id"] == "eval-a1"
    _, artifacts = reader.list_artifacts(slug)
    assert artifacts
    art = reader.read_evidence_uri(artifacts[0]["uri"])
    assert art is not None
    assert art["artifact_uid"] == artifacts[0]["artifact_uid"]
    assert reader.read_evidence_uri(chunk_uri(slug, "missing")) is None
    assert (
        reader.read_evidence_uri(session_turns_uri(slug, "muse:default:ghost"))
        is None
    )
    with pytest.raises(ValueError):
        reader.read_evidence_uri("session-rag://s/episodes/e1")


def test_search_and_detail_payloads_carry_uris(tmp_path: Path) -> None:
    reader, slug = _eval_reader(tmp_path)
    _, hits = reader.search_history(slug, "JWKS", limit=3)
    assert hits
    for hit in hits:
        assert hit.to_dict()["uri"].startswith(f"session-rag://{slug}/chunks/")
    _, sessions = reader.list_sessions(slug)
    detail = reader.get_session_turns(
        slug, sessions[0]["session_uid"], turn_start=0, turn_end=0
    )
    assert detail is not None
    assert detail["uri"] == session_turns_uri(
        slug, sessions[0]["session_uid"], 0, 0
    )
    _, artifacts = reader.list_artifacts(slug)
    assert artifacts[0]["uri"].startswith(f"session-rag://{slug}/artifacts/")
    full = reader.get_artifact(slug, artifacts[0]["artifact_uid"])
    assert full is not None and full["uri"] == artifacts[0]["uri"]


def _read_resource(server, uri: str) -> dict:
    contents = asyncio.run(server.read_resource(uri))
    return json.loads(contents[0].content)


def test_mcp_templates_registered_and_readable(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("history_retrieval_v1")
    build_eval_catalog(eval_set, cfg)
    slug = eval_set.project_slug
    server = create_mcp_server(cfg, auto_refresh=False)
    templates = asyncio.run(server.list_resource_templates())
    assert sorted(t.uri_template for t in templates) == [
        "session-rag://{slug}/artifacts/{artifact_uid}",
        "session-rag://{slug}/chunks/{chunk_id}",
        "session-rag://{slug}/entities/{entity_id}",
        "session-rag://{slug}/sessions/{session_uid}",
        "session-rag://{slug}/sessions/{session_uid}/turns/{turn_range}",
        "session-rag://{slug}/topics/{branch}",
    ]
    assert {t.mime_type for t in templates} == {"application/json"}
    chunk = _read_resource(server, chunk_uri(slug, "eval-a1"))
    assert chunk["data"]["found"] is True
    assert chunk["data"]["chunk_id"] == "eval-a1"
    assert chunk["data"]["content_hash"]
    reader = ProjectReader(cfg)
    _, sessions = reader.list_sessions(slug)
    uid = sessions[0]["session_uid"]
    ranged = _read_resource(server, session_turns_uri(slug, uid, 0, 0))
    assert ranged["data"]["found"] is True
    assert ranged["data"]["uri"] == session_turns_uri(slug, uid, 0, 0)
    missing = _read_resource(server, chunk_uri(slug, "ghost"))
    assert missing["data"]["found"] is False
    bad_range = _read_resource(
        server, f"session-rag://{slug}/sessions/{uid}/turns/xyz"
    )
    assert bad_range["data"]["found"] is False


def test_mcp_artifact_with_slash_round_trip(tmp_path: Path) -> None:
    from session_rag.models import ArtifactRecord
    from session_rag.store import ProjectCatalog

    cfg = AppConfig(store_dir=tmp_path / "store")
    slug = "eval-uri"
    uid = "codex:default:memory:notes/deep note.md"
    with ProjectCatalog(cfg.project_dir(slug), slug) as catalog:
        catalog.upsert_artifact(
            ArtifactRecord(
                artifact_uid=uid,
                harness="codex",
                profile="default",
                record_kind="memory",
                source_path="eval://uri",
                artifact_name="deep note.md",
                project_slug=slug,
                content="slashed content",
            ),
            [],
        )
    server = create_mcp_server(cfg, auto_refresh=False)
    uri = artifact_uri(slug, uid)
    assert "%2F" in uri
    back = _read_resource(server, uri)
    assert back["data"]["found"] is True
    assert back["data"]["artifact_uid"] == uid
    assert back["data"]["content"] == "slashed content"
