"""Tests for cross-session workstream topic summaries."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from session_rag.config import AppConfig
from session_rag.mcp_server import create_mcp_server
from session_rag.models import ChunkRecord, SearchFilters, SessionRecord
from session_rag.retriever import HybridRetriever, ProjectReader
from session_rag.store import SCHEMA_VERSION, ProjectCatalog
from session_rag.topics import TOPIC_RECIPE_VERSION, build_topic_drafts
from session_rag.uris import parse_evidence_uri, topics_uri

SLUG = "eval-topics"
BRANCH = "feat/widgets"


def _session(
    uid: str, sid: str, branch: str | None, title: str, harness: str = "muse"
) -> SessionRecord:
    return SessionRecord(
        session_uid=uid,
        harness=harness,
        profile="default",
        session_id=sid,
        record_kind="transcript",
        source_path="eval://topics",
        project_slug=SLUG,
        title=title,
        git_branch=branch,
        started_at="2026-11-01T00:00:00Z",
        ended_at="2026-11-02T00:00:00Z",
    )


def _chunk(
    cid: str, text: str, uid: str, sid: str, branch: str | None
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=cid,
        session_uid=uid,
        artifact_uid=None,
        project_slug=SLUG,
        project_root="",
        project_name=SLUG,
        raw_workspace_path=None,
        worktree=None,
        text=text,
        content_hash=f"h-{cid}",
        token_count=len(text.split()),
        char_count=len(text),
        chunk_index=0,
        total_chunks=1,
        record_kind="transcript",
        harness=uid.split(":", 1)[0],
        profile="default",
        session_id=sid,
        parent_session_id=None,
        is_subagent=False,
        agent_role=None,
        title="T",
        git_branch=branch,
        model=None,
        source_path="eval://topics",
        artifact_name=None,
        turn_start=0,
        turn_end=0,
        timestamp_start="2026-11-01T00:00:00Z",
        timestamp_end="2026-11-01T01:00:00Z",
        has_thinking=False,
        has_tool_calls=False,
        tool_names=[],
        redaction_count=0,
        collected_at="2026-01-01T00:00:00Z",
    )


def _seed(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(store_dir=tmp_path / "store")
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        assert catalog.get_meta("schema_version") == SCHEMA_VERSION
        catalog.upsert_session(
            _session(
                "muse:default:ta", "ta", BRANCH, "quokka widget checkout flow"
            ),
            [
                _chunk(
                    "ta-c0",
                    "quokka widget checkout flow work",
                    "muse:default:ta",
                    "ta",
                    BRANCH,
                )
            ],
        )
        catalog.upsert_session(
            _session(
                "codex:default:tb",
                "tb",
                BRANCH,
                "quokka widget cart total",
                harness="codex",
            ),
            [
                _chunk(
                    "tb-c0",
                    "quokka widget cart total work",
                    "codex:default:tb",
                    "tb",
                    BRANCH,
                )
            ],
        )
        catalog.upsert_session(
            _session("muse:default:tl", "tl", "solo", "loner session"),
            [
                _chunk(
                    "tl-c0",
                    "unrelated solo notes",
                    "muse:default:tl",
                    "tl",
                    "solo",
                )
            ],
        )
        catalog.upsert_session(
            _session("muse:default:tn", "tn", None, "unbranched session"),
            [
                _chunk(
                    "tn-c0", "unbranched notes", "muse:default:tn", "tn", None
                )
            ],
        )
        assert catalog.rebuild_topics() == 1
    return cfg


def test_rebuild_creates_branch_cohorts(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        assert catalog.stats()["topic_count"] == 1
        row = catalog.con.execute("SELECT * FROM topics").fetchone()
        assert row["topic_id"] == f"topic:{BRANCH}"
        assert row["member_count"] == 2
        assert row["recipe_version"] == TOPIC_RECIPE_VERSION
        assert "2 sessions" in row["text"]
        assert "checkout flow" in row["text"] and "cart total" in row["text"]
        assert row["timestamp_start"] == "2026-11-01T00:00:00Z"
        members = catalog.con.execute(
            "SELECT session_uid FROM topic_members ORDER BY session_uid"
        ).fetchall()
        assert [m["session_uid"] for m in members] == [
            "codex:default:tb",
            "muse:default:ta",
        ]
        assert catalog.rebuild_topics() == 1
        assert catalog.stats()["topic_count"] == 1


def test_rebuild_picks_up_new_members(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(
            _session("muse:default:tc", "tc", BRANCH, "quokka widget receipts"),
            [
                _chunk(
                    "tc-c0",
                    "quokka widget receipts work",
                    "muse:default:tc",
                    "tc",
                    BRANCH,
                )
            ],
        )
        assert catalog.rebuild_topics() == 1
        row = catalog.con.execute("SELECT member_count FROM topics").fetchone()
        assert int(row["member_count"]) == 3


def test_rebuild_computes_topic_bounds_by_instant(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.con.execute(
            "UPDATE sessions SET started_at = ?, ended_at = ? WHERE session_id = 'tb'",
            ("2026-11-01T01:00:00+02:00", "2026-11-01 23:59:59-02:00"),
        )
        assert catalog.rebuild_topics() == 1
        topic = catalog.con.execute(
            "SELECT timestamp_start, timestamp_end FROM topics"
        ).fetchone()
    assert tuple(topic) == (
        "2026-11-01T01:00:00+02:00",
        "2026-11-01 23:59:59-02:00",
    )


def test_build_topic_drafts_skips_small_and_unbranched() -> None:
    drafts = build_topic_drafts(
        [
            {
                "session_uid": "a",
                "git_branch": "x",
                "title": "t",
                "harness": "muse",
                "started_at": None,
                "ended_at": None,
            },
            {
                "session_uid": "b",
                "git_branch": None,
                "title": "t",
                "harness": "muse",
                "started_at": None,
                "ended_at": None,
            },
        ]
    )
    assert drafts == []


def test_topic_level_search_expands_member_evidence(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    hits = HybridRetriever(cfg).search(
        SLUG,
        "quokka widget",
        SearchFilters(),
        limit=5,
        mode="fts5",
        level="topic",
    )
    assert len(hits) == 1
    hit = hits[0]
    assert hit.level == "topic"
    assert hit.topic_branch == BRANCH
    assert hit.to_dict()["uri"] == topics_uri(SLUG, BRANCH)
    assert {c["chunk_id"] for c in hit.child_chunks} == {"ta-c0", "tb-c0"}


def test_topic_branch_filter(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    hits = HybridRetriever(cfg).search(
        SLUG,
        "quokka",
        SearchFilters(branches=[BRANCH]),
        limit=5,
        mode="fts5",
        level="topic",
    )
    assert len(hits) == 1
    assert hits[0].topic_branch == BRANCH
    missing = HybridRetriever(cfg).search(
        SLUG,
        "quokka",
        SearchFilters(branches=["nope"]),
        limit=5,
        mode="fts5",
        level="topic",
    )
    assert missing == []


def test_topic_combined_filters_require_one_chunk(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.con.execute(
            "UPDATE chunks SET model = 'planner' WHERE chunk_id = 'ta-c0'"
        )
        catalog.con.execute(
            "UPDATE chunks SET model = 'builder' WHERE chunk_id = 'tb-c0'"
        )
    retriever = HybridRetriever(cfg)
    assert retriever.search(
        SLUG, "quokka", SearchFilters(models=["planner"]), level="topic"
    )
    hits = retriever.search(
        SLUG,
        "quokka",
        SearchFilters(harnesses=["codex"], models=["builder"]),
        level="topic",
    )
    assert [child["chunk_id"] for child in hits[0].child_chunks] == ["tb-c0"]
    assert not retriever.search(
        SLUG,
        "quokka",
        SearchFilters(harnesses=["codex"], models=["planner"]),
        level="topic",
    )


def test_get_topic_detail(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    topic = ProjectReader(cfg).get_topic(SLUG, BRANCH)
    assert topic is not None
    assert topic["uri"] == topics_uri(SLUG, BRANCH)
    assert topic["member_count"] == 2
    assert [m["session_uid"] for m in topic["members"]] == [
        "codex:default:tb",
        "muse:default:ta",
    ]
    assert all(
        m["uri"].startswith(f"session-rag://{SLUG}/sessions/")
        for m in topic["members"]
    )
    assert ProjectReader(cfg).get_topic(SLUG, "ghost") is None


def test_topic_uri_round_trip_and_resource(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    uri = topics_uri(SLUG, BRANCH)
    assert "%2F" in uri
    ref = parse_evidence_uri(uri)
    assert (ref.kind, ref.branch) == ("topic", BRANCH)
    back = ProjectReader(cfg).read_evidence_uri(uri)
    assert back is not None and back["branch"] == BRANCH
    server = create_mcp_server(cfg, auto_refresh=False)
    templates = asyncio.run(server.list_resource_templates())
    assert "session-rag://{slug}/topics/{branch}" in [
        t.uri_template for t in templates
    ]
    contents = asyncio.run(server.read_resource(uri))
    data = json.loads(contents[0].content)["data"]
    assert data["found"] is True
    assert data["branch"] == BRANCH


def test_topic_temporal_order(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        old_a = _session("muse:default:o1", "o1", "oldies", "quokka oldies one")
        old_a.started_at = "2026-01-01T00:00:00Z"
        old_a.ended_at = "2026-01-02T00:00:00Z"
        old_b = _session("muse:default:o2", "o2", "oldies", "quokka oldies two")
        old_b.started_at = "2026-01-03T00:00:00Z"
        old_b.ended_at = "2026-01-04T00:00:00Z"
        new_a = _session(
            "muse:default:n1", "n1", "newbies", "quokka newbies one"
        )
        new_a.started_at = "2026-06-01T00:00:00Z"
        new_a.ended_at = "2026-06-02T00:00:00Z"
        new_b = _session(
            "muse:default:n2", "n2", "newbies", "quokka newbies two"
        )
        new_b.started_at = "2026-06-03T00:00:00Z"
        new_b.ended_at = "2026-06-04T00:00:00Z"
        for s in (old_a, old_b, new_a, new_b):
            catalog.upsert_session(
                s,
                [
                    _chunk(
                        f"{s.session_id}-c0",
                        "quokka work",
                        s.session_uid,
                        s.session_id,
                        s.git_branch,
                    )
                ],
            )
        assert catalog.rebuild_topics() == 2
    hits = HybridRetriever(cfg).search(
        SLUG,
        "quokka",
        SearchFilters(order="newest"),
        limit=5,
        mode="fts5",
        level="topic",
    )
    assert [h.topic_branch for h in hits] == ["newbies", "oldies"]


def test_mcp_topic_level(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> dict[str, Any]:
        result = await server.call_tool(
            "search_project_history",
            {"query": "quokka widget", "project_path": SLUG, "level": "topic"},
        )
        structured = getattr(result, "structured_content", None)
        if isinstance(structured, dict) and structured:
            return structured
        return json.loads(result.content[0].text)

    data = asyncio.run(_run())["data"]
    assert data["hit_count"] == 1
    assert data["hits"][0]["level"] == "topic"
    assert data["hits"][0]["topic_branch"] == BRANCH


def test_excluded_session_cannot_supply_topic_match_or_summary(
    tmp_path: Path,
) -> None:
    cfg = _seed(tmp_path)
    retriever = HybridRetriever(cfg)
    excludes = SearchFilters(exclude_sessions=["tb"])
    assert not retriever.search(SLUG, "cart total", excludes, level="topic")
    hits = retriever.search(SLUG, "quokka widget", excludes, level="topic")
    assert len(hits) == 1
    hit = hits[0]
    assert "checkout flow" in hit.text
    assert "cart total" not in hit.text and "cart total" not in hit.snippet
    assert [child["chunk_id"] for child in hit.child_chunks] == ["ta-c0"]
