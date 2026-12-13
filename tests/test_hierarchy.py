"""Tests for hierarchical retrieval: summary nodes, session search, expansion, eval."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from session_rag.config import AppConfig
from session_rag.eval import build_eval_catalog, load_eval_set, run_eval
from session_rag.hierarchy import (
    SUMMARY_RECIPE_VERSION,
    summarize_artifact,
    summarize_session,
)
from session_rag.mcp_server import create_mcp_server
from session_rag.models import (
    ArtifactRecord,
    SearchFilters,
    SessionRecord,
    SummaryHit,
    ToolCallSummary,
    TurnRecord,
)
from session_rag.pipeline import SyncPipeline
from session_rag.retriever import HybridRetriever
from session_rag.store import SCHEMA_VERSION, ProjectCatalog


def _session(**overrides) -> SessionRecord:
    base = SessionRecord(
        session_uid="muse:default:s1",
        harness="muse",
        profile="default",
        session_id="s1",
        record_kind="transcript",
        source_path="eval://x",
        project_slug="eval-h",
        title="Rate limiter tuning",
        git_branch="feat/auth",
        model="muse-pro",
        agf_summaries=["Tuned token bucket refill"],
        started_at="2026-11-25T08:00:00Z",
        ended_at="2026-11-25T08:10:00Z",
        turns=[
            TurnRecord(
                turn_index=0,
                role="user",
                text="Review API gateway throttling settings.",
            ),
            TurnRecord(
                turn_index=1,
                role="assistant",
                text="Adjusted refill in auth/rate_limit.py.",
                tool_calls=[ToolCallSummary(tool_name="edit_file")],
            ),
        ],
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def test_summarize_session_extracts_existing_fields() -> None:
    draft = summarize_session(_session())
    assert draft.summary_id == "summary:session:muse:default:s1"
    assert draft.level == "session"
    assert draft.token_count > 0
    assert draft.timestamp_start == "2026-11-25T08:00:00Z"
    assert draft.timestamp_end == "2026-11-25T08:10:00Z"
    assert "Rate limiter tuning" in draft.text
    assert "[muse/transcript]" in draft.text
    assert "Tuned token bucket refill" in draft.text
    assert "edit_file" in draft.text
    assert "Review API gateway throttling settings." in draft.text
    assert "Adjusted refill in auth/rate_limit.py." in draft.text


def test_summarize_session_handles_empty_session() -> None:
    draft = summarize_session(_session(title=None, turns=[], agf_summaries=[]))
    assert draft.summary_id == "summary:session:muse:default:s1"
    assert "(untitled session)" in draft.text
    assert "0 turns" in draft.text


def test_summarize_session_is_deterministic() -> None:
    assert (
        summarize_session(_session()).text == summarize_session(_session()).text
    )


def test_summarize_artifact_extracts_fields() -> None:
    art = ArtifactRecord(
        artifact_uid="antigravity:default:plan:1",
        harness="antigravity",
        profile="default",
        record_kind="artifact",
        source_path="eval://x",
        artifact_name="implementation_plan.md",
        project_slug="eval-h",
        title="Auth Middleware Plan",
        summary="Dual-key JWKS plan",
        updated_at="2026-11-21T14:00:00Z",
        content="# Auth Middleware Plan\n\nSupport overlapping signing keys.",
    )
    draft = summarize_artifact(art)
    assert draft.summary_id == "summary:artifact:antigravity:default:plan:1"
    assert draft.level == "artifact"
    assert "Auth Middleware Plan" in draft.text
    assert "Dual-key JWKS plan" in draft.text
    assert "overlapping signing keys" in draft.text
    assert draft.timestamp_start == "2026-11-21T14:00:00Z"


def _eval_h_cfg(tmp_path: Path) -> tuple[AppConfig, str]:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("hierarchy_v1")
    build_eval_catalog(eval_set, cfg)
    return cfg, eval_set.project_slug


def test_upsert_writes_and_replaces_summary(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    proj_dir = cfg.project_dir("eval-h")
    session = _session()
    with ProjectCatalog(proj_dir, "eval-h") as catalog:
        catalog.upsert_session(session, [])
        row = catalog.con.execute(
            "SELECT text, recipe_version FROM summaries WHERE summary_id = ?",
            ("summary:session:muse:default:s1",),
        ).fetchone()
        assert row is not None
        assert "Rate limiter tuning" in row[0]
        assert row[1] == SUMMARY_RECIPE_VERSION
        fts = catalog.con.execute(
            "SELECT COUNT(*) FROM summaries_fts WHERE summaries_fts MATCH 'throttling'"
        ).fetchone()
        assert int(fts[0]) == 1

        session.title = "Retitled session"
        catalog.upsert_session(session, [])
        count = catalog.con.execute("SELECT COUNT(*) FROM summaries").fetchone()
        assert int(count[0]) == 1
        fts = catalog.con.execute(
            "SELECT COUNT(*) FROM summaries_fts WHERE summaries_fts MATCH 'throttling'"
        ).fetchone()
        assert int(fts[0]) == 1


def test_legacy_db_without_summary_tables_recovers(tmp_path: Path) -> None:
    cfg, slug = _eval_h_cfg(tmp_path)
    proj_dir = cfg.project_dir(slug)
    import sqlite3

    raw = sqlite3.connect(str(proj_dir / "catalog.sqlite"))
    raw.execute(
        "UPDATE catalog_meta SET value = '2' WHERE key = 'schema_version'"
    )
    raw.execute("DROP TABLE summaries_fts")
    raw.execute("DROP TABLE summaries")
    raw.commit()
    raw.close()

    with ProjectCatalog(proj_dir, slug) as catalog:
        assert catalog.get_meta("schema_version") == SCHEMA_VERSION
        count = catalog.con.execute("SELECT COUNT(*) FROM summaries").fetchone()
        assert int(count[0]) == 0
    assert (
        HybridRetriever(cfg).search(
            slug, "throttling", SearchFilters(), limit=5, level="session"
        )
        == []
    )


def test_session_search_returns_summary_with_expansion(tmp_path: Path) -> None:
    cfg, slug = _eval_h_cfg(tmp_path)
    hits = HybridRetriever(cfg).search(
        slug,
        "API gateway throttling sustained bursts",
        SearchFilters(),
        limit=5,
        level="session",
    )
    assert hits
    assert all(isinstance(h, SummaryHit) for h in hits)
    assert hits[0].summary_id == "summary:session:muse:default:eval-h-rate"
    assert hits[0].source == "summaries_fts"
    assert hits[0].session_uid == "muse:default:eval-h-rate"
    children = hits[0].child_chunks
    assert 1 <= len(children) <= 3
    assert {c["chunk_id"] for c in children} <= {
        "eval-h-r1",
        "eval-h-r2",
        "eval-h-r3",
    }
    assert all(c["snippet"] for c in children)


def test_session_search_all_broad_queries(tmp_path: Path) -> None:
    cfg, slug = _eval_h_cfg(tmp_path)
    retriever = HybridRetriever(cfg)
    cases = [
        (
            "JWT signing keys rotation strategy",
            "summary:session:antigravity:default:eval-h-auth",
        ),
        (
            "pyrefly generic annotations cache loader",
            "summary:session:codex:default:eval-h-cache",
        ),
    ]
    for query, expected in cases:
        hits = retriever.search(
            slug, query, SearchFilters(), limit=5, level="session"
        )
        assert [h.summary_id for h in hits][:1] == [expected]


def test_session_search_respects_filters_and_order(tmp_path: Path) -> None:
    cfg, slug = _eval_h_cfg(tmp_path)
    retriever = HybridRetriever(cfg)
    hits = retriever.search(
        slug,
        "JWT signing keys rotation strategy",
        SearchFilters(harnesses=["codex"]),
        limit=5,
        level="session",
    )
    assert hits == []

    hits = retriever.search(
        slug,
        "turns",
        SearchFilters(order="newest"),
        limit=5,
        level="session",
    )

    assert [h.summary_id for h in hits] == [
        "summary:session:codex:default:eval-h-cache",
        "summary:session:antigravity:default:eval-h-auth",
        "summary:session:muse:default:eval-h-rate",
    ]


def test_session_search_until_bound(tmp_path: Path) -> None:
    cfg, slug = _eval_h_cfg(tmp_path)
    hits = HybridRetriever(cfg).search(
        slug,
        "turns",
        SearchFilters(until="2026-11-25T09:30:00Z"),
        limit=5,
        level="session",
    )
    assert {h.summary_id for h in hits} == {
        "summary:session:muse:default:eval-h-rate",
        "summary:session:antigravity:default:eval-h-auth",
    }


def test_invalid_level_raises(tmp_path: Path) -> None:
    cfg, slug = _eval_h_cfg(tmp_path)
    with pytest.raises(ValueError, match="Invalid search level"):
        HybridRetriever(cfg).search(
            slug, "x", SearchFilters(), limit=5, level="paragraph"
        )


def test_summary_hit_serializes(tmp_path: Path) -> None:
    cfg, slug = _eval_h_cfg(tmp_path)
    hits = HybridRetriever(cfg).search(
        slug,
        "API gateway throttling",
        SearchFilters(),
        limit=1,
        level="session",
    )
    payload = hits[0].to_dict(include_full_text=False)
    assert payload["summary_id"] == "summary:session:muse:default:eval-h-rate"
    assert payload["level"] == "session"
    assert payload["child_chunks"]
    assert "text" not in payload


def test_hierarchy_eval_session_recall(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("hierarchy_v1")
    build_eval_catalog(eval_set, cfg)
    retriever = HybridRetriever(cfg)

    def retrieve(
        query: str, filters: SearchFilters, limit: int, mode: str | None
    ) -> list[str]:
        return [
            h.summary_id
            for h in retriever.search(
                eval_set.project_slug,
                query,
                filters,
                limit=limit,
                mode=mode,
                level="session",
            )
        ]

    report = run_eval(
        retrieve, eval_set, k_values=(5,), limit=10, default_mode="fts5"
    )
    assert report.mean_recall[5] == pytest.approx(1.0)
    assert report.mean_ndcg[5] == pytest.approx(1.0)


def test_mcp_session_level_search(synthetic_env) -> None:
    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(use_agf=False)
    server = create_mcp_server(
        synthetic_env.cfg,
        default_project=str(synthetic_env.alpha_repo),
        auto_refresh=True,
    )

    async def _run() -> None:
        tools = {t.name: t for t in await server.list_tools()}
        level_schema = tools["search_project_history"].input_schema[
            "properties"
        ]["level"]
        assert level_schema.get("enum") == [
            "chunk",
            "session",
            "passage",
            "topic",
        ]
        result = await server.call_tool(
            "search_project_history",
            {"query": "pyrefly", "level": "session", "mode": "fts5"},
        )
        payload = json.loads(result.content[0].text)
        assert payload["data"]["hits"]
        assert all("summary_id" in h for h in payload["data"]["hits"])
        assert all("child_chunks" in h for h in payload["data"]["hits"])

    asyncio.run(_run())
