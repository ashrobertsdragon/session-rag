"""Tests for small-to-big passage retrieval: tiling, storage, ranking, eval delta."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from session_rag.chunking import get_token_counter, split_passages
from session_rag.config import AppConfig, load_config
from session_rag.eval import (
    EvalReport,
    build_eval_catalog,
    load_eval_set,
    run_eval,
)
from session_rag.mcp_server import create_mcp_server
from session_rag.models import SearchFilters, SessionRecord
from session_rag.pipeline import SyncPipeline
from session_rag.rerank import RerankHit
from session_rag.retriever import HybridRetriever
from session_rag.store import SCHEMA_VERSION, ProjectCatalog


def test_split_passages_tiles_deterministically() -> None:
    text = " ".join(f"word{i:03d}" for i in range(300))
    first = split_passages(text, 100, get_token_counter())
    second = split_passages(text, 100, get_token_counter())
    assert len(first) > 1
    assert first == second
    assert " ".join(first).split() == text.split()


def test_split_passages_edge_cases() -> None:
    assert split_passages("", 200) == []
    assert split_passages("   ", 200) == []
    assert split_passages("short text", 200) == ["short text"]
    assert split_passages("short text", 0) == []


def test_upsert_builds_passages(tmp_path: Path) -> None:
    from session_rag.models import ChunkRecord

    cfg = AppConfig(store_dir=tmp_path / "store")
    proj_dir = cfg.project_dir("eval-p")
    session = SessionRecord(
        session_uid="muse:default:s1",
        harness="muse",
        profile="default",
        session_id="s1",
        record_kind="transcript",
        source_path="eval://x",
        project_slug="eval-p",
    )
    body = " ".join(f"token{i:04d}" for i in range(250))
    chunk = ChunkRecord(
        chunk_id="c-long",
        session_uid=session.session_uid,
        artifact_uid=None,
        project_slug="eval-p",
        project_root="",
        project_name="eval-p",
        raw_workspace_path=None,
        worktree=None,
        text=body,
        content_hash="h1",
        token_count=250,
        char_count=len(body),
        chunk_index=0,
        total_chunks=1,
        record_kind="transcript",
        harness="muse",
        profile="default",
        session_id="s1",
        parent_session_id=None,
        is_subagent=False,
        agent_role=None,
        title="T",
        git_branch=None,
        model=None,
        source_path="eval://x",
        artifact_name=None,
        turn_start=0,
        turn_end=0,
        timestamp_start=None,
        timestamp_end=None,
        has_thinking=False,
        has_tool_calls=False,
        tool_names=[],
        redaction_count=0,
        collected_at="2026-01-01T00:00:00Z",
    )
    with ProjectCatalog(proj_dir, "eval-p") as catalog:
        assert catalog.get_meta("schema_version") == SCHEMA_VERSION
        catalog.upsert_session(session, [chunk], passage_tokens=100)
        expected = split_passages(body, 100, get_token_counter())
        assert len(expected) > 1
        rows = catalog.con.execute(
            "SELECT passage_id, passage_index, token_count FROM passages ORDER BY passage_index"
        ).fetchall()
        assert [r[0] for r in rows] == [
            f"c-long:p{i}" for i in range(len(expected))
        ]
        assert [r[1] for r in rows] == list(range(len(expected)))
        assert all(int(r[2]) > 0 for r in rows)
        fts = catalog.con.execute(
            "SELECT COUNT(*) FROM passages_fts WHERE passages_fts MATCH '\"token0200\"'"
        ).fetchone()
        assert int(fts[0]) == 1
        catalog.upsert_session(session, [chunk], passage_tokens=100)
        count = catalog.con.execute("SELECT COUNT(*) FROM passages").fetchone()
        assert int(count[0]) == len(expected)
        catalog.upsert_session(session, [])
        count = catalog.con.execute("SELECT COUNT(*) FROM passages").fetchone()
        assert int(count[0]) == 0
        fts = catalog.con.execute(
            "SELECT COUNT(*) FROM passages_fts WHERE passages_fts MATCH '\"token0200\"'"
        ).fetchone()
        assert int(fts[0]) == 0


def _passage_cfg(tmp_path: Path) -> tuple[AppConfig, str]:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("passage_v1")
    build_eval_catalog(eval_set, cfg)
    return cfg, eval_set.project_slug


def test_passage_search_expands_parent_with_focused_snippet(
    tmp_path: Path,
) -> None:
    cfg, slug = _passage_cfg(tmp_path)
    hits = HybridRetriever(cfg).search(
        slug,
        "webhook retry backoff jitter",
        SearchFilters(),
        limit=5,
        level="passage",
    )
    assert [h.chunk_id for h in hits].count("eval-sp-a1") == 1
    top = hits[0]
    assert top.chunk_id == "eval-sp-a1"
    assert top.source == "passages_fts"
    assert top.passage_id == "eval-sp-a1:p0"
    assert top.passage_snippet is not None
    assert "webhook" in top.passage_snippet.lower()
    assert len(top.text) > len(top.snippet)
    assert "failover drill" in top.text


def test_passage_level_beats_chunk_level_on_diluted_query(
    tmp_path: Path,
) -> None:
    cfg, slug = _passage_cfg(tmp_path)
    retriever = HybridRetriever(cfg)
    query = "webhook retry backoff jitter"
    passage_rank = next(
        i
        for i, h in enumerate(
            retriever.search(
                slug, query, SearchFilters(), limit=5, level="passage"
            ),
            start=1,
        )
        if h.chunk_id == "eval-sp-a1"
    )
    chunk_rank = next(
        i
        for i, h in enumerate(
            retriever.search(
                slug, query, SearchFilters(), limit=5, mode="fts5"
            ),
            start=1,
        )
        if h.chunk_id == "eval-sp-a1"
    )
    assert passage_rank == 1
    assert chunk_rank > passage_rank


def test_passage_reranker_scores_focused_text_and_precedes_unscored_hits(
    tmp_path: Path,
) -> None:
    cfg, slug = _passage_cfg(tmp_path)
    cfg.retriever.mmr_lambda = 0.7

    class PartialReranker:
        def rerank(self, query: str, documents: list[str]) -> list[RerankHit]:
            assert "webhook" in documents[0].lower()
            assert "failover drill" not in documents[0]
            assert len(documents) > 1
            return [RerankHit(index=1, score=-7.0)]

        def close(self) -> None:
            pass

    retriever = HybridRetriever(cfg, reranker=PartialReranker())
    hits = retriever.search(
        slug,
        "webhook retry backoff jitter",
        SearchFilters(),
        limit=2,
        level="passage",
    )
    assert [hit.chunk_id for hit in hits] == ["eval-sp-b1", "eval-sp-a1"]
    assert hits[0].score == -7.0
    assert hits[0].source == "passages_fts+rerank"


def test_passage_search_respects_filters_and_order(tmp_path: Path) -> None:
    cfg, slug = _passage_cfg(tmp_path)
    retriever = HybridRetriever(cfg)
    hits = retriever.search(
        slug,
        "webhook retry backoff jitter",
        SearchFilters(harnesses=["codex"]),
        limit=5,
        level="passage",
    )
    assert {h.chunk_id for h in hits} == {"eval-sp-b1"}
    hits = retriever.search(
        slug, "the", SearchFilters(order="oldest"), limit=5, level="passage"
    )
    assert [h.chunk_id for h in hits] == [
        "eval-sp-a1",
        "eval-sp-a2",
        "eval-sp-b1",
        "eval-sp-b2",
    ]


def _run_passage_eval(tmp_path: Path, level: str) -> EvalReport:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("passage_v1")
    build_eval_catalog(eval_set, cfg)
    retriever = HybridRetriever(cfg)

    def retrieve(
        query: str, filters: SearchFilters, limit: int, mode: str | None
    ) -> list[str]:
        return [
            h.chunk_id
            for h in retriever.search(
                eval_set.project_slug,
                query,
                filters,
                limit=limit,
                mode=mode,
                level=level,
            )
        ]

    return run_eval(
        retrieve, eval_set, k_values=(5,), limit=10, default_mode="fts5"
    )


def test_passage_eval_delta(tmp_path: Path) -> None:
    passage = _run_passage_eval(tmp_path / "p", "passage")
    chunk = _run_passage_eval(tmp_path / "c", "chunk")
    assert passage.mean_recall[5] == pytest.approx(1.0)
    assert passage.mean_mrr == pytest.approx(1.0)
    assert chunk.mean_recall[5] == pytest.approx(1.0)
    assert chunk.mean_mrr < passage.mean_mrr


def test_mcp_passage_level_search(synthetic_env) -> None:
    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(use_agf=False)
    server = create_mcp_server(
        synthetic_env.cfg,
        default_project=str(synthetic_env.alpha_repo),
        auto_refresh=True,
    )

    async def _run() -> None:
        result = await server.call_tool(
            "search_project_history",
            {"query": "pyrefly", "level": "passage", "mode": "fts5"},
        )
        payload = json.loads(result.content[0].text)
        assert payload["data"]["hits"]
        assert all("chunk_id" in h for h in payload["data"]["hits"])
        assert all(h["passage_id"] for h in payload["data"]["hits"])
        for hit in payload["data"]["hits"]:
            assert hit["passage_snippet"]
            contents = await server.read_resource(hit["uri"])
            resource = json.loads(contents[0].content)["data"]
            assert resource["found"]
            assert resource["chunk_id"] == hit["chunk_id"]

    asyncio.run(_run())


def test_passage_tokens_config(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[chunking]\npassage_tokens = 120\n", encoding="utf-8")
    cfg = load_config(config_path=cfg_file, store_dir=tmp_path / "store")
    assert cfg.chunking.passage_tokens == 120
    other = load_config(store_dir=tmp_path / "store2")
    assert other.chunking.passage_tokens == 200
    assert cfg.chunker_fingerprint() != other.chunker_fingerprint()
    bad = tmp_path / "bad.toml"
    bad.write_text("[chunking]\npassage_tokens = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="passage_tokens"):
        load_config(config_path=bad, store_dir=tmp_path / "s3")
