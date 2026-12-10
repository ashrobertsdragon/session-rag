"""Tests for presentation modes and response-wide token budgets."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from session_rag.chunking import TokenCounter, get_token_counter
from session_rag.cli import main as cli_main
from session_rag.config import AppConfig
from session_rag.eval import build_eval_catalog, load_eval_set
from session_rag.mcp_server import create_mcp_server
from session_rag.presentation import (
    apply_budget,
    hit_stub,
    present_hits,
    project_hit,
    rendered_cost,
)
from session_rag.retriever import ProjectReader


def _hit(i: int) -> dict[str, Any]:
    return {
        "chunk_id": f"c{i}",
        "uri": f"session-rag://s/chunks/c{i}",
        "score": 1.0 / (i + 1),
        "project_slug": "s",
        "snippet": f"snippet body {i} with several words to spend tokens",
        "text": f"full text {i} " + "word " * 40,
    }


def test_counter_name_reports_backend() -> None:
    assert get_token_counter().name in ("cl100k_base", "heuristic-4char")


def test_project_hit_compact_drops_text_keeps_provenance() -> None:
    item = _hit(0)
    item["child_chunks"] = [{"chunk_id": "kid", "snippet": "long snippet here"}]
    compact = project_hit(item, "compact")
    assert "snippet" not in compact
    assert "text" not in compact
    assert compact["uri"] == item["uri"]
    assert compact["chunk_id"] == "c0"
    assert compact["child_chunks"] == [{"chunk_id": "kid", "uri": "session-rag://s/chunks/kid"}]
    assert project_hit(item, "snippet") == item
    assert project_hit(item, "full") == item
    with pytest.raises(ValueError, match="presentation mode"):
        project_hit(item, "verbose")


def test_apply_budget_packs_prefix_and_stubs_rest() -> None:
    counter = TokenCounter()
    items = [_hit(0), _hit(1), _hit(2)]
    both_cost = rendered_cost(items[0], counter) + rendered_cost(items[1], counter)
    stub_cost = rendered_cost(hit_stub(items[2], 0), counter)
    budget = both_cost + stub_cost + 8
    shown, report = apply_budget(items, budget, counter)
    assert [s.get("truncated", False) for s in shown] == [False, False, True]
    assert shown[2]["uri"] == items[2]["uri"]
    assert shown[2]["chunk_id"] == "c2"
    assert "snippet" not in shown[2]
    assert shown[2]["omitted_tokens_estimate"] == rendered_cost(items[2], counter)
    assert report["returned_full"] == 2
    assert report["returned_stub"] == 1
    assert report["max_tokens"] == budget
    assert report["over_budget"] is False
    assert report["used_tokens_estimate"] <= budget


def test_apply_budget_tiny_budget_still_returns_stubs() -> None:
    counter = TokenCounter()
    shown, report = apply_budget([_hit(0), _hit(1)], 1, counter)
    assert len(shown) == 2
    assert all(s["truncated"] for s in shown)
    assert all(s["uri"] for s in shown)
    assert report["returned_full"] == 0
    assert report["over_budget"] is True
    with pytest.raises(ValueError, match="max_tokens"):
        apply_budget([_hit(0)], 0, counter)


def test_hit_stub_keeps_ids_only() -> None:
    stub = hit_stub(_hit(3), 99)
    assert stub["truncated"] is True
    assert stub["omitted_tokens_estimate"] == 99
    assert stub["chunk_id"] == "c3"
    assert "text" not in stub and "snippet" not in stub


def test_present_hits_reports_without_budget() -> None:
    counter = TokenCounter()
    shown, report = present_hits([_hit(0)], "compact", None, counter)
    assert "text" not in shown[0]
    assert report["mode"] == "compact"
    assert report["used_tokens_estimate"] > 0
    assert "max_tokens" not in report


def _eval_cfg(tmp_path: Path) -> tuple[AppConfig, str]:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("history_retrieval_v1")
    build_eval_catalog(eval_set, cfg)
    return cfg, eval_set.project_slug


def _payload(result: Any) -> dict[str, Any]:
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict) and structured:
        return structured
    blocks = getattr(result, "content", [])
    return json.loads(blocks[0].text)


def test_mcp_search_presentation_modes(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        compact = _payload(
            await server.call_tool(
                "search_project_history",
                {"query": "cache", "project_path": slug, "presentation": "compact"},
            )
        )
        full = _payload(
            await server.call_tool(
                "search_project_history",
                {"query": "cache", "project_path": slug, "presentation": "full"},
            )
        )
        budgeted = _payload(
            await server.call_tool(
                "search_project_history",
                {"query": "cache", "project_path": slug, "limit": 5, "max_tokens": 120},
            )
        )
        return compact, full, budgeted

    compact, full, budgeted = asyncio.run(_run())
    assert compact["data"]["hits"]
    assert all("text" not in h and "snippet" not in h for h in compact["data"]["hits"])
    assert all(h["uri"] for h in compact["data"]["hits"])
    assert compact["data"]["presentation"]["mode"] == "compact"
    assert all(h["text"] for h in full["data"]["hits"])
    assert full["data"]["presentation"]["mode"] == "full"
    flags = [h.get("truncated", False) for h in budgeted["data"]["hits"]]
    assert any(flags)
    assert len(budgeted["data"]["hits"]) == budgeted["data"]["hit_count"]
    assert budgeted["data"]["presentation"]["max_tokens"] == 120
    assert budgeted["data"]["presentation"]["returned_stub"] >= 1


def test_mcp_search_rejects_bad_presentation(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> None:
        with pytest.raises(Exception, match="presentation"):
            await server.call_tool(
                "search_project_history",
                {"query": "cache", "project_path": slug, "presentation": "verbose"},
            )

    asyncio.run(_run())


def test_mcp_turns_budget_stubs_with_uris(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    _, sessions = ProjectReader(cfg).list_sessions(slug)
    uid = sessions[0]["session_uid"]
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> dict[str, Any]:
        return _payload(
            await server.call_tool(
                "get_session_turns",
                {"session_uid": uid, "project_path": slug, "max_tokens": 100},
            )
        )

    data = asyncio.run(_run())["data"]
    assert data["found"] is True
    assert data["presentation"]["max_tokens"] == 100
    stubs = [t for t in data["turns"] if t.get("truncated")]
    assert stubs
    for stub in stubs:
        assert stub["uri"].startswith(f"session-rag://{slug}/sessions/")
        assert "/turns/" in stub["uri"]
        assert "text" not in stub


def test_cli_query_json_budget(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    rc = cli_main(
        [
            "--store-dir",
            str(cfg.store_dir),
            "query",
            "cache",
            "--project",
            slug,
            "--format",
            "json",
            "--presentation",
            "compact",
            "--max-tokens",
            "120",
            "--limit",
            "5",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["presentation"]["mode"] == "compact"
    assert out["hits"]
    assert any(h.get("truncated") for h in out["hits"])
