"""Tests for presentation modes and response-wide token budgets."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent
from pydantic import JsonValue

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
from session_rag.store import ProjectCatalog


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
    assert compact["child_chunks"] == [
        {"chunk_id": "kid", "uri": "session-rag://s/chunks/kid"}
    ]
    assert project_hit(item, "snippet") == item
    assert project_hit(item, "full") == item
    with pytest.raises(ValueError, match="presentation mode"):
        project_hit(item, "verbose")


def test_apply_budget_packs_prefix_and_stubs_rest() -> None:
    counter = TokenCounter()
    items = [
        _hit(0),
        {**_hit(1), "text": "word " * 400},
        {**_hit(2), "text": "short"},
    ]
    budget = 235
    shown, report = apply_budget(items, budget, counter)
    assert [s.get("truncated", False) for s in shown] == [False, True]
    assert shown[1]["uri"] == items[1]["uri"]
    assert shown[1]["chunk_id"] == "c1"
    assert "snippet" not in shown[1]
    assert shown[1]["omitted_tokens_estimate"] == rendered_cost(
        items[1], counter
    )
    assert report["returned_full"] == 1
    assert report["returned_stub"] == 1
    assert report["omitted_items"] == 1
    assert report["max_tokens"] == budget
    assert report["over_budget"] is False
    assert report["used_tokens_estimate"] <= budget


def test_apply_budget_tiny_budget_returns_only_metadata() -> None:
    counter = TokenCounter()
    shown, report = apply_budget([_hit(0), _hit(1)], 1, counter)
    assert shown == []
    assert report["returned_full"] == 0
    assert report["returned_stub"] == 0
    assert report["omitted_items"] == 2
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


def _check_serialized_budget(result: CallToolResult) -> dict[str, JsonValue]:
    payload = _payload(result)
    report = payload["data"]["presentation"]
    body = result.content[0]
    assert isinstance(body, TextContent)
    actual_estimate = get_token_counter().count(body.text)
    assert actual_estimate == report["used_tokens_estimate"]
    assert report["over_budget"] == (actual_estimate > report["max_tokens"])
    return payload


def test_mcp_search_presentation_modes(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> tuple[
        dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]
    ]:
        compact = _payload(
            await server.call_tool(
                "search_project_history",
                {
                    "query": "cache",
                    "project_path": slug,
                    "presentation": "compact",
                },
            )
        )
        full = _payload(
            await server.call_tool(
                "search_project_history",
                {
                    "query": "cache",
                    "project_path": slug,
                    "presentation": "full",
                },
            )
        )
        budgeted = _check_serialized_budget(
            await server.call_tool(
                "search_project_history",
                {
                    "query": "cache",
                    "project_path": slug,
                    "limit": 5,
                    "max_tokens": 310,
                },
            )
        )
        tiny = _check_serialized_budget(
            await server.call_tool(
                "search_project_history",
                {
                    "query": "cache",
                    "project_path": slug,
                    "limit": 5,
                    "max_tokens": 1,
                },
            )
        )
        return compact, full, budgeted, tiny

    compact, full, budgeted, tiny = asyncio.run(_run())
    assert compact["data"]["hits"]
    assert all(
        "text" not in h and "snippet" not in h for h in compact["data"]["hits"]
    )
    assert all(h["uri"] for h in compact["data"]["hits"])
    assert compact["data"]["presentation"]["mode"] == "compact"
    assert all(h["text"] for h in full["data"]["hits"])
    assert full["data"]["presentation"]["mode"] == "full"
    flags = [h.get("truncated", False) for h in budgeted["data"]["hits"]]
    assert any(flags)
    assert len(budgeted["data"]["hits"]) == budgeted["data"]["hit_count"]
    assert budgeted["data"]["presentation"]["max_tokens"] == 310
    assert budgeted["data"]["presentation"]["returned_stub"] >= 1
    assert budgeted["data"]["presentation"]["omitted_items"] >= 1
    assert tiny["data"]["hits"] == []
    assert tiny["data"]["hit_count"] == 0
    assert tiny["data"]["presentation"]["over_budget"] is True


def test_mcp_search_rejects_bad_presentation(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> None:
        with pytest.raises(Exception, match="presentation"):
            await server.call_tool(
                "search_project_history",
                {
                    "query": "cache",
                    "project_path": slug,
                    "presentation": "verbose",
                },
            )

    asyncio.run(_run())


def test_mcp_turns_budget_stubs_with_uris(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    _, sessions = ProjectReader(cfg).list_sessions(slug)
    uid = sessions[0]["session_uid"]
    with ProjectCatalog(cfg.project_dir(slug), slug) as catalog:
        catalog.con.execute(
            "UPDATE turns SET text = ? WHERE session_uid = ? AND turn_index = 0",
            ("A long first turn. " * 500, uid),
        )
        catalog.con.commit()
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> dict[str, Any]:
        return _check_serialized_budget(
            await server.call_tool(
                "get_session_turns",
                {"session_uid": uid, "project_path": slug, "max_tokens": 440},
            )
        )

    data = asyncio.run(_run())["data"]
    assert data["found"] is True
    assert data["presentation"]["max_tokens"] == 440
    assert data["presentation"]["returned_full"] == 0
    assert data["presentation"]["omitted_items"] >= 1
    assert data["returned_turns"] == len(data["turns"])
    assert data["truncated"] is True
    stubs = [t for t in data["turns"] if t.get("truncated")]
    assert stubs
    for stub in stubs:
        assert stub["uri"].startswith(f"session-rag://{slug}/sessions/")
        assert "/turns/" in stub["uri"]
        assert "text" not in stub


def test_cli_query_json_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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
            "250",
            "--limit",
            "5",
        ]
    )
    assert rc == 0
    rendered = capsys.readouterr().out
    out = json.loads(rendered)
    assert out["presentation"]["mode"] == "compact"
    assert out["hits"]
    assert any(h.get("truncated") for h in out["hits"])
    assert out["presentation"][
        "used_tokens_estimate"
    ] == get_token_counter().count(rendered)
    assert out["presentation"]["used_tokens_estimate"] <= 250


def test_cli_query_markdown_presentation_and_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    args = [
        "--store-dir",
        str(cfg.store_dir),
        "query",
        "cache",
        "--project",
        slug,
        "--mode",
        "fts5",
    ]
    assert cli_main(args) == 0
    snippet = capsys.readouterr().out
    assert "Fix the pyrefly type warnings" in snippet

    assert cli_main([*args, "--presentation", "compact"]) == 0
    compact = capsys.readouterr().out
    assert "Fix the pyrefly type warnings" not in compact
    assert "session-rag://eval-history/chunks/eval-c1" in compact

    assert cli_main([*args, "--presentation", "full"]) == 0
    full = capsys.readouterr().out
    assert cli_main([*args, "--presentation", "compact", "--full-text"]) == 0
    assert capsys.readouterr().out == full

    assert (
        cli_main([*args, "--presentation", "full", "--max-tokens", "65"]) == 0
    )
    limited = capsys.readouterr().out
    assert get_token_counter().count(limited) <= 65
    assert "(text omitted)" in limited
    assert "due to the token budget" in limited
