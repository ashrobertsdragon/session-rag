"""Tests for graph-expanded retrieval: traversal, fusion, bounds, plumbing."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from session_rag import retriever as retrieval
from session_rag.config import AppConfig, load_config
from session_rag.entities import build_entity_records, parse_entities_response
from session_rag.graph import GraphEdge, make_edge, traverse
from session_rag.models import (
    ArtifactRecord,
    ChunkRecord,
    SearchFilters,
    SessionRecord,
)
from session_rag.retriever import HybridRetriever, ProjectReader
from session_rag.store import ProjectCatalog

SLUG = "eval-expand"


def _chunk(
    chunk_id: str,
    text: str,
    session_uid: str | None,
    session_id: str | None,
    branch: str | None,
    record_kind: str,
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
        profile="default",
        session_id=session_id,
        parent_session_id=None,
        is_subagent=False,
        agent_role=None,
        title="T",
        git_branch=branch,
        model=None,
        source_path="eval://expand",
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


def _session(uid: str, sid: str, branch: str | None) -> SessionRecord:
    return SessionRecord(
        session_uid=uid,
        harness="muse",
        profile="default",
        session_id=sid,
        record_kind="transcript",
        source_path="eval://expand",
        project_slug=SLUG,
        title=f"quokka {sid}",
        git_branch=branch,
    )


def _seed(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.retriever.graph_max_hops = 2
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(
            _session("muse:default:xa", "xa", "feat"),
            [
                _chunk(
                    "xa-c0",
                    "quokka widget alpha",
                    "muse:default:xa",
                    "xa",
                    "feat",
                    "transcript",
                )
            ],
        )
        catalog.upsert_session(
            _session("muse:default:xc", "xc", "feat"),
            [
                _chunk(
                    "xc-c0",
                    "nebula orbit followup notes",
                    "muse:default:xc",
                    "xc",
                    "feat",
                    "transcript",
                ),
                _chunk(
                    "xc-c1",
                    "related followup tasks",
                    "muse:default:xc",
                    "xc",
                    "feat",
                    "transcript",
                ),
            ],
        )
        catalog.upsert_session(
            _session("muse:default:xd", "xd", "other"),
            [
                _chunk(
                    "xd-c0",
                    "quokka widget delta",
                    "muse:default:xd",
                    "xd",
                    "other",
                    "transcript",
                )
            ],
        )
        catalog.upsert_artifact(
            ArtifactRecord(
                artifact_uid="muse:default:artifact:expand:notes.md",
                harness="muse",
                profile="default",
                record_kind="artifact",
                source_path="eval://expand",
                artifact_name="notes.md",
                project_slug=SLUG,
                session_id="xa",
                content="nebula orbit design notes",
            ),
            [
                _chunk(
                    "ar-c0",
                    "nebula orbit design notes",
                    None,
                    None,
                    None,
                    "artifact",
                    artifact_uid="muse:default:artifact:expand:notes.md",
                ),
                _chunk(
                    "ar-c1",
                    "quokka widget design notes",
                    None,
                    None,
                    None,
                    "artifact",
                    artifact_uid="muse:default:artifact:expand:notes.md",
                ),
            ],
        )
    return cfg


def test_expansion_surfaces_linked_evidence(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    plain = HybridRetriever(cfg).search(
        SLUG, "quokka widget", SearchFilters(), limit=10, mode="fts5"
    )
    assert {h.chunk_id for h in plain} == {"xa-c0", "xd-c0", "ar-c1"}
    expanded = HybridRetriever(cfg).search(
        SLUG,
        "quokka widget",
        SearchFilters(),
        limit=10,
        mode="fts5",
        expand_graph=True,
    )
    by_id = {h.chunk_id: h for h in expanded}
    assert {"xa-c0", "xd-c0", "ar-c1"} <= set(by_id)
    assert by_id["ar-c0"].source == "graph"
    assert by_id["xc-c0"].source == "graph"
    assert by_id["xc-c1"].source == "graph"
    assert by_id["ar-c1"].source == "fts5"


def test_expansion_off_by_default_and_overridable(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    assert cfg.retriever.graph_expansion is False
    cfg.retriever.graph_expansion = True
    expanded = HybridRetriever(cfg).search(
        SLUG, "quokka widget", SearchFilters(), limit=10, mode="fts5"
    )
    assert "ar-c0" in {h.chunk_id for h in expanded}
    cfg.retriever.graph_expansion = False
    plain = HybridRetriever(cfg).search(
        SLUG,
        "quokka widget",
        SearchFilters(),
        limit=10,
        mode="fts5",
        expand_graph=False,
    )
    assert "ar-c0" not in {h.chunk_id for h in plain}


def test_hops_bound_excludes_two_hop_nodes(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    cfg.retriever.graph_max_hops = 1
    expanded = HybridRetriever(cfg).search(
        SLUG,
        "quokka widget",
        SearchFilters(),
        limit=10,
        mode="fts5",
        expand_graph=True,
    )
    ids = {h.chunk_id for h in expanded}
    assert "ar-c0" in ids
    assert "xc-c0" not in ids
    assert "xc-c1" not in ids


def test_temporal_order_skips_expansion(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    hits = HybridRetriever(cfg).search(
        SLUG,
        "quokka widget",
        SearchFilters(order="newest"),
        limit=10,
        mode="fts5",
        expand_graph=True,
    )
    assert all("graph" not in h.source for h in hits)


def test_expansion_respects_view_filters(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    hits = HybridRetriever(cfg).search(
        SLUG,
        "quokka widget",
        SearchFilters(exclude_sessions=["xc"]),
        limit=10,
        mode="fts5",
        expand_graph=True,
    )
    ids = {h.chunk_id for h in hits}
    assert "xc-c0" not in ids and "xc-c1" not in ids
    assert "ar-c0" in ids


def test_search_reuses_one_read_only_catalog_for_ranking_children_and_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _seed(tmp_path)
    opened: list[str] = []

    class MeasuredCatalog(ProjectCatalog):
        def __init__(
            self, directory: Path, slug: str, *, read_only: bool = False
        ) -> None:
            super().__init__(directory, slug, read_only=read_only)
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                self.con.execute("CREATE TABLE writes_must_fail (n INT)")
            opened.append(slug)

    monkeypatch.setattr(retrieval, "ProjectCatalog", MeasuredCatalog)
    reader = ProjectReader(cfg)
    _, hits = reader.search_history(
        SLUG, "quokka widget", mode="fts5", expand_graph=True
    )
    assert any(hit.source == "graph" for hit in hits)
    assert opened == [SLUG]
    opened.clear()
    _, hits = reader.search_history(
        SLUG, "quokka", level="session", mode="fts5"
    )
    assert len(hits) >= 2 and any(hit.child_chunks for hit in hits)
    assert opened == [SLUG]


def test_ppr_graph_leg_ranks_seed_owners_before_reached_owners(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.retriever.graph_ranker = "ppr"
    cfg.retriever.graph_max_hops = 2
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        for sid, texts in (
            ("seed", ["quokka evidence", "seed context"]),
            ("reached", ["reached context"]),
        ):
            uid = f"muse:default:{sid}"
            catalog.upsert_session(
                _session(uid, sid, "feat"),
                [
                    _chunk(f"{sid}-{i}", text, uid, sid, "feat", "transcript")
                    for i, text in enumerate(texts)
                ],
            )
    hits = HybridRetriever(cfg).search(
        SLUG, "quokka", SearchFilters(), expand_graph=True
    )
    assert [hit.chunk_id for hit in hits if hit.source == "graph"] == [
        "seed-1",
        "reached-0",
    ]


def test_entity_expansion_applies_filters_and_exclusions_before_limit(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    excluded = [f"excluded-{i}" for i in range(6)]
    wrong_model = [f"model-{i}" for i in range(6)]
    draft = parse_entities_response(
        '{"entities":[{"type":"symbol","name":"Widget"}]}', 4, 4
    )
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        for sid in ["seed", *excluded, *wrong_model, "target"]:
            uid = f"muse:default:{sid}"
            chunk = _chunk(sid, f"evidence {sid}", uid, sid, None, "transcript")
            chunk.model = "wrong" if sid in wrong_model else "right"
            catalog.upsert_session(_session(uid, sid, None), [chunk])
            catalog.insert_entities(
                *build_entity_records(
                    draft, chunk, "version", chunk.collected_at
                )
            )
    hits = HybridRetriever(cfg).search(
        SLUG,
        "seed",
        SearchFilters(models=["right"], exclude_sessions=excluded),
        expand_graph=True,
    )
    assert [hit.chunk_id for hit in hits] == ["seed", "target"]
    assert hits[-1].source == "graph"


def test_passage_level_expands(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    hits = HybridRetriever(cfg).search(
        SLUG,
        "quokka widget",
        SearchFilters(),
        limit=10,
        mode="fts5",
        level="passage",
        expand_graph=True,
    )
    assert "ar-c0" in {h.chunk_id for h in hits}


def test_session_level_skips_expansion(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    hits = HybridRetriever(cfg).search(
        SLUG,
        "quokka",
        SearchFilters(),
        limit=10,
        mode="fts5",
        level="session",
        expand_graph=True,
    )
    assert hits
    assert all("graph" not in h.source for h in hits)


def _neighbors_fn(
    adj: dict[tuple[str, str], list[GraphEdge]],
) -> Callable[[str, str], list[GraphEdge]]:
    def _neighbors(node_type: str, node_id: str) -> list[GraphEdge]:
        return list(adj.get((node_type, node_id), []))

    return _neighbors


def test_traverse_uses_best_path_at_each_hop_even_when_budget_is_full() -> None:
    root = ("session", "root")
    indirect = ("session", "indirect")
    target = ("session", "target")
    adj = {
        root: [
            make_edge(*root, "weak", *target),
            make_edge(*root, "strong", *indirect),
        ],
        indirect: [make_edge(*indirect, "strong", *target)],
    }
    result = traverse(
        {root: 1.0},
        2,
        _neighbors_fn(adj),
        {"weak": 0.1, "strong": 0.9},
        1.0,
        5,
        3,
    )
    assert result[target] == pytest.approx(0.81)


def test_traverse_admits_best_candidate_across_frontier_and_skips_disabled_edges() -> (
    None
):
    first, second = ("session", "a"), ("session", "b")
    weak, strong, disabled = (
        ("session", "weak"),
        ("session", "strong"),
        ("session", "disabled"),
    )
    adj = {
        first: [
            make_edge(*first, "active", *weak),
            make_edge(*first, "off", *disabled),
        ],
        second: [make_edge(*second, "active", *strong)],
    }
    result = traverse(
        {first: 0.1, second: 1.0},
        1,
        _neighbors_fn(adj),
        {"active": 1},
        1.0,
        5,
        3,
    )
    assert result == {strong: 1.0}


def test_traverse_scores_weights_and_decay() -> None:
    adj = {
        ("session", "a"): [
            make_edge("session", "a", "spawned_subagent", "session", "b"),
            make_edge("session", "a", "on_branch", "branch", "f"),
        ],
        ("branch", "f"): [
            make_edge("session", "c", "on_branch", "branch", "f")
        ],
    }
    weights = {"spawned_subagent": 1.0, "on_branch": 0.3}
    one = traverse(
        {("session", "a"): 2.0}, 1, _neighbors_fn(adj), weights, 0.5, 25, 200
    )
    assert one == {("session", "b"): 1.0, ("branch", "f"): 0.3}
    two = traverse(
        {("session", "a"): 2.0}, 2, _neighbors_fn(adj), weights, 0.5, 25, 200
    )
    assert two[("session", "c")] == pytest.approx(0.045)


def test_traverse_caps_cycles_and_seeds() -> None:
    adj = {
        ("session", "a"): [
            make_edge("session", "a", "on_branch", "branch", "f")
        ],
        ("branch", "f"): [
            make_edge("session", "a", "on_branch", "branch", "f")
        ],
    }
    weights = {"on_branch": 1.0}
    out = traverse(
        {("session", "a"): 1.0}, 2, _neighbors_fn(adj), weights, 1.0, 25, 200
    )
    assert out == {("branch", "f"): 1.0}
    hub = [(f"s{i:02d}") for i in range(10)]
    adj_hub = {
        ("branch", "hub"): [
            make_edge("session", sid, "on_branch", "branch", "hub")
            for sid in hub
        ]
    }
    capped = traverse(
        {("branch", "hub"): 1.0},
        1,
        _neighbors_fn(adj_hub),
        weights,
        1.0,
        3,
        200,
    )
    assert len(capped) == 3
    tiny = traverse(
        {("branch", "hub"): 1.0}, 2, _neighbors_fn(adj_hub), weights, 1.0, 25, 2
    )
    assert len(tiny) <= 1
    assert traverse({}, 2, _neighbors_fn(adj), weights, 0.5, 25, 200) == {}
    assert (
        traverse(
            {("session", "a"): 1.0},
            0,
            _neighbors_fn(adj),
            weights,
            0.5,
            25,
            200,
        )
        == {}
    )


def test_graph_config_parse_and_validate(tmp_path: Path) -> None:
    cfg_file = tmp_path / "g.toml"
    cfg_file.write_text(
        "[retriever]\ngraph_expansion = true\ngraph_max_hops = 2\n"
        "graph_relation_weights = { spawned_subagent = 0.5 }\n",
        encoding="utf-8",
    )
    cfg = load_config(config_path=cfg_file, store_dir=tmp_path / "store")
    assert cfg.retriever.graph_expansion is True
    assert cfg.retriever.graph_relation_weights["spawned_subagent"] == 0.5
    assert cfg.retriever.graph_relation_weights["on_branch"] == 0.3
    for body, match in [
        ("[retriever]\ngraph_max_hops = 3\n", "graph_max_hops"),
        ("[retriever]\ngraph_hop_decay = 2.0\n", "graph_hop_decay"),
        ("[retriever]\ngraph_weight = -1.0\n", "graph_weight"),
        ("[retriever]\ngraph_max_seeds = 0\n", "graph_max_seeds"),
        (
            "[retriever]\ngraph_relation_weights = { on_branch = -1.0 }\n",
            "graph_relation_weights",
        ),
    ]:
        bad = tmp_path / f"bad-{match}.toml"
        bad.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            load_config(config_path=bad, store_dir=tmp_path / f"s-{match}")


def test_mcp_expand_graph_param(tmp_path: Path) -> None:
    from session_rag.mcp_server import create_mcp_server

    cfg = _seed(tmp_path)
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> dict[str, Any]:
        result = await server.call_tool(
            "search_project_history",
            {
                "query": "quokka widget",
                "project_path": SLUG,
                "limit": 10,
                "expand_graph": True,
            },
        )
        structured = getattr(result, "structured_content", None)
        if isinstance(structured, dict) and structured:
            return structured
        return json.loads(result.content[0].text)

    data = asyncio.run(_run())["data"]
    assert "ar-c0" in {h["chunk_id"] for h in data["hits"]}
