"""Tests for Personalized PageRank graph scoring: math, bounds, wiring."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from session_rag.config import AppConfig, load_config
from session_rag.graph import make_edge, traverse
from session_rag.graph_rank import (
    Node,
    collect_subgraph,
    personalized_pagerank,
    rank_reached,
)
from session_rag.models import ChunkRecord, SearchFilters, SessionRecord
from session_rag.retriever import HybridRetriever

SLUG = "eval-ppr"


def _neighbors_factory(edges) -> Callable[[str, str], list[Any]]:
    index: dict[Node, list] = {}
    for edge in edges:
        index.setdefault((edge.source_type, edge.source_id), []).append(edge)
        index.setdefault((edge.target_type, edge.target_id), []).append(edge)

    def neighbors(node_type: str, node_id: str) -> list[Any]:
        return list(index.get((node_type, node_id), []))

    return neighbors


def _hub_fixture() -> tuple[
    Node, dict[str, float], Callable[[str, str], list[Any]]
]:
    seed: Node = ("session", "s")
    edges = [
        make_edge("session", "s", "on_branch", "branch", "hub"),
        make_edge("session", "s", "on_branch", "branch", "quiet"),
        make_edge("session", "a", "on_branch", "branch", "quiet"),
        make_edge("session", "y", "on_branch", "branch", "quiet"),
        make_edge("session", "a", "spawned_subagent", "session", "y"),
        make_edge("session", "x", "on_branch", "branch", "hub"),
    ]
    for n in range(10):
        edges.append(
            make_edge("session", f"leaf{n}", "on_branch", "branch", "hub")
        )
    weights = {"on_branch": 1.0, "spawned_subagent": 1.0}
    return seed, weights, _neighbors_factory(edges)


def test_ppr_seed_ranks_first_and_sums_to_one() -> None:
    seed, weights, neighbors = _hub_fixture()
    adjacency = collect_subgraph({seed: 1.0}, 2, neighbors, weights, 25, 200)
    assert len(adjacency) > 5
    scores = personalized_pagerank(adjacency, {seed: 1.0})
    assert scores[seed] > scores[("session", "x")]
    assert scores[seed] > scores[("session", "leaf0")]
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(v >= 0 for v in scores.values())


def test_ppr_is_deterministic() -> None:
    seed, weights, neighbors = _hub_fixture()
    first = rank_reached({seed: 1.0}, 2, neighbors, weights, 25, 200)
    second = rank_reached({seed: 1.0}, 2, neighbors, weights, 25, 200)
    assert first == second


def test_ppr_downranks_hub_paths_where_bfs_ties() -> None:
    seed, weights, neighbors = _hub_fixture()
    bfs = traverse({seed: 1.0}, 2, neighbors, weights, 1.0, 25, 200)
    assert bfs[("session", "x")] == pytest.approx(bfs[("session", "y")])
    ppr = rank_reached({seed: 1.0}, 2, neighbors, weights, 25, 200)
    assert ppr[("session", "y")] > ppr[("session", "x")]
    assert ppr[("session", "leaf0")] == pytest.approx(ppr[("session", "x")])


def test_ppr_handles_singleton_and_dangling_nodes() -> None:
    solo: Node = ("session", "solo")
    scores = personalized_pagerank({solo: {}}, {solo: 1.0})
    assert scores == {solo: pytest.approx(1.0)}
    assert personalized_pagerank({}, {}) == {}
    adjacency = {solo: {("session", "leaf"): 1.0}, ("session", "leaf"): {}}
    scores = personalized_pagerank(adjacency, {solo: 1.0})
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-6)
    assert scores[solo] > scores[("session", "leaf")]


def test_collect_subgraph_respects_caps_and_weights() -> None:
    seed, weights, neighbors = _hub_fixture()
    capped = collect_subgraph({seed: 1.0}, 2, neighbors, weights, 25, 4)
    assert len(capped) <= 4
    assert seed in capped
    zero = collect_subgraph(
        {seed: 1.0},
        2,
        neighbors,
        {"on_branch": 0.0, "spawned_subagent": 1.0},
        25,
        200,
    )
    assert zero[seed] == {}
    assert rank_reached({}, 2, neighbors, weights, 25, 200) == {}


def test_rank_reached_excludes_seeds() -> None:
    seed, weights, neighbors = _hub_fixture()
    ranked = rank_reached({seed: 1.0}, 2, neighbors, weights, 25, 200)
    assert seed not in ranked
    assert ("session", "y") in ranked


def test_disabled_edge_does_not_use_pagerank_node_budget() -> None:
    early, late = ("session", "a"), ("session", "z")
    disabled, reached = ("artifact", "disabled"), ("artifact", "reached")
    neighbors = _neighbors_factory(
        [
            make_edge(*early, "off", *disabled),
            make_edge(*late, "active", *reached),
        ]
    )
    adjacency = collect_subgraph(
        {early: 1, late: 1}, 1, neighbors, {"active": 1}, 5, 3
    )
    assert set(adjacency) == {early, late, reached}
    assert adjacency[late] == {reached: 1.0}


def _chunk(
    chunk_id: str, text: str, uid: str, sid: str, branch: str
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        session_uid=uid,
        artifact_uid=None,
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
        record_kind="transcript",
        harness="muse",
        profile="default",
        session_id=sid,
        parent_session_id=None,
        is_subagent=False,
        agent_role=None,
        title="T",
        git_branch=branch,
        model=None,
        source_path="eval://ppr",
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


def _seed(tmp_path: Path) -> AppConfig:
    from session_rag.store import ProjectCatalog

    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.retriever.graph_max_hops = 2
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(
            SessionRecord(
                session_uid="muse:default:pa",
                harness="muse",
                profile="default",
                session_id="pa",
                record_kind="transcript",
                source_path="eval://ppr",
                project_slug=SLUG,
                title="quokka pa",
                git_branch="feat",
            ),
            [
                _chunk(
                    "pa-c0",
                    "quokka widget alpha",
                    "muse:default:pa",
                    "pa",
                    "feat",
                )
            ],
        )
        catalog.upsert_session(
            SessionRecord(
                session_uid="muse:default:pb",
                harness="muse",
                profile="default",
                session_id="pb",
                record_kind="transcript",
                source_path="eval://ppr",
                project_slug=SLUG,
                title="quokka pb",
                git_branch="feat",
            ),
            [
                _chunk(
                    "pb-c0",
                    "nebula orbit followup notes",
                    "muse:default:pb",
                    "pb",
                    "feat",
                )
            ],
        )
    return cfg


def test_ppr_expansion_returns_graph_hits_deterministically(
    tmp_path: Path,
) -> None:
    cfg = _seed(tmp_path)
    cfg.retriever.graph_expansion = True
    cfg.retriever.graph_ranker = "ppr"
    first = HybridRetriever(cfg).search(
        SLUG,
        "quokka widget",
        SearchFilters(),
        limit=10,
        mode="fts5",
        expand_graph=True,
    )
    by_id = {h.chunk_id: h for h in first}
    assert by_id["pa-c0"].source == "fts5"
    assert by_id["pb-c0"].source == "graph"
    second = HybridRetriever(cfg).search(
        SLUG,
        "quokka widget",
        SearchFilters(),
        limit=10,
        mode="fts5",
        expand_graph=True,
    )
    assert [h.chunk_id for h in first] == [h.chunk_id for h in second]


def test_graph_ranker_config_round_trip_and_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.toml"
    cfg_file.write_text(
        '[retriever]\ngraph_expansion = true\ngraph_ranker = "ppr"\ngraph_ppr_damping = 0.7\n',
        encoding="utf-8",
    )
    cfg = load_config(config_path=cfg_file, store_dir=tmp_path / "store")
    assert cfg.retriever.graph_ranker == "ppr"
    assert cfg.retriever.graph_ppr_damping == 0.7
    for body, match in [
        ('[retriever]\ngraph_ranker = "hits"\n', "graph_ranker"),
        ("[retriever]\ngraph_ppr_damping = 0.0\n", "graph_ppr_damping"),
        ("[retriever]\ngraph_ppr_damping = 1.5\n", "graph_ppr_damping"),
    ]:
        bad = tmp_path / f"bad-{match}.toml"
        bad.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            load_config(config_path=bad, store_dir=tmp_path / "store")
