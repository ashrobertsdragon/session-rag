"""Deterministic project activity graph built from normalized catalog metadata."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable, Mapping

from session_rag.models import (
    VALID_GRAPH_DIRECTIONS,
    VALID_GRAPH_NODE_TYPES,
    VALID_GRAPH_RELATIONS,
    ArtifactRecord,
    GraphEdge,
    SessionRecord,
)

SPAWNED_SUBAGENT = "spawned_subagent"
ON_BRANCH = "on_branch"
PRODUCED_DURING = "produced_during"


def edge_id(
    source_type: str, source_id: str, relation: str, target_type: str, target_id: str
) -> str:
    key = "\x1f".join((source_type, source_id, relation, target_type, target_id))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def make_edge(
    source_type: str,
    source_id: str,
    relation: str,
    target_type: str,
    target_id: str,
) -> GraphEdge:
    return GraphEdge(
        edge_id=edge_id(source_type, source_id, relation, target_type, target_id),
        source_type=source_type,
        source_id=source_id,
        relation=relation,
        target_type=target_type,
        target_id=target_id,
    )


def build_session_edges(
    session: SessionRecord,
    resolve_session: Callable[[str, str, str], str | None],
) -> list[GraphEdge]:
    edges: list[GraphEdge] = []
    if session.git_branch:
        edges.append(
            make_edge("session", session.session_uid, ON_BRANCH, "branch", session.git_branch)
        )
    if session.is_subagent and session.parent_session_id:
        parent_uid = resolve_session(session.harness, session.profile, session.parent_session_id)
        if parent_uid is not None:
            edges.append(
                make_edge("session", parent_uid, SPAWNED_SUBAGENT, "session", session.session_uid)
            )
    return edges


def build_artifact_edges(
    artifact: ArtifactRecord,
    resolve_session: Callable[[str, str, str], str | None],
) -> list[GraphEdge]:
    if not artifact.session_id:
        return []
    session_uid = resolve_session(artifact.harness, artifact.profile, artifact.session_id)
    if session_uid is None:
        return []
    return [make_edge("artifact", artifact.artifact_uid, PRODUCED_DURING, "session", session_uid)]


def neighbors(
    con: sqlite3.Connection,
    node_type: str,
    node_id: str,
    relations: list[str] | tuple[str, ...] | None = None,
    direction: str = "both",
) -> list[GraphEdge]:
    if node_type not in VALID_GRAPH_NODE_TYPES:
        raise ValueError(
            f"Invalid graph node type {node_type!r}; expected one of {VALID_GRAPH_NODE_TYPES}"
        )
    if direction not in VALID_GRAPH_DIRECTIONS:
        raise ValueError(
            f"Invalid graph direction {direction!r}; expected one of {VALID_GRAPH_DIRECTIONS}"
        )
    wanted = list(relations) if relations else []
    for relation in wanted:
        if relation not in VALID_GRAPH_RELATIONS:
            raise ValueError(
                f"Invalid graph relation {relation!r}; expected one of {VALID_GRAPH_RELATIONS}"
            )
    clauses: list[str] = []
    params: list[str] = []
    if direction in ("out", "both"):
        clauses.append("(source_type = ? AND source_id = ?)")
        params.extend((node_type, node_id))
    if direction in ("in", "both"):
        clauses.append("(target_type = ? AND target_id = ?)")
        params.extend((node_type, node_id))
    sql = (
        "SELECT edge_id, source_type, source_id, relation, target_type, target_id, collected_at "
        f"FROM graph_edges WHERE ({' OR '.join(clauses)})"
    )
    if wanted:
        sql += f" AND relation IN ({','.join('?' for _ in wanted)})"
        params.extend(wanted)
    sql += " ORDER BY relation, source_id, target_id"
    rows = con.execute(sql, params).fetchall()
    return [
        GraphEdge(
            edge_id=str(r["edge_id"]),
            source_type=str(r["source_type"]),
            source_id=str(r["source_id"]),
            relation=str(r["relation"]),
            target_type=str(r["target_type"]),
            target_id=str(r["target_id"]),
            collected_at=r["collected_at"],
        )
        for r in rows
    ]


def _edge_endpoints(edge: GraphEdge, node: tuple[str, str]) -> tuple[str, str] | None:
    if (edge.source_type, edge.source_id) == node:
        return (edge.target_type, edge.target_id)
    if (edge.target_type, edge.target_id) == node:
        return (edge.source_type, edge.source_id)
    return None


def traverse(
    seeds: dict[tuple[str, str], float],
    hops: int,
    neighbors: Callable[[str, str], list[GraphEdge]],
    weights: Mapping[str, float],
    decay: float,
    max_neighbors: int,
    max_nodes: int,
) -> dict[tuple[str, str], float]:
    """Bounded weighted breadth-first traversal from seed nodes.

    Each reached node scores the maximum over all paths of
    ``seed_score * relation_weight * decay`` per hop. Seeds are excluded
    from the result. Neighbor and node caps keep hub nodes from flooding
    the walk; ordering is fully deterministic.
    """
    if hops < 1 or not seeds:
        return {}
    scores: dict[tuple[str, str], float] = {}
    visited = set(seeds)
    frontier = dict(seeds)
    for _ in range(max(hops, 0)):
        if not frontier or len(visited) >= max_nodes:
            break
        nxt: dict[tuple[str, str], float] = {}
        for node in sorted(frontier):
            if len(visited) >= max_nodes:
                break
            node_score = frontier[node]
            edges = neighbors(node[0], node[1])
            edges.sort(
                key=lambda e: (
                    -weights.get(e.relation, 0.0),
                    e.relation,
                    e.source_type,
                    e.source_id,
                    e.target_type,
                    e.target_id,
                )
            )
            for edge in edges[: max(max_neighbors, 0)]:
                other = _edge_endpoints(edge, node)
                if other is None or other in visited:
                    continue
                if len(visited) >= max_nodes:
                    break
                visited.add(other)
                value = node_score * weights.get(edge.relation, 0.0) * decay
                if value > scores.get(other, 0.0):
                    scores[other] = value
                if value > nxt.get(other, 0.0):
                    nxt[other] = value
        frontier = nxt
    return scores
