"""Deterministic project activity graph.

Built from normalized catalog metadata.
"""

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

type Node = tuple[str, str]


def edge_id(
    source_type: str,
    source_id: str,
    relation: str,
    target_type: str,
    target_id: str,
) -> str:
    """Build a stable edge ID from its endpoints."""
    key = "\x1f".join(
        (source_type, source_id, relation, target_type, target_id)
    )
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def make_edge(
    source_type: str,
    source_id: str,
    relation: str,
    target_type: str,
    target_id: str,
) -> GraphEdge:
    """Build a GraphEdge with a deterministic ID."""
    return GraphEdge(
        edge_id=edge_id(
            source_type, source_id, relation, target_type, target_id
        ),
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
    """Build branch and subagent edges for a session."""
    edges: list[GraphEdge] = []
    if session.git_branch:
        edges.append(
            make_edge(
                "session",
                session.session_uid,
                ON_BRANCH,
                "branch",
                session.git_branch,
            )
        )
    if session.is_subagent and session.parent_session_id:
        parent_uid = resolve_session(
            session.harness, session.profile, session.parent_session_id
        )
        if parent_uid is not None:
            edges.append(
                make_edge(
                    "session",
                    parent_uid,
                    SPAWNED_SUBAGENT,
                    "session",
                    session.session_uid,
                )
            )
    return edges


def build_artifact_edges(
    artifact: ArtifactRecord,
    resolve_session: Callable[[str, str, str], str | None],
) -> list[GraphEdge]:
    """Build the produced-during edge for an artifact."""
    if not artifact.session_id:
        return []
    session_uid = resolve_session(
        artifact.harness, artifact.profile, artifact.session_id
    )
    if session_uid is None:
        return []
    return [
        make_edge(
            "artifact",
            artifact.artifact_uid,
            PRODUCED_DURING,
            "session",
            session_uid,
        )
    ]


def neighbors(
    con: sqlite3.Connection,
    node_type: str,
    node_id: str,
    relations: list[str] | tuple[str, ...] | None = None,
    direction: str = "both",
) -> list[GraphEdge]:
    """Fetch a node's adjacent edges by direction and relation."""
    if node_type not in VALID_GRAPH_NODE_TYPES:
        raise ValueError(
            f"Invalid graph node type {node_type!r}; "
            f"expected one of {VALID_GRAPH_NODE_TYPES}"
        )
    if direction not in VALID_GRAPH_DIRECTIONS:
        raise ValueError(
            f"Invalid graph direction {direction!r}; "
            f"expected one of {VALID_GRAPH_DIRECTIONS}"
        )
    wanted = list(relations) if relations else []
    for relation in wanted:
        if relation not in VALID_GRAPH_RELATIONS:
            raise ValueError(
                f"Invalid graph relation {relation!r}; "
                f"expected one of {VALID_GRAPH_RELATIONS}"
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
        "SELECT edge_id, source_type, source_id, relation, "
        "target_type, target_id, collected_at "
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


def _edge_endpoints(edge: GraphEdge, node: Node) -> Node | None:
    if (edge.source_type, edge.source_id) == node:
        return (edge.target_type, edge.target_id)
    if (edge.target_type, edge.target_id) == node:
        return (edge.source_type, edge.source_id)
    return None


def weighted_neighbors(
    node: Node, edges: list[GraphEdge], weights: Mapping[str, float], limit: int
) -> list[tuple[Node, float]]:
    """Rank adjacent nodes by best relation weight."""
    by_node: dict[Node, float] = {}
    for edge in edges:
        other = _edge_endpoints(edge, node)
        weight = weights.get(edge.relation, 0.0)
        if (
            other is not None
            and other != node
            and weight > by_node.get(other, 0.0)
        ):
            by_node[other] = weight
    return sorted(by_node.items(), key=lambda entry: (-entry[1], entry[0]))[
        : max(limit, 0)
    ]


def traverse(
    seeds: dict[Node, float],
    hops: int,
    neighbors: Callable[[str, str], list[GraphEdge]],
    weights: Mapping[str, float],
    decay: float,
    max_neighbors: int,
    max_nodes: int,
) -> dict[Node, float]:
    """Bounded weighted breadth-first traversal from seed nodes.

    Each reached node scores the maximum over all paths of
    ``seed_score * relation_weight * decay`` per hop. Seeds are excluded
    from the result. Neighbor and node caps keep hub nodes from flooding
    the walk; ordering is fully deterministic.
    """
    if hops < 1 or not seeds:
        return {}
    scores: dict[Node, float] = {}
    admitted = set(seeds)
    frontier = dict(seeds)
    for _ in range(hops):
        if not frontier:
            break
        candidates: dict[Node, float] = {}
        for node, node_score in frontier.items():
            for other, weight in weighted_neighbors(
                node, neighbors(*node), weights, max_neighbors
            ):
                value = node_score * weight * decay
                if value > candidates.get(other, 0.0):
                    candidates[other] = value
        new_nodes = sorted(
            candidates.keys() - admitted,
            key=lambda node: (-candidates[node], node),
        )
        admitted.update(new_nodes[: max(0, max_nodes - len(admitted))])
        frontier = {
            node: score
            for node, score in candidates.items()
            if node in admitted
        }
        for node, score in frontier.items():
            if node not in seeds and score > scores.get(node, 0.0):
                scores[node] = score
    return scores
