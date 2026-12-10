"""Deterministic project activity graph built from normalized catalog metadata."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable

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
