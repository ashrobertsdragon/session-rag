"""Personalized PageRank scoring over bounded activity-graph subgraphs.

Experimental HippoRAG-style alternative to the breadth-first decay scorer:
collect the seed neighborhood as a weighted undirected subgraph, then run
deterministic power-iteration PageRank personalized on the seed nodes.
Multi-path reinforcement and degree normalization let hub-mediated paths
score below tighter relationships covering the same hop distance.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from session_rag.models import GraphEdge

Node = tuple[str, str]

PPR_MAX_ITER = 50
PPR_TOL = 1e-6


def _other_end(edge: GraphEdge, node: Node) -> Node | None:
    source = (edge.source_type, edge.source_id)
    target = (edge.target_type, edge.target_id)
    if source == node:
        return target
    if target == node:
        return source
    return None


def collect_subgraph(
    seeds: dict[Node, float],
    hops: int,
    neighbors: Callable[[str, str], list[GraphEdge]],
    weights: Mapping[str, float],
    max_neighbors: int,
    max_nodes: int,
) -> dict[Node, dict[Node, float]]:
    adjacency: dict[Node, dict[Node, float]] = {node: {} for node in seeds}
    if hops < 1 or not seeds:
        return adjacency
    visited = set(seeds)
    frontier = set(seeds)
    for _ in range(max(hops, 0)):
        if not frontier or len(visited) >= max_nodes:
            break
        nxt: set[Node] = set()
        for node in sorted(frontier):
            if len(visited) >= max_nodes:
                break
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
                other = _other_end(edge, node)
                if other is None:
                    continue
                weight = weights.get(edge.relation, 0.0)
                if other not in visited:
                    if len(visited) >= max_nodes:
                        break
                    visited.add(other)
                    adjacency.setdefault(other, {})
                    nxt.add(other)
                if weight <= 0:
                    continue
                current = adjacency.setdefault(node, {})
                if weight > current.get(other, 0.0):
                    current[other] = weight
                    adjacency.setdefault(other, {})[node] = max(
                        weight, adjacency.setdefault(other, {}).get(node, 0.0)
                    )
        frontier = nxt
    return adjacency


def personalized_pagerank(
    adjacency: Mapping[Node, Mapping[Node, float]],
    personalization: Mapping[Node, float],
    damping: float = 0.85,
    max_iter: int = PPR_MAX_ITER,
    tol: float = PPR_TOL,
) -> dict[Node, float]:
    nodes = sorted(adjacency)
    if not nodes:
        return {}
    teleport_mass = {node: max(personalization.get(node, 0.0), 0.0) for node in nodes}
    total = sum(teleport_mass.values())
    if total <= 0:
        teleport_mass = {node: 1.0 / len(nodes) for node in nodes}
    else:
        teleport_mass = {node: mass / total for node, mass in teleport_mass.items()}
    out_weight = {node: sum(w for w in adjacency[node].values() if w > 0) for node in nodes}
    inbound: dict[Node, list[tuple[Node, float]]] = {node: [] for node in nodes}
    for src in nodes:
        if out_weight[src] <= 0:
            continue
        for dst, w in adjacency[src].items():
            if w > 0 and dst in inbound:
                inbound[dst].append((src, w / out_weight[src]))
    scores = dict(teleport_mass)
    for _ in range(max(max_iter, 1)):
        dangling = sum(scores[node] for node in nodes if out_weight[node] <= 0)
        updated: dict[Node, float] = {}
        for node in nodes:
            rank = sum(scores[src] * frac for src, frac in inbound[node])
            updated[node] = (1.0 - damping) * teleport_mass[node] + damping * (
                rank + dangling * teleport_mass[node]
            )
        delta = sum(abs(updated[node] - scores[node]) for node in nodes)
        scores = updated
        if delta < tol:
            break
    return scores


def rank_reached(
    seeds: dict[Node, float],
    hops: int,
    neighbors: Callable[[str, str], list[GraphEdge]],
    weights: Mapping[str, float],
    max_neighbors: int,
    max_nodes: int,
    damping: float = 0.85,
) -> dict[Node, float]:
    adjacency = collect_subgraph(seeds, hops, neighbors, weights, max_neighbors, max_nodes)
    scores = personalized_pagerank(adjacency, seeds, damping=damping)
    return {node: score for node, score in scores.items() if node not in seeds}
