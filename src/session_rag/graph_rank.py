"""Personalized PageRank scoring over bounded activity-graph subgraphs.

Experimental HippoRAG-style alternative to the breadth-first decay scorer:
collect the seed neighborhood as a weighted undirected subgraph, then run
deterministic power-iteration PageRank personalized on the seed nodes.
Multi-path reinforcement and degree normalization let hub-mediated paths
score below tighter relationships covering the same hop distance.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from session_rag.graph import Node, weighted_neighbors
from session_rag.models import GraphEdge

PPR_MAX_ITER = 50
PPR_TOL = 1e-6


def collect_subgraph(
    seeds: dict[Node, float],
    hops: int,
    neighbors: Callable[[str, str], list[GraphEdge]],
    weights: Mapping[str, float],
    max_neighbors: int,
    max_nodes: int,
) -> dict[Node, dict[Node, float]]:
    """Collect the weighted seed neighborhood as an undirected subgraph."""
    adjacency: dict[Node, dict[Node, float]] = {node: {} for node in seeds}
    if hops < 1 or not seeds:
        return adjacency
    visited = set(seeds)
    frontier = set(seeds)
    for _ in range(hops):
        if not frontier:
            break
        candidates: dict[Node, float] = {}
        edges: list[tuple[Node, Node, float]] = []
        for node in sorted(frontier):
            for other, weight in weighted_neighbors(
                node, neighbors(*node), weights, max_neighbors
            ):
                edges.append((node, other, weight))
                if other not in visited:
                    candidates[other] = max(candidates.get(other, 0.0), weight)
        admitted = sorted(
            candidates, key=lambda node: (-candidates[node], node)
        )
        frontier = set(admitted[: max(0, max_nodes - len(visited))])
        for node in frontier:
            adjacency[node] = {}
        visited.update(frontier)
        for node, other, weight in edges:
            if other in visited and weight > adjacency[node].get(other, 0.0):
                adjacency[node][other] = adjacency[other][node] = weight
    return adjacency


def personalized_pagerank(
    adjacency: Mapping[Node, Mapping[Node, float]],
    personalization: Mapping[Node, float],
    damping: float = 0.85,
    max_iter: int = PPR_MAX_ITER,
    tol: float = PPR_TOL,
) -> dict[Node, float]:
    """Run power-iteration PageRank personalized on the seed nodes."""
    nodes = sorted(adjacency)
    if not nodes:
        return {}
    teleport_mass = {
        node: max(personalization.get(node, 0.0), 0.0) for node in nodes
    }
    total = sum(teleport_mass.values())
    if total <= 0:
        teleport_mass = {node: 1.0 / len(nodes) for node in nodes}
    else:
        teleport_mass = {
            node: mass / total for node, mass in teleport_mass.items()
        }
    out_weight = {
        node: sum(w for w in adjacency[node].values() if w > 0)
        for node in nodes
    }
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
    """Rank non-seed nodes reached from the seeds via PageRank."""
    adjacency = collect_subgraph(
        seeds, hops, neighbors, weights, max_neighbors, max_nodes
    )
    scores = personalized_pagerank(adjacency, seeds, damping=damping)
    return {node: score for node, score in scores.items() if node not in seeds}
