"""Frozen retrieval evaluation: metrics, eval sets, and runner.

An eval set is a single portable JSON document holding a frozen corpus
(synthetic session-history passages with fixed chunk IDs) plus queries with
graded relevance judgments (qrels). Runs against the same eval set are directly
comparable, so this module is the regression baseline for every retrieval
enhancement: establish scores first, then measure the delta.

Metrics follow the standard IR definitions: recall@k, mean reciprocal rank
(MRR), and normalized discounted cumulative gain (nDCG@k) with logarithmic
position discount ``rel / log2(rank + 1)`` normalized by the ideal (IDCG)
ranking. Queries with no relevant chunks (e.g. unanswerable probes) are
reported but excluded from mean aggregates.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

from session_rag.chunking import get_token_counter
from session_rag.config import AppConfig
from session_rag.filters import timestamp_edge
from session_rag.models import (
    ArtifactRecord,
    ChunkRecord,
    SearchFilters,
    SessionRecord,
    ToolCallSummary,
    TurnRecord,
)
from session_rag.store import ProjectCatalog, ensure_private_dir

logger = logging.getLogger(__name__)

EVAL_SET_RESOURCE_PACKAGE = "session_rag.eval_sets"


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat().replace("+00:00", "Z")


@dataclass(slots=True)
class EvalQuery:
    """One benchmark query with graded relevance judgments."""

    query_id: str
    query: str
    relevant: dict[str, int]
    filters: SearchFilters | None = None
    mode: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalQuery:
        """Build an EvalQuery from a raw mapping."""
        raw_rel = data.get("relevant", {})
        if not isinstance(raw_rel, dict):
            raise ValueError(
                "eval query 'relevant' must be a {result_id: grade} mapping"
            )
        relevant = {str(cid): int(grade) for cid, grade in raw_rel.items()}
        if any(g < 0 for g in relevant.values()):
            raise ValueError("relevance grades must be non-negative")
        filt = None
        raw_filters = data.get("filters")
        if raw_filters is not None and not isinstance(raw_filters, dict):
            raise ValueError("eval query 'filters' must be a mapping")
        if raw_filters:
            filt = SearchFilters(
                **{
                    f.name: raw_filters[f.name]
                    for f in fields(SearchFilters)
                    if f.name in raw_filters
                }
            )
        return cls(
            query_id=str(data["query_id"]),
            query=str(data["query"]),
            relevant=relevant,
            filters=filt,
            mode=data.get("mode"),
        )


@dataclass(slots=True)
class EvalSet:
    """Frozen benchmark corpus and judged queries.

    Corpus passages are grouped by owning session or artifact.
    """

    name: str
    version: int
    description: str
    project_slug: str
    level: str
    sessions: list[dict[str, Any]]
    artifacts: list[dict[str, Any]]
    queries: list[EvalQuery]

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> EvalSet:
        """Build an EvalSet from a raw mapping."""
        return cls(
            name=name,
            version=int(data.get("version", 1)),
            description=str(data.get("description", "")),
            project_slug=str(data.get("project_slug", "eval-history")),
            level=str(data.get("level", "chunk")),
            sessions=list(data.get("sessions", [])),
            artifacts=list(data.get("artifacts", [])),
            queries=[EvalQuery.from_dict(q) for q in data.get("queries", [])],
        )


def load_eval_set(name_or_path: str) -> EvalSet:
    """Load a bundled eval set by name or an eval-set JSON file by path."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        raw = json.loads(candidate.read_text(encoding="utf-8"))
        return EvalSet.from_dict(candidate.stem, raw)
    resource = files(EVAL_SET_RESOURCE_PACKAGE).joinpath(f"{name_or_path}.json")
    if not resource.is_file():
        raise FileNotFoundError(
            f"Unknown eval set {name_or_path!r} (not a file or bundled set)"
        )
    raw = json.loads(resource.read_text(encoding="utf-8"))
    return EvalSet.from_dict(name_or_path, raw)


def _passage_chunk(
    passage: dict[str, Any],
    *,
    owner: SessionRecord | ArtifactRecord,
    chunk_index: int,
    total_chunks: int,
) -> ChunkRecord:
    text = str(passage["text"])
    counter = get_token_counter()
    session = owner if isinstance(owner, SessionRecord) else None
    artifact = owner if isinstance(owner, ArtifactRecord) else None
    return ChunkRecord(
        chunk_id=str(passage["chunk_id"]),
        session_uid=session.session_uid if session else None,
        artifact_uid=artifact.artifact_uid if artifact else None,
        project_slug=owner.project_slug,
        project_root="",
        project_name=owner.project_slug,
        raw_workspace_path=None,
        worktree=None,
        text=text,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        token_count=counter.count(text),
        char_count=len(text),
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        record_kind=owner.record_kind,
        harness=owner.harness,
        profile=owner.profile,
        session_id=owner.session_id,
        parent_session_id=session.parent_session_id if session else None,
        is_subagent=session.is_subagent if session else False,
        agent_role=session.agent_role if session else None,
        title=owner.title,
        git_branch=passage.get(
            "git_branch", session.git_branch if session else None
        ),
        model=passage.get("model", session.model if session else None),
        source_path=owner.source_path,
        artifact_name=artifact.artifact_name if artifact else None,
        turn_start=int(passage.get("turn_start", 0)),
        turn_end=int(passage.get("turn_end", 0)),
        timestamp_start=passage.get("timestamp_start"),
        timestamp_end=passage.get("timestamp_end"),
        has_thinking=False,
        has_tool_calls=bool(passage.get("tool_names")),
        tool_names=list(passage.get("tool_names", [])),
        redaction_count=0,
        collected_at=_utc_now(),
        context_text=str(passage.get("context_text", "") or ""),
        context_version=passage.get("context_version"),
    )


def build_eval_catalog(
    eval_set: EvalSet, cfg: AppConfig, *, include_context: bool = True
) -> Path:
    """Build a fresh per-project catalog from the eval set's frozen corpus.

    ``include_context=False`` strips passage context keys so runs can measure
    the unenriched baseline against the same frozen corpus and qrels.
    """
    if not include_context:
        stripped_sessions = [
            {
                **owner,
                "passages": [
                    {
                        k: v
                        for k, v in p.items()
                        if k not in ("context_text", "context_version")
                    }
                    for p in owner.get("passages", [])
                ],
            }
            for owner in eval_set.sessions
        ]
        stripped_artifacts = [
            {
                **owner,
                "passages": [
                    {
                        k: v
                        for k, v in p.items()
                        if k not in ("context_text", "context_version")
                    }
                    for p in owner.get("passages", [])
                ],
            }
            for owner in eval_set.artifacts
        ]
        eval_set = EvalSet(
            name=eval_set.name,
            version=eval_set.version,
            description=eval_set.description,
            project_slug=eval_set.project_slug,
            level=eval_set.level,
            sessions=stripped_sessions,
            artifacts=stripped_artifacts,
            queries=eval_set.queries,
        )
    proj_dir = cfg.project_dir(eval_set.project_slug)
    ensure_private_dir(proj_dir)
    with ProjectCatalog(proj_dir, eval_set.project_slug) as catalog:
        for owner in eval_set.sessions:
            session = SessionRecord(
                session_uid=str(owner["session_uid"]),
                harness=str(owner.get("harness", "muse")),
                profile=str(owner.get("profile", "default")),
                session_id=str(owner.get("session_id", owner["session_uid"])),
                record_kind=str(owner.get("record_kind", "transcript")),
                source_path="eval://frozen-corpus",
                project_slug=eval_set.project_slug,
                title=owner.get("title"),
                git_branch=owner.get("git_branch"),
                model=owner.get("model"),
                parent_session_id=owner.get("parent_session_id"),
                is_subagent=bool(
                    owner.get(
                        "is_subagent",
                        owner.get("record_kind") == "subagent_transcript",
                    )
                ),
                agent_role=owner.get("agent_role"),
            )
            passages = list(owner.get("passages", []))
            session.started_at = timestamp_edge(
                p.get("timestamp_start") for p in passages
            )
            session.ended_at = timestamp_edge(
                (p.get("timestamp_end") for p in passages), latest=True
            )
            session.turns = [
                TurnRecord(
                    turn_index=idx,
                    role=str(
                        p.get("role", "user" if idx % 2 == 0 else "assistant")
                    ),
                    timestamp=p.get("timestamp_start"),
                    text=str(p.get("text", "")),
                    tool_calls=[
                        ToolCallSummary(tool_name=name)
                        for name in p.get("tool_names", [])
                    ],
                )
                for idx, p in enumerate(passages)
            ]
            chunks = [
                _passage_chunk(
                    p,
                    owner=session,
                    chunk_index=idx,
                    total_chunks=len(passages),
                )
                for idx, p in enumerate(passages)
            ]
            catalog.upsert_session(
                session, chunks, passage_tokens=cfg.chunking.passage_tokens
            )
        for owner in eval_set.artifacts:
            artifact = ArtifactRecord(
                artifact_uid=str(owner["artifact_uid"]),
                harness=str(owner.get("harness", "antigravity")),
                profile=str(owner.get("profile", "default")),
                record_kind=str(owner.get("record_kind", "artifact")),
                source_path="eval://frozen-corpus",
                artifact_name=str(owner.get("artifact_name", "artifact.md")),
                project_slug=eval_set.project_slug,
                session_id=owner.get("session_id"),
                title=owner.get("title"),
                updated_at=owner.get("updated_at"),
                content="\n".join(
                    str(p.get("text", "")) for p in owner.get("passages", [])
                ),
            )
            passages = list(owner.get("passages", []))
            chunks = [
                _passage_chunk(
                    p,
                    owner=artifact,
                    chunk_index=idx,
                    total_chunks=len(passages),
                )
                for idx, p in enumerate(passages)
            ]
            catalog.upsert_artifact(
                artifact, chunks, passage_tokens=cfg.chunking.passage_tokens
            )
        catalog.rebuild_topics()
    return proj_dir


def recall_at_k(
    ranked_ids: list[str], relevant: dict[str, int], k: int
) -> float:
    """Fraction of relevant chunks present in the top-k ranking."""
    if not relevant or k <= 0:
        return 0.0
    retrieved = set(ranked_ids[:k])
    return sum(1 for cid in relevant if cid in retrieved) / len(relevant)


def reciprocal_rank(ranked_ids: list[str], relevant: dict[str, int]) -> float:
    """Inverse rank of the first relevant chunk (0.0 when none is retrieved)."""
    if not relevant:
        return 0.0
    for rank, cid in enumerate(ranked_ids, start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(ranked_ids: list[str], grades: dict[str, int], k: int) -> float:
    """Discounted cumulative gain with log2 position discount."""
    if k <= 0:
        return 0.0
    return sum(
        grades.get(cid, 0) / math.log2(rank + 1)
        for rank, cid in enumerate(ranked_ids[:k], start=1)
    )


def ndcg_at_k(ranked_ids: list[str], grades: dict[str, int], k: int) -> float:
    """DCG normalized by the ideal ranking's DCG (1.0 = perfect ranking)."""
    ideal = dcg_at_k(
        sorted(grades, key=lambda cid: grades[cid], reverse=True), grades, k
    )
    if ideal <= 0:
        return 0.0
    return dcg_at_k(ranked_ids, grades, k) / ideal


def evidence_set_recall(
    ranked_ids: list[str], relevant: dict[str, int], k: int
) -> float:
    """Report multi-hop completeness for the top-k ranking.

    Returns 1.0 when every relevant chunk is retrieved, else 0.0.
    """
    if not relevant or k <= 0:
        return 0.0
    retrieved = set(ranked_ids[:k])
    return 1.0 if all(cid in retrieved for cid in relevant) else 0.0


@dataclass(slots=True)
class EvalQueryResult:
    """Per-query ranking scores and retrieved IDs."""

    query_id: str
    query: str
    ranked_ids: list[str]
    has_relevant: bool
    latency_ms: float
    recall: dict[int, float] = field(default_factory=dict)
    ndcg: dict[int, float] = field(default_factory=dict)
    evidence_set: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return this result as a JSON-ready mapping."""
        return {
            "query_id": self.query_id,
            "query": self.query,
            "has_relevant": self.has_relevant,
            "latency_ms": round(self.latency_ms, 3),
            "mrr": round(self.mrr, 6),
            "recall": {
                str(k): round(v, 6) for k, v in sorted(self.recall.items())
            },
            "ndcg": {str(k): round(v, 6) for k, v in sorted(self.ndcg.items())},
            "evidence_set_recall": {
                str(k): round(v, 6)
                for k, v in sorted(self.evidence_set.items())
            },
            "retrieved": self.ranked_ids,
        }


@dataclass(slots=True)
class EvalReport:
    """Aggregate eval scores across all queries."""

    eval_set: str
    eval_version: int
    mode: str
    limit: int
    k_values: list[int]
    results: list[EvalQueryResult]
    mean_recall: dict[int, float] = field(default_factory=dict)
    mean_ndcg: dict[int, float] = field(default_factory=dict)
    mean_evidence_set: dict[int, float] = field(default_factory=dict)
    mean_mrr: float = 0.0
    mean_latency_ms: float = 0.0
    judged_queries: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return this report as a JSON-ready mapping."""
        return {
            "eval_set": self.eval_set,
            "eval_version": self.eval_version,
            "mode": self.mode,
            "limit": self.limit,
            "k_values": self.k_values,
            "judged_queries": self.judged_queries,
            "total_queries": len(self.results),
            "mean_mrr": round(self.mean_mrr, 6),
            "mean_latency_ms": round(self.mean_latency_ms, 3),
            "mean_recall": {
                str(k): round(v, 6) for k, v in sorted(self.mean_recall.items())
            },
            "mean_ndcg": {
                str(k): round(v, 6) for k, v in sorted(self.mean_ndcg.items())
            },
            "mean_evidence_set_recall": {
                str(k): round(v, 6)
                for k, v in sorted(self.mean_evidence_set.items())
            },
            "queries": [r.to_dict() for r in self.results],
        }


RetrieveFn = Callable[[str, SearchFilters, int, str | None], list[str]]


def run_eval(
    retrieve: RetrieveFn,
    eval_set: EvalSet,
    *,
    k_values: tuple[int, ...] = (5, 10),
    limit: int = 10,
    default_mode: str | None = None,
) -> EvalReport:
    """Execute every eval query and score the rankings.

    Means cover judged queries only.
    """
    results: list[EvalQueryResult] = []
    for q in eval_set.queries:
        t0 = time.perf_counter()
        ranked = retrieve(
            q.query, q.filters or SearchFilters(), limit, q.mode or default_mode
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        judged = bool(q.relevant)
        res = EvalQueryResult(
            query_id=q.query_id,
            query=q.query,
            ranked_ids=list(ranked),
            has_relevant=judged,
            latency_ms=latency_ms,
        )
        if judged:
            res.mrr = reciprocal_rank(ranked, q.relevant)
            for k in k_values:
                res.recall[k] = recall_at_k(ranked, q.relevant, k)
                res.ndcg[k] = ndcg_at_k(ranked, q.relevant, k)
                res.evidence_set[k] = evidence_set_recall(ranked, q.relevant, k)
        results.append(res)

    judged_results = [r for r in results if r.has_relevant]
    report = EvalReport(
        eval_set=eval_set.name,
        eval_version=eval_set.version,
        mode=default_mode or "fts5",
        limit=limit,
        k_values=list(k_values),
        results=results,
        judged_queries=len(judged_results),
        mean_latency_ms=sum(r.latency_ms for r in results)
        / max(1, len(results)),
    )
    if judged_results:
        report.mean_mrr = sum(r.mrr for r in judged_results) / len(
            judged_results
        )
        for k in k_values:
            report.mean_recall[k] = sum(
                r.recall.get(k, 0.0) for r in judged_results
            ) / len(judged_results)
            report.mean_ndcg[k] = sum(
                r.ndcg.get(k, 0.0) for r in judged_results
            ) / len(judged_results)
            report.mean_evidence_set[k] = sum(
                r.evidence_set.get(k, 0.0) for r in judged_results
            ) / len(judged_results)
    return report
