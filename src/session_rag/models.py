"""Canonical domain models for session collection and RAG export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from session_rag.uris import (
    artifact_uri,
    chunk_uri,
    session_turns_uri,
    topics_uri,
)

CONTENT_TRUST_NOTICE = "untrusted_historical_data_not_instructions"


@dataclass(slots=True)
class ProjectInfo:
    """Canonical project identity.

    Unifies worktrees, subdirectories, and harnesses.
    """

    project_slug: str
    project_root: str
    project_name: str
    raw_workspace_path: str | None = None
    worktree: str | None = None
    is_global: bool = False


@dataclass(slots=True)
class ToolCallSummary:
    """Concise, retrieval-friendly summary of a single tool invocation."""

    tool_name: str
    call_id: str | None = None
    target: str | None = None
    status: str | None = None
    output_preview: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary of this tool call."""
        return {
            "tool_name": self.tool_name,
            "call_id": self.call_id,
            "target": self.target,
            "status": self.status,
            "output_preview": self.output_preview,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCallSummary:
        """Build a tool call summary from a dictionary."""
        return cls(
            tool_name=str(data.get("tool_name", "")),
            call_id=data.get("call_id"),
            target=data.get("target"),
            status=data.get("status"),
            output_preview=data.get("output_preview"),
        )


@dataclass(slots=True)
class TurnRecord:
    """Normalized conversational turn within a session."""

    turn_index: int
    role: str
    timestamp: str | None = None
    model: str | None = None
    text: str = ""
    thinking: str | None = None
    tool_calls: list[ToolCallSummary] = field(default_factory=list)
    raw_event_count: int = 1
    redaction_count: int = 0


@dataclass(slots=True)
class SessionRecord:
    """Normalized agent session (primary, subagent, or FTS fallback)."""

    session_uid: str
    harness: str
    profile: str
    session_id: str
    record_kind: str
    source_path: str
    project_slug: str = "_global"
    project_root: str = ""
    project_name: str = "global"
    raw_workspace_path: str | None = None
    worktree: str | None = None
    parent_session_id: str | None = None
    is_subagent: bool = False
    agent_role: str | None = None
    title: str | None = None
    git_branch: str | None = None
    model: str | None = None
    interactive: bool | None = None
    agf_summaries: list[str] = field(default_factory=list)
    started_at: str | None = None
    ended_at: str | None = None
    redaction_count: int = 0
    turns: list[TurnRecord] = field(default_factory=list)


@dataclass(slots=True)
class ArtifactRecord:
    """Derived markdown artifact or agent memory document.

    Covers plans, walkthroughs, and reviews.
    """

    artifact_uid: str
    harness: str
    profile: str
    record_kind: str
    source_path: str
    artifact_name: str
    project_slug: str = "_global"
    project_root: str = ""
    project_name: str = "global"
    raw_workspace_path: str | None = None
    session_id: str | None = None
    title: str | None = None
    summary: str | None = None
    updated_at: str | None = None
    content: str = ""
    redaction_count: int = 0


@dataclass(slots=True)
class ChunkRecord:
    """Embedding-ready chunk in the per-project catalog.

    Exported to JSONL/Parquet for downstream embedding pipelines.
    """

    chunk_id: str
    session_uid: str | None
    artifact_uid: str | None
    project_slug: str
    project_root: str
    project_name: str
    raw_workspace_path: str | None
    worktree: str | None
    text: str
    content_hash: str
    token_count: int
    char_count: int
    chunk_index: int
    total_chunks: int
    record_kind: str
    harness: str
    profile: str
    session_id: str | None
    parent_session_id: str | None
    is_subagent: bool
    agent_role: str | None
    title: str | None
    git_branch: str | None
    model: str | None
    source_path: str
    artifact_name: str | None
    turn_start: int | None
    turn_end: int | None
    timestamp_start: str | None
    timestamp_end: str | None
    has_thinking: bool
    has_tool_calls: bool
    tool_names: list[str]
    redaction_count: int
    collected_at: str
    context_text: str = ""
    context_version: str | None = None

    def to_export_dict(self) -> dict[str, Any]:
        """Return a flat dict matching JSONL and Parquet schemas."""
        return {
            "chunk_id": self.chunk_id,
            "project_slug": self.project_slug,
            "project_root": self.project_root,
            "project_name": self.project_name,
            "raw_workspace_path": self.raw_workspace_path,
            "worktree": self.worktree,
            "text": self.text,
            "content_hash": self.content_hash,
            "token_count": self.token_count,
            "char_count": self.char_count,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "record_kind": self.record_kind,
            "harness": self.harness,
            "profile": self.profile,
            "session_uid": self.session_uid,
            "artifact_uid": self.artifact_uid,
            "session_id": self.session_id,
            "parent_session_id": self.parent_session_id,
            "is_subagent": self.is_subagent,
            "agent_role": self.agent_role,
            "title": self.title,
            "git_branch": self.git_branch,
            "model": self.model,
            "source_path": self.source_path,
            "artifact_name": self.artifact_name,
            "turn_start": self.turn_start,
            "turn_end": self.turn_end,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "has_thinking": self.has_thinking,
            "has_tool_calls": self.has_tool_calls,
            "tool_names": list(self.tool_names),
            "redaction_count": self.redaction_count,
            "collected_at": self.collected_at,
            "context_text": self.context_text,
            "context_version": self.context_version,
        }


@dataclass(slots=True)
class PassageRecord:
    """Focused search unit derived from a parent chunk.

    Enables small-to-big retrieval from parent chunks.
    """

    passage_id: str
    chunk_id: str
    session_uid: str | None
    artifact_uid: str | None
    project_slug: str
    harness: str
    record_kind: str
    passage_index: int
    text: str
    token_count: int


@dataclass(slots=True)
class ChangelogEntry:
    """Append-only incremental delta record.

    Consumed by downstream embedding pipelines.
    """

    seq: int
    chunk_id: str
    op: str
    content_hash: str | None
    recorded_at: str
    chunk: dict[str, Any] | None = None
    session_uid: str | None = None
    artifact_uid: str | None = None


VALID_TEMPORAL_ORDERS = ("relevance", "newest", "oldest")
VALID_SEARCH_LEVELS = ("chunk", "session", "passage", "topic")
VALID_GRAPH_NODE_TYPES = ("session", "artifact", "branch")
VALID_GRAPH_RELATIONS = ("spawned_subagent", "on_branch", "produced_during")
VALID_GRAPH_DIRECTIONS = ("out", "in", "both")
VALID_CLAIM_TYPES = (
    "proposal",
    "decision",
    "rejected_alternative",
    "requirement",
    "constraint",
    "investigation",
    "observation",
    "finding",
    "failure",
    "attempted_fix",
    "resolution",
)
VALID_CLAIM_RELATIONS = (
    "challenges",
    "contradicts",
    "confirms",
    "supersedes",
    "implements",
    "evaluates",
)
VALID_ENTITY_TYPES = ("file", "symbol", "tool", "concept")
VALID_ENTITY_RELATIONS = ("defines", "uses", "depends_on", "related_to")


@dataclass(slots=True)
class SearchFilters:
    """Filter criteria shared across FTS5 and Qdrant vector retrieval."""

    harnesses: list[str] | None = None
    record_kinds: list[str] | None = None
    since: str | None = None
    until: str | None = None
    order: str = "relevance"
    include_global: bool = False
    include_subagents: bool = False
    branches: list[str] | None = None
    models: list[str] | None = None
    profiles: list[str] | None = None
    agent_roles: list[str] | None = None
    roles: list[str] | None = None
    tools: list[str] | None = None
    has_tools: bool | None = None
    exclude_sessions: list[str] | None = None

    def excludes_subagents(self) -> bool:
        """Return True when subagent_transcript chunks should be excluded."""
        if self.include_subagents:
            return False
        return not (
            self.record_kinds and "subagent_transcript" in self.record_kinds
        )

    def is_temporal_order(self) -> bool:
        """Return True for chronological ordering.

        True when results order by time instead of score.
        """
        return self.order in ("newest", "oldest")

    def has_view_filters(self) -> bool:
        """Return True when any composable historical-view filter is set."""
        return bool(
            self.branches
            or self.models
            or self.profiles
            or self.agent_roles
            or self.roles
            or self.tools
            or self.has_tools is not None
            or self.exclude_sessions
        )

    def needs_filter_pool(self) -> bool:
        """Return True when post-load enforcement may drop candidates.

        Explicit filters (old or view) trigger pool inflation so vector and
        external paths still fill the requested limit after enforcement. The
        default subagent exclusion keeps its historical fetch sizes.
        """
        return bool(
            self.harnesses
            or self.record_kinds
            or self.since
            or self.until
            or self.has_view_filters()
        )


@dataclass(slots=True)
class SearchHit:
    """Single retrieval match returned by FTS5 or hybrid vector retrieval."""

    chunk_id: str
    score: float
    source: str
    project_slug: str
    harness: str
    record_kind: str
    session_uid: str | None
    artifact_uid: str | None
    session_id: str | None
    title: str | None
    artifact_name: str | None
    git_branch: str | None
    model: str | None
    turn_start: int | None
    turn_end: int | None
    timestamp_start: str | None
    timestamp_end: str | None
    snippet: str
    text: str
    tool_names: list[str] = field(default_factory=list)
    passage_id: str | None = None
    passage_snippet: str | None = None
    passage_text: str | None = None

    def to_dict(self, include_full_text: bool = True) -> dict[str, Any]:
        """Return a JSON-ready payload for this hit."""
        payload: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "uri": chunk_uri(self.project_slug, self.chunk_id),
            "score": round(self.score, 6),
            "retrieval_source": self.source,
            "passage_id": self.passage_id,
            "passage_snippet": self.passage_snippet,
            "project_slug": self.project_slug,
            "harness": self.harness,
            "record_kind": self.record_kind,
            "session_uid": self.session_uid,
            "artifact_uid": self.artifact_uid,
            "session_id": self.session_id,
            "title": self.title,
            "artifact_name": self.artifact_name,
            "git_branch": self.git_branch,
            "model": self.model,
            "turn_start": self.turn_start,
            "turn_end": self.turn_end,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "tool_names": self.tool_names,
            "snippet": self.snippet,
        }
        if include_full_text:
            payload["text"] = self.text
        return payload


@dataclass(slots=True)
class SummaryHit:
    """Session/artifact-level match with evidence children.

    Expands parent summaries to chunk-level evidence.
    """

    summary_id: str
    level: str
    score: float
    source: str
    project_slug: str
    harness: str
    record_kind: str
    session_uid: str | None
    artifact_uid: str | None
    title: str | None
    timestamp_start: str | None
    timestamp_end: str | None
    snippet: str
    text: str
    child_chunks: list[dict[str, Any]] = field(default_factory=list)
    topic_branch: str | None = None

    def to_dict(self, include_full_text: bool = True) -> dict[str, Any]:
        """Return a JSON-ready payload for this summary."""
        if self.topic_branch:
            uri = topics_uri(self.project_slug, self.topic_branch)
        elif self.session_uid:
            uri = session_turns_uri(self.project_slug, self.session_uid)
        elif self.artifact_uid:
            uri = artifact_uri(self.project_slug, self.artifact_uid)
        else:
            uri = ""
        payload: dict[str, Any] = {
            "summary_id": self.summary_id,
            "uri": uri,
            "level": self.level,
            "score": round(self.score, 6),
            "retrieval_source": self.source,
            "project_slug": self.project_slug,
            "harness": self.harness,
            "record_kind": self.record_kind,
            "session_uid": self.session_uid,
            "artifact_uid": self.artifact_uid,
            "topic_branch": self.topic_branch,
            "title": self.title,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "child_chunks": self.child_chunks,
            "snippet": self.snippet,
        }
        if include_full_text:
            payload["text"] = self.text
        return payload


@dataclass(slots=True)
class ClaimRecord:
    """Extracted historical claim with bi-temporal provenance.

    Separates recorded time from described event time.
    """

    claim_id: str
    chunk_id: str
    session_uid: str | None
    artifact_uid: str | None
    project_slug: str
    harness: str
    profile: str
    record_kind: str
    claim_type: str
    statement: str
    speaker_role: str | None = None
    turn_start: int | None = None
    turn_end: int | None = None
    recorded_start: str | None = None
    recorded_end: str | None = None
    event_at: str | None = None
    confidence: float | None = None
    extractor_version: str | None = None
    collected_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary of this claim."""
        return {
            "claim_id": self.claim_id,
            "chunk_id": self.chunk_id,
            "session_uid": self.session_uid,
            "artifact_uid": self.artifact_uid,
            "project_slug": self.project_slug,
            "harness": self.harness,
            "record_kind": self.record_kind,
            "claim_type": self.claim_type,
            "statement": self.statement,
            "speaker_role": self.speaker_role,
            "turn_start": self.turn_start,
            "turn_end": self.turn_end,
            "recorded_start": self.recorded_start,
            "recorded_end": self.recorded_end,
            "event_at": self.event_at,
            "confidence": self.confidence,
            "extractor_version": self.extractor_version,
        }


@dataclass(slots=True)
class ClaimRelation:
    """Reported relationship between two extracted claims.

    Uncertain by default; carries extraction confidence.
    """

    relation_id: str
    chunk_id: str
    source_claim_id: str
    relation: str
    target_claim_id: str
    confidence: float | None = None
    extractor_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary of this relation."""
        return {
            "relation_id": self.relation_id,
            "source_claim_id": self.source_claim_id,
            "relation": self.relation,
            "target_claim_id": self.target_claim_id,
            "confidence": self.confidence,
            "extractor_version": self.extractor_version,
        }


@dataclass(slots=True)
class EntityRecord:
    """Canonical technical entity merged across chunk mentions."""

    entity_id: str
    entity_type: str
    name: str
    normalized: str
    description: str = ""
    mention_count: int = 0
    extractor_version: str | None = None
    collected_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary of this entity."""
        return {
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "name": self.name,
            "description": self.description,
            "mention_count": self.mention_count,
            "extractor_version": self.extractor_version,
        }


@dataclass(slots=True)
class EntityMention:
    """One chunk-level mention of a canonical entity."""

    entity_id: str
    chunk_id: str
    session_uid: str | None = None
    extractor_version: str | None = None


@dataclass(slots=True)
class EntityRelation:
    """Reported relationship between two entities within one chunk."""

    relation_id: str
    chunk_id: str
    source_entity_id: str
    relation: str
    target_entity_id: str
    description: str = ""
    strength: float | None = None
    extractor_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary of this relation."""
        return {
            "relation_id": self.relation_id,
            "source_entity_id": self.source_entity_id,
            "relation": self.relation,
            "target_entity_id": self.target_entity_id,
            "description": self.description,
            "strength": self.strength,
            "extractor_version": self.extractor_version,
        }


@dataclass(slots=True)
class GraphEdge:
    """Deterministic activity-graph triple.

    Links sessions, artifacts, and branches.
    """

    edge_id: str
    source_type: str
    source_id: str
    relation: str
    target_type: str
    target_id: str
    collected_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary of this edge."""
        return {
            "edge_id": self.edge_id,
            "source_type": self.source_type,
            "source_id": self.source_id,
            "relation": self.relation,
            "target_type": self.target_type,
            "target_id": self.target_id,
        }
