"""Hierarchical level 1: deterministic extractive summaries.

Following the RAPTOR pattern adapted to existing structure (rather than
recursive clustering), each session and artifact gets one summary node that
serves broad-discovery queries ("how did X evolve"), while chunks remain the
evidence level. Summaries are built extractively from fields the catalog
already stores (titles, AGF summaries, tool names, first/last turn excerpts),
so no model is required; the recipe version marks rows for future
regeneration when abstractive summarization lands.
"""

from __future__ import annotations

from dataclasses import dataclass

from session_rag.chunking import get_token_counter
from session_rag.models import ArtifactRecord, SessionRecord

SUMMARY_RECIPE_VERSION = "extractive-v1"

_EXCERPT_CHARS = 400
_ARTIFACT_EXCERPT_CHARS = 800


@dataclass(slots=True)
class SummaryDraft:
    """Unpersisted summary node ready for the summaries table."""

    summary_id: str
    level: str
    text: str
    token_count: int
    timestamp_start: str | None
    timestamp_end: str | None


def _excerpt(text: str, max_chars: int) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[:max_chars].rstrip() + " …"


def summarize_session(session: SessionRecord) -> SummaryDraft:
    """Build the extractive summary node for one session."""
    lines = [
        " ".join(
            part
            for part in [
                session.title or "(untitled session)",
                f"[{session.harness}/{session.record_kind}]",
                session.model or "",
                session.git_branch or "",
                f"{len(session.turns)} turns",
            ]
            if part
        ).strip()
    ]
    if session.started_at or session.ended_at:
        lines.append(
            f"Span: {session.started_at or '?'} → {session.ended_at or '?'}"
        )
    if session.agf_summaries:
        lines.append("AGF: " + _excerpt("; ".join(session.agf_summaries), 600))
    tools: list[str] = []
    for turn in session.turns:
        for call in turn.tool_calls:
            if call.tool_name and call.tool_name not in tools:
                tools.append(call.tool_name)
    if tools:
        lines.append("Tools: " + ", ".join(tools[:24]))
    user_turns = [
        t for t in session.turns if t.role == "user" and t.text.strip()
    ]
    anchor = user_turns[0] if user_turns else None
    if anchor is None:
        non_empty = [t for t in session.turns if t.text.strip()]
        anchor = non_empty[0] if non_empty else None
    if anchor is not None:
        lines.append(f"First request: {_excerpt(anchor.text, _EXCERPT_CHARS)}")
    if session.turns and (not anchor or session.turns[-1] is not anchor):
        lines.append(
            f"Latest: {_excerpt(session.turns[-1].text, _EXCERPT_CHARS)}"
        )
    text = "\n".join(lines)
    return SummaryDraft(
        summary_id=f"summary:session:{session.session_uid}",
        level="session",
        text=text,
        token_count=get_token_counter().count(text),
        timestamp_start=session.started_at,
        timestamp_end=session.ended_at,
    )


def summarize_artifact(artifact: ArtifactRecord) -> SummaryDraft:
    """Build the extractive summary node for one artifact/memory document."""
    lines = [
        " ".join(
            part
            for part in [
                artifact.title or artifact.artifact_name,
                f"[{artifact.harness}/{artifact.record_kind}]",
            ]
            if part
        ).strip()
    ]
    if artifact.updated_at:
        lines.append(f"Updated: {artifact.updated_at}")
    if artifact.summary:
        lines.append("Summary: " + _excerpt(artifact.summary, 600))
    if artifact.content.strip():
        lines.append(
            "Excerpt: " + _excerpt(artifact.content, _ARTIFACT_EXCERPT_CHARS)
        )
    text = "\n".join(lines)
    return SummaryDraft(
        summary_id=f"summary:artifact:{artifact.artifact_uid}",
        level="artifact",
        text=text,
        token_count=get_token_counter().count(text),
        timestamp_start=artifact.updated_at,
        timestamp_end=artifact.updated_at,
    )
