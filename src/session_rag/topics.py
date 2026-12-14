"""Cross-session topic summaries as deterministic branch cohorts.

Each git branch worked in two or more sessions becomes one workstream
topic with an extractive summary: member titles, date span, and harness
mix. No clustering model and no LLM calls: branch cohorts are the
cheapest measurable first step toward cross-session topics, rebuilt
deterministically on every sync.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from session_rag.chunking import get_token_counter
from session_rag.filters import timestamp_edge

TOPIC_RECIPE_VERSION = "branch-cohort-v1"
TOPIC_MIN_SESSIONS = 2
TOPIC_MAX_TITLES = 10
type TopicMember = Mapping[str, str | None]


@dataclass(slots=True)
class TopicDraft:
    """Unpersisted branch-cohort topic draft with member sessions."""

    topic_id: str
    branch: str
    title: str
    text: str
    token_count: int
    timestamp_start: str | None
    timestamp_end: str | None
    member_uids: list[str]


def _short_uid(uid: str) -> str:
    tail = uid.rsplit(":", 1)[-1]
    return tail[:8]


def build_topic_drafts(session_rows: Iterable[TopicMember]) -> list[TopicDraft]:
    """Build one topic draft per branch with enough sessions."""
    by_branch: dict[str, list[TopicMember]] = {}
    for row in session_rows:
        branch = row.get("git_branch")
        if not branch or not row.get("session_uid"):
            continue
        by_branch.setdefault(branch, []).append(row)
    drafts: list[TopicDraft] = []
    for branch in sorted(by_branch):
        members = sorted(by_branch[branch], key=lambda r: str(r["session_uid"]))
        if len(members) < TOPIC_MIN_SESSIONS:
            continue
        drafts.append(summarize_topic(branch, members))
    return drafts


def summarize_topic(branch: str, members: list[TopicMember]) -> TopicDraft:
    """Build a branch summary from the given (possibly filtered) members."""
    start = timestamp_edge(r.get("started_at") for r in members)
    end = timestamp_edge((r.get("ended_at") for r in members), latest=True)
    harnesses = sorted({str(r["harness"]) for r in members if r.get("harness")})
    lines = [
        f"Workstream on branch {branch}: {len(members)} sessions"
        + (f" [{', '.join(harnesses)}]" if harnesses else "")
    ]
    if start or end:
        lines.append(f"Span: {start or '?'} → {end or '?'}")
    shown = members[:TOPIC_MAX_TITLES]
    titles = "; ".join(
        f"{r.get('title') or '(untitled)'} "
        f"({_short_uid(str(r['session_uid']))})"
        for r in shown
    )
    if len(members) > TOPIC_MAX_TITLES:
        titles += f"; +{len(members) - TOPIC_MAX_TITLES} more"
    lines.append(f"Sessions: {titles}")
    text = "\n".join(lines)
    return TopicDraft(
        topic_id=f"topic:{branch}",
        branch=branch,
        title=f"Workstream: {branch}",
        text=text,
        token_count=get_token_counter().count(text),
        timestamp_start=start,
        timestamp_end=end,
        member_uids=[str(row["session_uid"]) for row in members],
    )
