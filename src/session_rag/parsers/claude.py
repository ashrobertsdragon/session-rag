"""Claude Code parser: multi-profile sessions, subagents, memories."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from session_rag.config import CollectionConfig, ContentConfig
from session_rag.filters import is_sensitive_filename
from session_rag.models import (
    ArtifactRecord,
    SessionRecord,
    ToolCallSummary,
    TurnRecord,
)
from session_rag.parsers import (
    build_tool_summary,
    extract_markdown_title,
    iter_jsonl,
    parse_timestamp,
    summarize_tool_output,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DiscoveredClaudeSource:
    """One discovered Claude Code source file with profile context."""

    path: Path
    profile: str
    kind: str  # session | subagent | memory
    encoded_project_dir: Path
    session_id: str | None = None
    parent_session_id: str | None = None


def discover_claude_sources(
    claude_roots: dict[str, Path],
    collection: CollectionConfig,
) -> list[DiscoveredClaudeSource]:
    """Discover Claude sessions, subagents, and memories per profile."""
    sources: list[DiscoveredClaudeSource] = []
    for profile, root in claude_roots.items():
        projects_dir = root / "projects"
        if not projects_dir.is_dir():
            continue
        for enc_dir in sorted(projects_dir.iterdir()):
            if not enc_dir.is_dir():
                continue

            # Primary sessions: projects/<enc>/<session_id>.jsonl
            for p in sorted(enc_dir.glob("*.jsonl")):
                if p.is_file() and not is_sensitive_filename(p):
                    sources.append(
                        DiscoveredClaudeSource(
                            path=p,
                            profile=profile,
                            kind="session",
                            encoded_project_dir=enc_dir,
                            session_id=p.stem,
                        )
                    )

            # Subagents: projects/<enc>/<session_id>/subagents/agent-*.jsonl
            if collection.include_subagents:
                for p in sorted(enc_dir.glob("*/subagents/*.jsonl")):
                    if p.is_file() and not is_sensitive_filename(p):
                        parent_sid = p.parent.parent.name
                        sources.append(
                            DiscoveredClaudeSource(
                                path=p,
                                profile=profile,
                                kind="subagent",
                                encoded_project_dir=enc_dir,
                                session_id=p.stem,
                                parent_session_id=parent_sid,
                            )
                        )

            # Memory markdowns: projects/<enc>/memory/*.md
            if collection.include_memories:
                mem_dir = enc_dir / "memory"
                if mem_dir.is_dir():
                    for p in sorted(mem_dir.rglob("*.md")):
                        if p.is_file() and not is_sensitive_filename(p):
                            sources.append(
                                DiscoveredClaudeSource(
                                    path=p,
                                    profile=profile,
                                    kind="memory",
                                    encoded_project_dir=enc_dir,
                                )
                            )
    return sources


def peek_claude_workspace(path: Path) -> str | None:
    """Fast pre-peek of Claude Code cwd from early JSONL lines."""
    for idx, obj in enumerate(iter_jsonl(path)):
        if idx > 80:
            break
        cwd = obj.get("cwd")
        if isinstance(cwd, str) and cwd.strip():
            return cwd.strip()
    return None


def resolve_encoded_dir_workspace(enc_dir: Path) -> str | None:
    """Resolve a Claude encoded project dir from sibling session cwds."""
    for p in sorted(enc_dir.glob("*.jsonl")):
        cwd = peek_claude_workspace(p)
        if cwd:
            return cwd
    # Best-effort fallback: only decode leading dash if no sessions exist
    name = enc_dir.name
    if name.startswith("-"):
        candidate = "/" + name[1:].replace("-", "/")
        if Path(candidate).exists():
            return candidate
    return None


def _extract_claude_user_text(
    content: Any,
    tool_by_call_id: dict[str, ToolCallSummary],
    content_cfg: ContentConfig,
) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block.strip())
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"].strip())
                elif btype == "tool_result":
                    tid = str(block.get("tool_use_id") or "")
                    if tid and tid in tool_by_call_id:
                        tc = tool_by_call_id[tid]
                        is_err = bool(block.get("is_error"))
                        st, preview = summarize_tool_output(
                            block.get("content"),
                            status="error" if is_err else None,
                            max_chars=content_cfg.max_tool_output_chars,
                        )
                        tc.status = st or tc.status
                        if preview:
                            tc.output_preview = preview
        return "\n".join(p for p in parts if p).strip()
    return ""


def parse_claude_session(
    source: DiscoveredClaudeSource,
    content_cfg: ContentConfig,
    collection_cfg: CollectionConfig,
) -> SessionRecord | None:
    """Parse a Claude session or subagent JSONL into a SessionRecord."""
    raw_workspace: str | None = None
    git_branch: str | None = None
    title: str | None = None
    model: str | None = None
    agent_role: str | None = None
    parent_session_id: str | None = source.parent_session_id
    session_id: str = source.session_id or source.path.stem
    started_at: str | None = None
    ended_at: str | None = None

    turns: list[TurnRecord] = []
    tool_by_call_id: dict[str, ToolCallSummary] = {}

    for obj in iter_jsonl(source.path):
        ts = parse_timestamp(obj.get("timestamp"))
        if ts:
            if started_at is None:
                started_at = ts
            ended_at = ts

        if (
            not raw_workspace
            and isinstance(obj.get("cwd"), str)
            and obj["cwd"].strip()
        ):
            raw_workspace = obj["cwd"].strip()
        if isinstance(obj.get("gitBranch"), str) and obj["gitBranch"].strip():
            git_branch = obj["gitBranch"].strip()
        if source.kind == "subagent":
            if obj.get("agentId") and not agent_role:
                agent_role = str(obj["agentId"])
            if obj.get("sessionId") and not parent_session_id:
                parent_session_id = str(obj["sessionId"])
        elif obj.get("sessionId"):
            session_id = str(obj["sessionId"])

        rec_type = obj.get("type")

        if rec_type == "ai-title":
            if isinstance(obj.get("aiTitle"), str) and obj["aiTitle"].strip():
                title = obj["aiTitle"].strip()

        elif rec_type == "user":
            if obj.get("isMeta"):
                continue
            msg = obj.get("message")
            if not isinstance(msg, dict):
                continue
            text = _extract_claude_user_text(
                msg.get("content"), tool_by_call_id, content_cfg
            )
            if not text:
                continue
            turns.append(
                TurnRecord(
                    turn_index=len(turns),
                    role="user",
                    timestamp=ts,
                    text=text,
                )
            )

        elif rec_type == "assistant":
            msg = obj.get("message")
            if not isinstance(msg, dict):
                continue
            m_model = msg.get("model") or obj.get("requestedModel")
            if isinstance(m_model, str) and m_model.strip():
                model = m_model.strip()

            content = msg.get("content")
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[ToolCallSummary] = []

            if isinstance(content, str) and content.strip():
                text_parts.append(content.strip())
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text" and isinstance(block.get("text"), str):
                        t = block["text"].strip()
                        if t:
                            text_parts.append(t)
                    elif btype == "thinking" and isinstance(
                        block.get("thinking"), str
                    ):
                        th = block["thinking"].strip()
                        if th:
                            thinking_parts.append(th)
                    elif btype == "tool_use":
                        call_id = str(block.get("id") or "") or None
                        tc = build_tool_summary(
                            str(block.get("name") or "tool"),
                            block.get("input"),
                            content_cfg,
                            call_id=call_id,
                        )
                        tool_calls.append(tc)
                        if call_id:
                            tool_by_call_id[call_id] = tc

            text = "\n".join(text_parts).strip()
            thinking = (
                "\n".join(thinking_parts).strip() if thinking_parts else None
            )
            if not text and not thinking and not tool_calls:
                continue

            # Merge adjacent streaming assistant fragments of one message.
            if (
                turns
                and turns[-1].role == "assistant"
                and not turns[-1].text
                and not text
                and turns[-1].timestamp == ts
            ):
                if thinking:
                    turns[-1].thinking = (
                        f"{turns[-1].thinking}\n{thinking}"
                        if turns[-1].thinking
                        else thinking
                    )
                turns[-1].tool_calls.extend(tool_calls)
            else:
                turns.append(
                    TurnRecord(
                        turn_index=len(turns),
                        role="assistant",
                        timestamp=ts,
                        model=model,
                        text=text,
                        thinking=thinking,
                        tool_calls=tool_calls,
                    )
                )

    if collection_cfg.exclude_empty_sessions and not turns:
        return None

    if not raw_workspace:
        raw_workspace = resolve_encoded_dir_workspace(
            source.encoded_project_dir
        )

    if not title:
        for t in turns:
            if t.role == "user" and t.text.strip():
                title = t.text.strip().splitlines()[0][:120]
                break

    is_subagent = source.kind == "subagent"
    uid_id = (
        f"{parent_session_id}:{session_id}"
        if is_subagent and parent_session_id
        else session_id
    )
    return SessionRecord(
        session_uid=f"claude:{source.profile}:{uid_id}",
        harness="claude",
        profile=source.profile,
        session_id=session_id,
        record_kind="subagent_transcript" if is_subagent else "transcript",
        source_path=str(source.path),
        raw_workspace_path=raw_workspace,
        parent_session_id=parent_session_id,
        is_subagent=is_subagent,
        agent_role=agent_role,
        title=title,
        git_branch=git_branch,
        model=model,
        started_at=started_at,
        ended_at=ended_at,
        turns=turns,
    )


def parse_claude_memory(
    source: DiscoveredClaudeSource,
    resolved_workspace: str | None,
) -> ArtifactRecord | None:
    """Parse a Claude Code project memory markdown file."""
    try:
        content = source.path.read_text(
            encoding="utf-8", errors="replace"
        ).strip()
    except OSError as exc:
        logger.warning("Failed to read Claude memory %s: %s", source.path, exc)
        return None
    if not content:
        return None

    rel = str(source.path.relative_to(source.encoded_project_dir))
    mtime_iso = parse_timestamp(source.path.stat().st_mtime)
    title = extract_markdown_title(content, source.path.stem)

    return ArtifactRecord(
        artifact_uid=f"claude:{source.profile}:memory:{source.encoded_project_dir.name}:{rel}",
        harness="claude",
        profile=source.profile,
        record_kind="memory",
        source_path=str(source.path),
        artifact_name=source.path.name,
        raw_workspace_path=resolved_workspace,
        title=title,
        updated_at=mtime_iso,
        content=content,
    )
