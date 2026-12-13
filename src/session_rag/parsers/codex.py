"""Codex parser: active JSONL, archived rollouts, and memories."""

from __future__ import annotations

import logging
import re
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

_ROLLOUT_ID_RE = re.compile(
    r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
)


@dataclass(slots=True)
class DiscoveredCodexSource:
    """One discovered Codex source file with profile context."""

    path: Path
    profile: str
    kind: str  # session | memory


def discover_codex_sources(
    codex_roots: dict[str, Path],
    collection: CollectionConfig,
) -> list[DiscoveredCodexSource]:
    """Discover Codex sessions, archived rollouts, and memories."""
    sources: list[DiscoveredCodexSource] = []
    for profile, root in codex_roots.items():
        if not root.is_dir():
            continue

        sessions_dir = root / "sessions"
        if sessions_dir.is_dir():
            for p in sorted(sessions_dir.rglob("*.jsonl")):
                if p.is_file() and not is_sensitive_filename(p):
                    sources.append(
                        DiscoveredCodexSource(
                            path=p, profile=profile, kind="session"
                        )
                    )

        if collection.include_codex_archives:
            arch_dir = root / "archived_sessions"
            if arch_dir.is_dir():
                for p in sorted(arch_dir.rglob("*")):
                    if not p.is_file() or is_sensitive_filename(p):
                        continue
                    name_low = p.name.lower()
                    if name_low.endswith(".jsonl") or name_low.endswith(
                        ".jsonl.zst"
                    ):
                        sources.append(
                            DiscoveredCodexSource(
                                path=p, profile=profile, kind="session"
                            )
                        )

        if collection.include_memories:
            mem_dir = root / "memories"
            if mem_dir.is_dir():
                for p in sorted(mem_dir.rglob("*.md")):
                    if p.is_file() and not is_sensitive_filename(p):
                        sources.append(
                            DiscoveredCodexSource(
                                path=p, profile=profile, kind="memory"
                            )
                        )

    return sources


def peek_codex_workspace(path: Path) -> str | None:
    """Fast pre-peek of Codex session_meta cwd without parsing the full file."""
    for idx, obj in enumerate(iter_jsonl(path)):
        if idx > 20:
            break
        if obj.get("type") == "session_meta":
            pl = obj.get("payload")
            if isinstance(pl, dict):
                cwd = pl.get("cwd")
                if isinstance(cwd, str) and cwd.strip():
                    return cwd
                roots = pl.get("runtime_workspace_roots")
                if (
                    isinstance(roots, list)
                    and roots
                    and isinstance(roots[0], str)
                ):
                    return roots[0]
            break
    return None


def _extract_codex_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                ctype = item.get("type")
                if ctype in (
                    "input_text",
                    "output_text",
                    "text",
                ) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return ""


def _extract_reasoning_summary(payload: dict[str, Any]) -> str | None:
    summary = payload.get("summary")
    if isinstance(summary, list):
        parts: list[str] = []
        for item in summary:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                t = item["text"].strip()
                if t:
                    parts.append(t)
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        if parts:
            return "\n".join(parts)
    if isinstance(summary, str) and summary.strip():
        return summary.strip()
    return None


def _is_codex_boilerplate_user_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    prefixes = (
        "# AGENTS.md instructions for",
        "<environment_context>",
        "<permissions instructions>",
        "<collaboration_mode>",
        "<INSTRUCTIONS>",
    )
    return any(stripped.startswith(p) for p in prefixes)


def parse_codex_session(
    path: Path,
    profile: str,
    content_cfg: ContentConfig,
    collection_cfg: CollectionConfig,
) -> SessionRecord | None:
    """Parse a Codex JSONL or .jsonl.zst rollout into a SessionRecord."""
    session_id: str | None = None
    raw_workspace: str | None = None
    parent_session_id: str | None = None
    agent_role: str | None = None
    model: str | None = None
    started_at: str | None = None
    ended_at: str | None = None

    turns: list[TurnRecord] = []
    pending_thinking: list[str] = []
    pending_tools: list[ToolCallSummary] = []
    tool_by_call_id: dict[str, ToolCallSummary] = {}

    def flush_pending_assistant(ts: str | None) -> None:
        if not pending_thinking and not pending_tools:
            return
        thinking_str = (
            "\n".join(pending_thinking).strip() if pending_thinking else None
        )
        turns.append(
            TurnRecord(
                turn_index=len(turns),
                role="assistant",
                timestamp=ts,
                model=model,
                text="",
                thinking=thinking_str,
                tool_calls=list(pending_tools),
            )
        )
        pending_thinking.clear()
        pending_tools.clear()

    for obj in iter_jsonl(path):
        rec_type = obj.get("type")
        ts = parse_timestamp(obj.get("timestamp"))
        if ts:
            if started_at is None:
                started_at = ts
            ended_at = ts

        pl = obj.get("payload")
        if not isinstance(pl, dict):
            continue

        if rec_type == "session_meta":
            if session_id is None:
                uuids = _ROLLOUT_ID_RE.findall(path.name)
                if len(uuids) >= 2:
                    # Forked rollout filename: rollout-...-<parent>_<fork>.jsonl
                    session_id = f"{uuids[0]}_{uuids[1]}"
                else:
                    raw_id = pl.get("id") or pl.get("session_id")
                    session_id = str(raw_id) if raw_id else None
            if not raw_workspace:
                cwd = pl.get("cwd")
                if isinstance(cwd, str) and cwd.strip():
                    raw_workspace = cwd
                else:
                    roots = pl.get("runtime_workspace_roots")
                    if (
                        isinstance(roots, list)
                        and roots
                        and isinstance(roots[0], str)
                    ):
                        raw_workspace = roots[0]
            if parent_session_id is None and pl.get("parent_thread_id"):
                parent_session_id = str(pl["parent_thread_id"])
            if agent_role is None and (
                pl.get("agent_role") or pl.get("agent_nickname")
            ):
                agent_role = str(
                    pl.get("agent_role") or pl.get("agent_nickname")
                )
            if pl.get("model_provider") and not model:
                model = str(pl["model_provider"])
            meta_ts = parse_timestamp(pl.get("timestamp"))
            if meta_ts and started_at is None:
                started_at = meta_ts

        elif rec_type == "turn_context":
            if isinstance(pl.get("model"), str) and pl["model"]:
                model = pl["model"]
            if (
                not raw_workspace
                and isinstance(pl.get("cwd"), str)
                and pl["cwd"]
            ):
                raw_workspace = pl["cwd"]

        elif rec_type == "response_item":
            ptype = pl.get("type")
            if ptype == "reasoning":
                rs = _extract_reasoning_summary(pl)
                if rs:
                    pending_thinking.append(rs)

            elif ptype in ("function_call", "custom_tool_call"):
                tool_name = str(pl.get("name") or ptype)
                call_id = str(pl["call_id"]) if pl.get("call_id") else None
                raw_args = (
                    pl.get("arguments")
                    if ptype == "function_call"
                    else pl.get("input")
                )
                tc = build_tool_summary(
                    tool_name, raw_args, content_cfg, call_id=call_id
                )
                pending_tools.append(tc)
                if call_id:
                    tool_by_call_id[call_id] = tc

            elif ptype in ("function_call_output", "custom_tool_call_output"):
                call_id = str(pl["call_id"]) if pl.get("call_id") else None
                if call_id and call_id in tool_by_call_id:
                    tc = tool_by_call_id[call_id]
                    st, preview = summarize_tool_output(
                        pl.get("output"),
                        max_chars=content_cfg.max_tool_output_chars,
                    )
                    tc.status = st or tc.status
                    if preview:
                        tc.output_preview = preview

            elif ptype == "message":
                role = str(pl.get("role") or "").lower()
                if role not in ("user", "assistant"):
                    continue
                text = _extract_codex_content_text(pl.get("content"))
                if role == "user":
                    if _is_codex_boilerplate_user_text(text):
                        continue
                    flush_pending_assistant(ts)
                    turns.append(
                        TurnRecord(
                            turn_index=len(turns),
                            role="user",
                            timestamp=ts,
                            text=text,
                        )
                    )
                else:
                    thinking_str = (
                        "\n".join(pending_thinking).strip()
                        if pending_thinking
                        else None
                    )
                    turns.append(
                        TurnRecord(
                            turn_index=len(turns),
                            role="assistant",
                            timestamp=ts,
                            model=model,
                            text=text,
                            thinking=thinking_str,
                            tool_calls=list(pending_tools),
                        )
                    )
                    pending_thinking.clear()
                    pending_tools.clear()

            elif ptype == "agent_message":
                text = _extract_codex_content_text(pl.get("content"))
                if text:
                    author = pl.get("author") or "agent"
                    recipient = pl.get("recipient") or ""
                    prefix = (
                        f"[{author} -> {recipient}] "
                        if recipient
                        else f"[{author}] "
                    )
                    turns.append(
                        TurnRecord(
                            turn_index=len(turns),
                            role="agent_message",
                            timestamp=ts,
                            model=model,
                            text=prefix + text,
                        )
                    )

    flush_pending_assistant(ended_at)

    is_subagent = parent_session_id is not None
    if is_subagent and not collection_cfg.include_subagents:
        return None
    if collection_cfg.exclude_empty_sessions and not turns:
        return None

    if not session_id:
        m = _ROLLOUT_ID_RE.search(path.name)
        session_id = m.group(1) if m else path.stem

    title: str | None = None
    for t in turns:
        if t.role == "user" and t.text.strip():
            first_line = t.text.strip().splitlines()[0]
            title = first_line[:120]
            break

    return SessionRecord(
        session_uid=f"codex:{profile}:{session_id}",
        harness="codex",
        profile=profile,
        session_id=session_id,
        record_kind="subagent_transcript" if is_subagent else "transcript",
        source_path=str(path),
        raw_workspace_path=raw_workspace,
        parent_session_id=parent_session_id,
        is_subagent=is_subagent,
        agent_role=agent_role,
        title=title,
        model=model,
        started_at=started_at,
        ended_at=ended_at,
        turns=turns,
    )


_HEADER_KV_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*:\s*(.+)$")


def _parse_leading_kv_header(content: str) -> dict[str, str]:
    """Parse a leading key-value header block, fences optional."""
    lines = content.splitlines()
    if not lines:
        return {}
    idx = 0
    fenced = False
    if lines[0].strip() == "---":
        fenced = True
        idx = 1

    header: dict[str, str] = {}
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        if fenced and stripped == "---":
            break
        if not stripped:
            break
        m = _HEADER_KV_RE.match(stripped)
        if not m:
            break
        key = m.group(1).strip().lower()
        val = m.group(2).strip().strip("\"'")
        if val:
            header[key] = val
        idx += 1
    return header


def parse_codex_memory(
    path: Path, profile: str, root: Path
) -> ArtifactRecord | None:
    """Parse a Codex markdown memory or rollout summary file."""
    try:
        content = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        logger.warning("Failed to read Codex memory %s: %s", path, exc)
        return None
    if not content:
        return None

    rel = str(path.relative_to(root))
    mtime_iso = parse_timestamp(path.stat().st_mtime)
    title = extract_markdown_title(content, path.stem)
    header = _parse_leading_kv_header(content)

    # Prefer header updated_at over file mtime when it parses.
    updated_at = mtime_iso
    raw_updated = header.get("updated_at")
    if raw_updated:
        parsed_updated = parse_timestamp(raw_updated)
        if (
            parsed_updated
            and parsed_updated != raw_updated
            or (
                parsed_updated
                and re.match(r"^\d{4}-\d{2}-\d{2}T", parsed_updated)
            )
        ):
            updated_at = parsed_updated

    session_id = header.get("thread_id") or None

    # Best-effort workspace path from header or rollout summary top.
    raw_workspace: str | None = None
    for key in ("cwd", "workspace", "repo", "project"):
        val = header.get(key)
        if val and val.startswith("/"):
            raw_workspace = val.rstrip(".,;:)]}>\"'")
            break
    if raw_workspace is None:
        for line in content.splitlines()[:25]:
            m = re.search(
                r"(?:cwd|workspace|repo|project)\s*[:=]\s*`?(/[^\s`]+)`?",
                line,
                re.I,
            )
            if m:
                raw_workspace = m.group(1).rstrip(".,;:)]}>\"'")
                break

    return ArtifactRecord(
        artifact_uid=f"codex:{profile}:memory:{rel}",
        harness="codex",
        profile=profile,
        record_kind="memory",
        source_path=str(path),
        artifact_name=rel,
        raw_workspace_path=raw_workspace,
        session_id=session_id,
        title=title,
        updated_at=updated_at,
        content=content,
    )
