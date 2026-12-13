"""Muse Code parser: framed session.jsonl plus linked subagents."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from session_rag.config import CollectionConfig, ContentConfig
from session_rag.filters import is_sensitive_filename
from session_rag.models import SessionRecord, ToolCallSummary, TurnRecord
from session_rag.parsers import (
    build_tool_summary,
    iter_jsonl,
    parse_timestamp,
    summarize_tool_output,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DiscoveredMuseSession:
    """One discovered Muse session file with parent linkage."""

    path: Path
    profile: str
    session_id: str
    parent_session_id: str | None
    is_subagent: bool


def discover_muse_sessions(
    muse_roots: dict[str, Path],
    collection: CollectionConfig,
) -> list[DiscoveredMuseSession]:
    """Discover Muse session.jsonl files under dated session dirs."""
    discovered: list[DiscoveredMuseSession] = []
    for profile, root in muse_roots.items():
        sessions_dir = root / "sessions"
        if not sessions_dir.is_dir():
            continue
        for p in sorted(sessions_dir.rglob("session.jsonl")):
            if not p.is_file() or is_sensitive_filename(p):
                continue
            parts = p.parts
            if "subagent" in parts:
                if not collection.include_subagents:
                    continue
                sub_idx = parts.index("subagent")
                parent_id = parts[sub_idx - 1] if sub_idx >= 1 else None
                child_id = p.parent.name
                discovered.append(
                    DiscoveredMuseSession(
                        path=p,
                        profile=profile,
                        session_id=child_id,
                        parent_session_id=parent_id,
                        is_subagent=True,
                    )
                )
            else:
                discovered.append(
                    DiscoveredMuseSession(
                        path=p,
                        profile=profile,
                        session_id=p.parent.name,
                        parent_session_id=None,
                        is_subagent=False,
                    )
                )
    return discovered


def peek_muse_workspace(path: Path) -> str | None:
    """Fast pre-peek of Muse workspace_root from early frames."""
    for idx, obj in enumerate(iter_jsonl(path)):
        if idx > 150:
            break
        pt = obj.get("payload_type")
        pl = obj.get("payload")
        if not isinstance(pl, dict):
            continue
        if pt in (
            "runtime.session.metadata",
            "session.workspace_branch.observed",
        ):
            rec = pl.get("record")
            if isinstance(rec, dict) and isinstance(
                rec.get("workspace_root"), str
            ):
                wr = rec["workspace_root"].strip()
                if wr:
                    return wr
    return None


def _extract_muse_message_text(model_messages: Any) -> str:
    if not isinstance(model_messages, list):
        return ""
    parts: list[str] = []
    for msg in model_messages:
        if isinstance(msg, str):
            parts.append(msg.strip())
            continue
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content.strip())
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, str):
                    parts.append(block.strip())
                elif isinstance(block, dict):
                    txt = block.get("text") or block.get("content")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
    return "\n".join(p for p in parts if p).strip()


def parse_muse_session(
    source: DiscoveredMuseSession,
    content_cfg: ContentConfig,
    collection_cfg: CollectionConfig,
    fallback_workspace: str | None = None,
) -> SessionRecord | None:
    """Parse a Muse Code framed session.jsonl into a canonical SessionRecord."""
    raw_workspace: str | None = fallback_workspace
    git_branch: str | None = None
    title: str | None = None
    model: str | None = None
    parent_session_id: str | None = source.parent_session_id
    started_at: str | None = None
    ended_at: str | None = None

    turns: list[TurnRecord] = []
    pending_thinking: list[str] = []
    pending_tools: list[ToolCallSummary] = []
    tool_by_call_id: dict[str, ToolCallSummary] = {}
    seen_user_texts: set[str] = set()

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

    for obj in iter_jsonl(source.path):
        ts = parse_timestamp(obj.get("recorded_at"))
        if ts:
            if started_at is None:
                started_at = ts
            ended_at = ts

        pt = obj.get("payload_type")
        pl = obj.get("payload")
        if not isinstance(pl, dict):
            continue

        if pt == "runtime.session.metadata":
            rec = pl.get("record")
            if isinstance(rec, dict):
                if (
                    isinstance(rec.get("workspace_root"), str)
                    and rec["workspace_root"].strip()
                ):
                    raw_workspace = rec["workspace_root"].strip()
                if (
                    isinstance(rec.get("model_id"), str)
                    and rec["model_id"].strip()
                ):
                    model = rec["model_id"].strip()

        elif pt == "session.workspace_branch.observed":
            rec = pl.get("record")
            if isinstance(rec, dict):
                if (
                    isinstance(rec.get("reference"), str)
                    and rec["reference"].strip()
                ):
                    git_branch = rec["reference"].strip()
                if (
                    not raw_workspace
                    and isinstance(rec.get("workspace_root"), str)
                    and rec["workspace_root"].strip()
                ):
                    raw_workspace = rec["workspace_root"].strip()

        elif pt == "run.model.configured":
            rec = pl.get("record")
            if (
                isinstance(rec, dict)
                and isinstance(rec.get("model_id"), str)
                and rec["model_id"]
            ):
                model = rec["model_id"].strip()

        elif pt == "session.name.changed":
            if isinstance(pl.get("new_name"), str) and pl["new_name"].strip():
                title = pl["new_name"].strip()

        elif pt == "runtime.user_intent.accepted":
            text = _extract_muse_message_text(pl.get("model_messages"))
            if text:
                flush_pending_assistant(ts)
                turns.append(
                    TurnRecord(
                        turn_index=len(turns),
                        role="user",
                        timestamp=ts,
                        text=text,
                    )
                )
                seen_user_texts.add(text[:200])

        elif pt == "runtime.session":
            ev = pl.get("event")
            if not isinstance(ev, dict):
                continue
            kind = ev.get("kind")

            if kind == "started":
                prompt = ev.get("prompt")
                if isinstance(prompt, str) and prompt.strip():
                    p_txt = prompt.strip()
                    if p_txt[:200] not in seen_user_texts:
                        flush_pending_assistant(ts)
                        turns.append(
                            TurnRecord(
                                turn_index=len(turns),
                                role="user",
                                timestamp=ts,
                                text=p_txt,
                            )
                        )
                        seen_user_texts.add(p_txt[:200])

            elif kind in ("reasoning_committed", "reasoning_summary_committed"):
                rtext = ev.get("text")
                if isinstance(rtext, str) and rtext.strip():
                    pending_thinking.append(rtext.strip())

            elif kind == "assistant_tool_calls_committed":
                raw_tcs = ev.get("tool_calls")
                if isinstance(raw_tcs, list):
                    for tc_obj in raw_tcs:
                        if not isinstance(tc_obj, dict):
                            continue
                        tname = str(
                            tc_obj.get("name")
                            or tc_obj.get("tool_name")
                            or (tc_obj.get("function") or {}).get("name")
                            or "tool"
                        )
                        call_id = (
                            str(tc_obj.get("id") or tc_obj.get("call_id") or "")
                            or None
                        )
                        args = (
                            tc_obj.get("arguments")
                            or tc_obj.get("args")
                            or tc_obj.get("input")
                            or (tc_obj.get("function") or {}).get("arguments")
                        )
                        tc = build_tool_summary(
                            tname, args, content_cfg, call_id=call_id
                        )
                        pending_tools.append(tc)
                        if call_id:
                            tool_by_call_id[call_id] = tc

            elif kind == "tool_result_batch_committed":
                results = ev.get("results")
                if isinstance(results, list):
                    for res in results:
                        if not isinstance(res, dict):
                            continue
                        cid = (
                            str(
                                res.get("call_id")
                                or res.get("tool_call_id")
                                or ""
                            )
                            or None
                        )
                        is_err = bool(res.get("is_error") or res.get("error"))
                        out = (
                            res.get("error")
                            or res.get("output")
                            or res.get("content")
                        )
                        st, preview = summarize_tool_output(
                            out,
                            status="error" if is_err else None,
                            max_chars=content_cfg.max_tool_output_chars,
                        )
                        if cid and cid in tool_by_call_id:
                            tc = tool_by_call_id[cid]
                            tc.status = st or tc.status
                            if preview:
                                tc.output_preview = preview

            elif kind == "assistant_message_committed":
                atext = str(ev.get("text") or "").strip()
                if not atext and not pending_thinking and not pending_tools:
                    continue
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
                        text=atext,
                        thinking=thinking_str,
                        tool_calls=list(pending_tools),
                    )
                )
                pending_thinking.clear()
                pending_tools.clear()

            elif kind == "model_completed":
                if isinstance(ev.get("model"), str) and ev["model"].strip():
                    model = ev["model"].strip()

            elif (
                kind == "memory_reminder_child_session_linked"
                and not parent_session_id
                and ev.get("child_session_id") == source.session_id
                and ev.get("parent_session_id")
            ):
                parent_session_id = str(ev["parent_session_id"])

    flush_pending_assistant(ended_at)

    if collection_cfg.exclude_empty_sessions and not turns:
        return None

    if started_at is None and ended_at is None:
        try:
            mtime_iso = parse_timestamp(source.path.stat().st_mtime)
        except OSError:
            mtime_iso = None
        started_at = mtime_iso
        ended_at = mtime_iso

    if not title:
        for t in turns:
            if t.role == "user" and t.text.strip():
                title = t.text.strip().splitlines()[0][:120]
                break

    return SessionRecord(
        session_uid=f"muse:{source.profile}:{source.session_id}",
        harness="muse",
        profile=source.profile,
        session_id=source.session_id,
        record_kind="subagent_transcript"
        if source.is_subagent
        else "transcript",
        source_path=str(source.path),
        raw_workspace_path=raw_workspace,
        parent_session_id=parent_session_id,
        is_subagent=source.is_subagent,
        title=title,
        git_branch=git_branch,
        model=model,
        started_at=started_at,
        ended_at=ended_at,
        turns=turns,
    )
