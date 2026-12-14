"""Antigravity CLI parser.

Snapshots SQLite with WAL consistency; reads transcript.jsonl, FTS
fallback, and brain/*.md artifacts.
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

from session_rag.config import CollectionConfig, ContentConfig
from session_rag.filters import source_file_allowed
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

_TOOL_STEP_TYPES = frozenset(
    {
        "VIEW_FILE",
        "RUN_COMMAND",
        "CODE_ACTION",
        "LIST_DIRECTORY",
        "GREP_SEARCH",
        "SEARCH_WEB",
        "GENERIC",
    }
)


@dataclass(slots=True)
class AntigravitySummaryMeta:
    """Conversation metadata from conversation_summaries."""

    conversation_id: str
    title: str | None
    preview: str | None
    workspace_uri: str | None
    parent_conversation_id: str | None
    nesting_depth: int
    agent_name: str | None
    last_modified_time: str | None


def _snapshot_sqlite_readonly(db_path: Path) -> sqlite3.Connection | None:
    """Create a disk-backed SQLite snapshot, including committed WAL rows."""
    snapshot = sqlite3.connect("")
    snapshot.execute("PRAGMA temp_store=FILE")
    try:
        with closing(
            sqlite3.connect(
                f"{db_path.as_uri()}?mode=ro", uri=True, timeout=5.0
            )
        ) as live:
            live.backup(snapshot)
        return snapshot
    except sqlite3.Error as exc:
        logger.debug(
            "Direct read-only backup failed for %s (%s); trying temp copy",
            db_path,
            exc,
        )

    try:
        with tempfile.TemporaryDirectory(prefix="ag-db-snap-") as tmpdir:
            tmp_db = Path(tmpdir) / db_path.name
            shutil.copy2(db_path, tmp_db)
            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{db_path}{suffix}")
                if sidecar.is_file():
                    shutil.copy2(sidecar, Path(f"{tmp_db}{suffix}"))
            with closing(sqlite3.connect(str(tmp_db), timeout=5.0)) as copied:
                copied.backup(snapshot)
        return snapshot
    except (OSError, sqlite3.Error) as exc:
        snapshot.close()
        logger.warning("Failed to snapshot Antigravity DB %s: %s", db_path, exc)
        return None


def _first_workspace_uri(raw_uris: str | None) -> str | None:
    if not raw_uris:
        return None
    s = raw_uris.strip()
    if not s:
        return None
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, str) and item.strip():
                        return item.strip()
        except json.JSONDecodeError:
            pass
    return s


def load_antigravity_snapshot(
    ag_root: Path,
) -> tuple[dict[str, AntigravitySummaryMeta], sqlite3.Connection | None]:
    """Load conversation metadata from the summaries database.

    Returns the snapshot for FTS fallback queries.
    """
    db_path = ag_root / "conversation_summaries.db"
    if not source_file_allowed(db_path, ag_root):
        return {}, None
    resolved_db = db_path.resolve()
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(f"{resolved_db}{suffix}")
        if (
            sidecar.exists() or sidecar.is_symlink()
        ) and not source_file_allowed(sidecar, ag_root):
            return {}, None
    con = _snapshot_sqlite_readonly(resolved_db)
    if con is None:
        return {}, None

    summaries: dict[str, AntigravitySummaryMeta] = {}
    try:
        rows = con.execute(
            """
            SELECT conversation_id, title, preview, workspace_uris,
                   parent_conversation_id, nesting_depth, agent_name,
                   last_modified_time
            FROM conversation_summaries
            """
        ).fetchall()
        for row in rows:
            cid = str(row[0])
            summaries[cid] = AntigravitySummaryMeta(
                conversation_id=cid,
                title=str(row[1]).strip() or None if row[1] else None,
                preview=str(row[2]).strip() or None if row[2] else None,
                workspace_uri=_first_workspace_uri(row[3]),
                parent_conversation_id=str(row[4]).strip() or None
                if row[4]
                else None,
                nesting_depth=int(row[5] or 0),
                agent_name=str(row[6]).strip() or None if row[6] else None,
                last_modified_time=parse_timestamp(row[7]),
            )
    except sqlite3.Error as exc:
        logger.warning(
            "Could not query conversation_summaries in %s: %s", db_path, exc
        )
    return summaries, con


def parse_antigravity_transcript(
    transcript_path: Path,
    conversation_id: str,
    profile: str,
    meta: AntigravitySummaryMeta | None,
    content_cfg: ContentConfig,
    collection_cfg: CollectionConfig,
) -> SessionRecord | None:
    """Parse an Antigravity transcript.jsonl file.

    Reads brain/<id>/.system_generated/logs/transcript.jsonl.
    """
    is_subagent = bool(
        meta and (meta.parent_conversation_id or meta.nesting_depth > 0)
    )
    if is_subagent and not collection_cfg.include_subagents:
        return None

    turns: list[TurnRecord] = []
    started_at: str | None = None
    ended_at: str | None = None
    model: str | None = None

    for obj in iter_jsonl(transcript_path):
        step_type = str(obj.get("type") or "")
        ts = parse_timestamp(obj.get("created_at"))
        if ts:
            if started_at is None:
                started_at = ts
            ended_at = ts

        if step_type == "USER_INPUT":
            text = str(obj.get("content") or "").strip()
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

        elif step_type == "PLANNER_RESPONSE":
            text = str(obj.get("content") or "").strip()
            thinking_raw = obj.get("thinking")
            thinking = (
                thinking_raw.strip() if isinstance(thinking_raw, str) else None
            )
            if thinking == "":
                thinking = None
            step_model = obj.get("model")
            if isinstance(step_model, str) and step_model.strip():
                model = step_model.strip()

            tool_calls: list[ToolCallSummary] = []
            raw_tcs = obj.get("tool_calls")
            if isinstance(raw_tcs, list):
                for tc in raw_tcs:
                    if isinstance(tc, dict):
                        tool_calls.append(
                            build_tool_summary(
                                str(tc.get("name") or "tool"),
                                tc.get("args"),
                                content_cfg,
                            )
                        )
            if not text and not thinking and not tool_calls:
                continue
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

        elif step_type in _TOOL_STEP_TYPES:
            status_val: str | None = None
            if obj.get("exit_code") is not None:
                status_val = f"exit:{obj['exit_code']}"
            elif obj.get("error"):
                status_val = "error"
            elif obj.get("status"):
                raw_st = str(obj["status"]).lower()
                if "error" in raw_st or "fail" in raw_st:
                    status_val = "error"
                elif "done" in raw_st or "ok" in raw_st:
                    status_val = "ok"

            output_val = obj.get("error") or obj.get("content")
            st, preview = summarize_tool_output(
                output_val,
                status=status_val,
                max_chars=content_cfg.max_tool_output_chars,
            )

            if turns and turns[-1].role == "assistant":
                last_tcs = turns[-1].tool_calls
                matched = False
                for tc in last_tcs:
                    if tc.status is None:
                        tc.status = st
                        if preview and not tc.output_preview:
                            tc.output_preview = preview
                        matched = True
                        break
                if not matched and (st == "error" or step_type != "GENERIC"):
                    last_tcs.append(
                        ToolCallSummary(
                            tool_name=step_type.lower(),
                            status=st,
                            output_preview=preview,
                        )
                    )

    if collection_cfg.exclude_empty_sessions and not turns:
        return None

    title = meta.title if meta and meta.title else None
    if not title:
        for t in turns:
            if t.role == "user" and t.text.strip():
                title = t.text.strip().splitlines()[0][:120]
                break

    return SessionRecord(
        session_uid=f"antigravity:{profile}:{conversation_id}",
        harness="antigravity",
        profile=profile,
        session_id=conversation_id,
        record_kind="subagent_transcript" if is_subagent else "transcript",
        source_path=str(transcript_path),
        raw_workspace_path=meta.workspace_uri if meta else None,
        parent_session_id=meta.parent_conversation_id if meta else None,
        is_subagent=is_subagent,
        agent_role=meta.agent_name if meta else None,
        title=title,
        model=model,
        started_at=started_at or (meta.last_modified_time if meta else None),
        ended_at=ended_at or (meta.last_modified_time if meta else None),
        turns=turns,
    )


def parse_antigravity_fts_fallback(
    con: sqlite3.Connection,
    db_path: Path,
    conversation_id: str,
    profile: str,
    meta: AntigravitySummaryMeta | None,
    collection_cfg: CollectionConfig,
) -> SessionRecord | None:
    """Recover conversation text from conversations_fts.

    Used when transcript.jsonl is absent.
    """
    try:
        rows = con.execute(
            """
            SELECT conversation_id, user_body, agent_body, last_modified_time,
                workspace
            FROM conversations_fts
            WHERE conversation_id = ?
            ORDER BY CAST(chunk_index AS INTEGER), rowid
            """,
            (conversation_id,),
        )
        return _parse_fts_rows(
            rows, db_path, conversation_id, profile, meta, collection_cfg
        )
    except sqlite3.Error:
        return None


def iter_antigravity_fts_fallback(
    con: sqlite3.Connection,
    db_path: Path,
    profile: str,
    summaries: dict[str, AntigravitySummaryMeta],
    collection_cfg: CollectionConfig,
    seen_cids: set[str],
) -> Iterator[SessionRecord]:
    """Read fallback conversations in one scan of the snapshot."""
    try:
        rows = con.execute(
            """
            SELECT conversation_id, user_body, agent_body, last_modified_time,
                workspace
            FROM conversations_fts
            ORDER BY conversation_id, CAST(chunk_index AS INTEGER), rowid
            """
        )
        for cid, conversation_rows in groupby(
            rows, key=lambda row: str(row[0])
        ):
            if cid in seen_cids:
                continue
            session = _parse_fts_rows(
                conversation_rows,
                db_path,
                cid,
                profile,
                summaries.get(cid),
                collection_cfg,
            )
            if session is not None:
                yield session
    except sqlite3.Error as exc:
        logger.debug(
            "Could not read fallback conversations in %s: %s", db_path, exc
        )


def _parse_fts_rows(
    rows: Iterable[Sequence[str | int | float | bytes | None]],
    db_path: Path,
    conversation_id: str,
    profile: str,
    meta: AntigravitySummaryMeta | None,
    collection_cfg: CollectionConfig,
) -> SessionRecord | None:
    is_subagent = bool(
        meta and (meta.parent_conversation_id or meta.nesting_depth > 0)
    )
    if is_subagent and not collection_cfg.include_subagents:
        return None

    turns: list[TurnRecord] = []
    workspace: str | None = meta.workspace_uri if meta else None
    last_ts: str | None = meta.last_modified_time if meta else None

    for _cid, user_body, agent_body, lm_time, ws in rows:
        if not workspace and isinstance(ws, str) and ws.strip():
            workspace = ws.strip()
        ts = parse_timestamp(lm_time) or last_ts
        if ts:
            last_ts = ts
        if isinstance(user_body, str) and user_body.strip():
            turns.append(
                TurnRecord(
                    turn_index=len(turns),
                    role="user",
                    timestamp=ts,
                    text=user_body.strip(),
                )
            )
        if isinstance(agent_body, str) and agent_body.strip():
            turns.append(
                TurnRecord(
                    turn_index=len(turns),
                    role="assistant",
                    timestamp=ts,
                    text=agent_body.strip(),
                )
            )

    if collection_cfg.exclude_empty_sessions and not turns:
        return None

    return SessionRecord(
        session_uid=f"antigravity:{profile}:{conversation_id}",
        harness="antigravity",
        profile=profile,
        session_id=conversation_id,
        record_kind="fts_fallback",
        source_path=f"{db_path}#fts:{conversation_id}",
        raw_workspace_path=workspace,
        parent_session_id=meta.parent_conversation_id if meta else None,
        is_subagent=is_subagent,
        agent_role=meta.agent_name if meta else None,
        title=meta.title if meta else None,
        started_at=last_ts,
        ended_at=last_ts,
        turns=turns,
    )


def parse_antigravity_artifact(
    md_path: Path,
    conversation_id: str,
    profile: str,
    meta: AntigravitySummaryMeta | None,
    *,
    source_root: Path | None = None,
) -> ArtifactRecord | None:
    """Parse a brain/<conversation_id>/*.md artifact.

    Also reads the optional sidecar .metadata.json file.
    """
    root = source_root or md_path.parent
    if not source_file_allowed(md_path, root):
        return None
    try:
        content = md_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        logger.warning(
            "Failed to read Antigravity artifact %s: %s", md_path, exc
        )
        return None
    if not content:
        return None

    summary: str | None = None
    updated_at: str | None = parse_timestamp(md_path.stat().st_mtime)
    meta_file = Path(f"{md_path}.metadata.json")
    if source_file_allowed(meta_file, root):
        try:
            mdata: dict[str, Any] = json.loads(
                meta_file.read_text(encoding="utf-8")
            )
            if (
                isinstance(mdata.get("summary"), str)
                and mdata["summary"].strip()
            ):
                summary = mdata["summary"].strip()
            if mdata.get("updatedAt"):
                updated_at = parse_timestamp(mdata["updatedAt"]) or updated_at
        except (OSError, json.JSONDecodeError):
            pass

    title = extract_markdown_title(content, md_path.stem)
    return ArtifactRecord(
        artifact_uid=f"antigravity:{profile}:artifact:{conversation_id}:{md_path.name}",
        harness="antigravity",
        profile=profile,
        record_kind="artifact",
        source_path=str(md_path),
        artifact_name=md_path.name,
        raw_workspace_path=meta.workspace_uri if meta else None,
        session_id=conversation_id,
        title=title,
        summary=summary,
        updated_at=updated_at,
        content=content,
    )
