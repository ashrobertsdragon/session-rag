"""Optional agf enrichment layer with paginated search per profile."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from session_rag.config import AgfConfig
from session_rag.models import SessionRecord

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AgfSessionMetadata:
    """Normalized agf session metadata for one session."""

    agent: str
    profile: str
    session_id: str
    project_path: str | None = None
    project_name: str | None = None
    git_branch: str | None = None
    worktree: str | None = None
    interactive: bool | None = None
    summaries: list[str] = field(default_factory=list)
    timestamp_ms: int | None = None


@dataclass(slots=True)
class AgfIndex:
    """Lookup index of agf session metadata by harness/profile/id."""

    records: dict[tuple[str, str, str], AgfSessionMetadata] = field(
        default_factory=dict
    )
    warnings: list[str] = field(default_factory=list)
    available: bool = False

    def lookup(
        self, harness: str, profile: str, session_id: str
    ) -> AgfSessionMetadata | None:
        """Return metadata for a session, with default-profile fallback."""
        hit = self.records.get((harness, profile, session_id))
        if hit is not None:
            return hit
        # Fall back to the default profile for the same session id.
        return self.records.get((harness, "default", session_id))

    def enrich_session(self, session: SessionRecord) -> bool:
        """Enrich a session record from agf metadata. Return True on hit."""
        meta = self.lookup(session.harness, session.profile, session.session_id)
        if meta is None:
            return False
        if not session.raw_workspace_path and meta.project_path:
            session.raw_workspace_path = meta.project_path
        if not session.git_branch and meta.git_branch:
            session.git_branch = meta.git_branch
        if not session.worktree and meta.worktree:
            session.worktree = meta.worktree
        if session.interactive is None and meta.interactive is not None:
            session.interactive = meta.interactive
        if meta.summaries and not session.agf_summaries:
            session.agf_summaries = list(meta.summaries)
        if not session.title and meta.summaries:
            session.title = meta.summaries[0].splitlines()[0][:120]
        return True


def _run_agf_paginated(
    binary: str,
    timeout: int,
    profile: str,
    agent_filter: str | None = None,
    env_overrides: dict[str, str] | None = None,
) -> tuple[list[AgfSessionMetadata], str | None]:
    results: list[AgfSessionMetadata] = []
    offset = 0
    page_size = 200
    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)

    while True:
        cmd = [
            binary,
            "search",
            "--include-summaries",
            "--include-non-interactive",
            "--limit",
            str(page_size),
            "--offset",
            str(offset),
        ]
        if agent_filter:
            cmd.extend(["--agent", agent_filter])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return results, f"agf invocation failed: {exc}"

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()[:200]
            return results, f"agf exited {proc.returncode}: {err}"

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return results, f"agf returned invalid JSON: {exc}"

        if not isinstance(payload, dict) or not payload.get("ok"):
            return results, "agf returned ok=false"

        data = payload.get("data") or {}
        sessions = data.get("sessions") or []
        for s in sessions:
            if not isinstance(s, dict):
                continue
            agent = str(s.get("agent") or "")
            sid = str(s.get("session_id") or "")
            if not agent or not sid:
                continue
            summaries = [
                str(x)
                for x in (s.get("summaries") or [])
                if isinstance(x, str) and x.strip()
            ]
            results.append(
                AgfSessionMetadata(
                    agent=agent,
                    profile=profile,
                    session_id=sid,
                    project_path=s.get("project_path"),
                    project_name=s.get("project_name"),
                    git_branch=s.get("git_branch"),
                    worktree=s.get("worktree"),
                    interactive=s.get("interactive"),
                    summaries=summaries,
                    timestamp_ms=s.get("timestamp_ms"),
                )
            )

        next_offset = data.get("next_offset")
        total = data.get("total")
        if (
            next_offset is None
            or not sessions
            or (isinstance(total, int) and next_offset >= total)
            or next_offset <= offset
        ):
            break
        offset = int(next_offset)

    return results, None


def collect_agf_index(
    agf_cfg: AgfConfig,
    claude_roots: dict[str, Path] | None = None,
) -> AgfIndex:
    """Fetch agf session metadata across default env and profiles."""
    index = AgfIndex()
    if not agf_cfg.enabled:
        return index
    if not agf_cfg.binary:
        index.warnings.append(
            "agf binary not found; skipping agf metadata enrichment"
        )
        return index

    binary = agf_cfg.binary
    if not (Path(binary).is_file() and os.access(binary, os.X_OK)):
        index.warnings.append(f"agf binary not executable: {binary}")
        return index

    index.available = True
    rows, err = _run_agf_paginated(
        binary, agf_cfg.timeout_seconds, profile="default"
    )
    if err:
        index.warnings.append(err)
    for r in rows:
        index.records[(r.agent, r.profile, r.session_id)] = r

    # Query each non-default Claude profile using CLAUDE_CONFIG_DIR
    for profile, root in (claude_roots or {}).items():
        if not root.is_dir():
            continue
        p_rows, p_err = _run_agf_paginated(
            binary,
            agf_cfg.timeout_seconds,
            profile=profile,
            agent_filter="claude",
            env_overrides={"CLAUDE_CONFIG_DIR": str(root)},
        )
        if p_err:
            index.warnings.append(f"agf claude profile '{profile}': {p_err}")
        for r in p_rows:
            index.records[(r.agent, profile, r.session_id)] = r

    return index
