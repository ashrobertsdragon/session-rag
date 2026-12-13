"""Read-only filesystem projection of a project catalog.

Renders sessions, artifacts, topics, entities, and claims as a navigable
Markdown/JSON tree so agents can browse history with `ls`, `cat`, and `grep`
instead of pulling everything through tool calls (AWS Strands Stash style).
The projection is a one-shot snapshot: it never writes back to the catalog,
and every file carries the stable `session-rag://` URI of its source record.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from session_rag.config import AppConfig
from session_rag.models import CONTENT_TRUST_NOTICE
from session_rag.project_resolver import ProjectResolver
from session_rag.store import SCHEMA_VERSION, ProjectCatalog, RegistryStore
from session_rag.uris import (
    artifact_uri,
    chunk_uri,
    entities_uri,
    session_turns_uri,
    topics_uri,
)

VALID_SECTIONS = ("sessions", "artifacts", "topics", "entities", "claims")
_OWNERSHIP_MARKER = ".session-rag-projection"
_MAX_FILENAME_BASE = 220


def safe_filename(value: str, used: set[str]) -> str:
    """Build a collision-free percent-encoded filename for a value."""
    name = quote(value, safe="")
    if not name or name in {".", ".."}:
        name = "_empty"
    if len(name) > _MAX_FILENAME_BASE:
        suffix = "~" + hashlib.sha256(value.encode()).hexdigest()[:16]
        prefix = name[: _MAX_FILENAME_BASE - len(suffix)]
        escape = prefix.rfind("%")
        if escape >= 0 and len(prefix) - escape < 3:
            prefix = prefix[:escape]
        name = prefix + suffix
    base = name
    counter = 2
    while name in used:
        name = f"{base}~{counter}"
        counter += 1
    used.add(name)
    return name


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _render_turn(turn: dict[str, Any]) -> str:
    lines = [f"## Turn {turn['turn_index']} — {turn['role']}"]
    meta = " ".join(
        part
        for part in (
            f"timestamp={turn['timestamp']}" if turn["timestamp"] else "",
            f"model={turn['model']}" if turn["model"] else "",
        )
        if part
    )
    if meta:
        lines.append(f"_{meta}_")
        lines.append("")
    if turn["thinking"]:
        lines.append("<thinking>")
        lines.append(str(turn["thinking"]))
        lines.append("</thinking>")
        lines.append("")
    tools = turn["tool_calls"] or []
    if tools:
        lines.append("Tools:")
        for call in tools:
            name = (
                call.get("tool_name") or call.get("name") or "?"
                if isinstance(call, dict)
                else str(call)
            )
            target = ""
            if isinstance(call, dict) and call.get("target"):
                target = f" {call['target']}"
            lines.append(f"- {name}{target}")
        lines.append("")
    lines.append(str(turn["text"] or ""))
    lines.append("")
    return "\n".join(lines)


def _project_sessions(cat: ProjectCatalog, slug: str) -> list[dict[str, Any]]:
    rows = cat.con.execute(
        """
        SELECT session_uid, harness, profile, session_id, record_kind,
               parent_session_id, is_subagent, agent_role, title, git_branch,
               worktree, model, started_at, ended_at, turn_count
        FROM sessions
        ORDER BY COALESCE(ended_at, started_at) DESC, session_uid ASC
        """
    ).fetchall()
    return [dict(r) for r in rows]


def _project_session_turns(
    cat: ProjectCatalog, session_uid: str
) -> list[dict[str, Any]]:
    rows = cat.con.execute(
        """
        SELECT turn_index, role, timestamp, model, text, thinking,"""
        """ tool_calls_json
        FROM turns
        WHERE session_uid = ?
        ORDER BY turn_index ASC
        """,
        (session_uid,),
    ).fetchall()
    out = []
    for r in rows:
        out.append(
            {
                "turn_index": int(r["turn_index"]),
                "role": r["role"],
                "timestamp": r["timestamp"],
                "model": r["model"],
                "text": str(r["text"] or ""),
                "thinking": str(r["thinking"]) if r["thinking"] else None,
                "tool_calls": json.loads(r["tool_calls_json"] or "[]"),
            }
        )
    return out


def _session_summary(
    cat: ProjectCatalog, session_uid: str
) -> dict[str, Any] | None:
    row = cat.con.execute(
        """
        SELECT title, text, recipe_version FROM summaries
        WHERE level = 'session' AND session_uid = ?
        LIMIT 1
        """,
        (session_uid,),
    ).fetchone()
    return dict(row) if row else None


def _write_sessions(
    cat: ProjectCatalog,
    slug: str,
    root: Path,
    turns_per_file: int,
) -> dict[str, Any]:
    sessions = _project_sessions(cat, slug)
    used: set[str] = set()
    entries: list[dict[str, Any]] = []
    file_count = 0
    for s in sessions:
        uid = str(s["session_uid"])
        dirname = safe_filename(uid, used)
        sdir = root / "sessions" / dirname
        uri = session_turns_uri(slug, uid)
        meta = {
            "session_uid": uid,
            "uri": uri,
            "path": f"sessions/{dirname}",
            "harness": s["harness"],
            "profile": s["profile"],
            "session_id": s["session_id"],
            "record_kind": s["record_kind"],
            "parent_session_id": s["parent_session_id"],
            "is_subagent": bool(s["is_subagent"]),
            "agent_role": s["agent_role"],
            "title": s["title"],
            "git_branch": s["git_branch"],
            "worktree": s["worktree"],
            "model": s["model"],
            "started_at": s["started_at"],
            "ended_at": s["ended_at"],
            "turn_count": int(s["turn_count"]),
        }
        summary = _session_summary(cat, uid)
        if summary:
            _write_text(
                sdir / "summary.md",
                f"# {summary['title'] or s['title'] or uid}\n\n"
                f"> Source: {uri}\n"
                f"> Recipe: {summary['recipe_version']}\n\n"
                f"{summary['text']}\n",
            )
            file_count += 1
        turns = _project_session_turns(cat, uid)
        turn_files: list[str] = []
        for offset in range(0, len(turns), turns_per_file):
            window = turns[offset : offset + turns_per_file]
            start, end = window[0]["turn_index"], window[-1]["turn_index"]
            fname = f"{start:04d}-{end:04d}.md"
            body = "".join(_render_turn(t) for t in window)
            _write_text(
                sdir / "turns" / fname,
                f"> Source: {session_turns_uri(slug, uid, start, end)}"
                f"\n\n{body}",
            )
            file_count += 1
            turn_files.append(f"sessions/{dirname}/turns/{fname}")
        meta["turn_files"] = turn_files
        _write_json(sdir / "meta.json", meta)
        file_count += 1
        entries.append(meta)
    _write_json(
        root / "sessions" / "index.json",
        {
            "project_slug": slug,
            "session_count": len(entries),
            "sessions": entries,
        },
    )
    return {"count": len(entries), "files": file_count + 1}


def _write_artifacts(
    cat: ProjectCatalog, slug: str, root: Path
) -> dict[str, Any]:
    rows = cat.con.execute(
        """
        SELECT artifact_uid, harness, profile, record_kind, artifact_name,
               session_id, title, summary, updated_at, content
        FROM artifacts
        ORDER BY COALESCE(updated_at, '') DESC, artifact_uid ASC
        """
    ).fetchall()
    used: set[str] = set()
    entries: list[dict[str, Any]] = []
    for r in rows:
        uid = str(r["artifact_uid"])
        fname = safe_filename(uid, used) + ".md"
        uri = artifact_uri(slug, uid)
        _write_text(
            root / "artifacts" / fname,
            f"# {r['title'] or r['artifact_name']}\n\n"
            f"> Source: {uri}\n"
            f"> Kind: {r['record_kind']} | Harness: {r['harness']} | "
            f"Updated: {r['updated_at']}\n\n"
            f"{str(r['content'] or '')}\n",
        )
        entries.append(
            {
                "artifact_uid": uid,
                "uri": uri,
                "path": f"artifacts/{fname}",
                "artifact_name": r["artifact_name"],
                "harness": r["harness"],
                "record_kind": r["record_kind"],
                "title": r["title"],
                "summary": r["summary"],
                "updated_at": r["updated_at"],
            }
        )
    _write_json(
        root / "artifacts" / "index.json",
        {
            "project_slug": slug,
            "artifact_count": len(entries),
            "artifacts": entries,
        },
    )
    return {"count": len(entries), "files": len(entries) + 1}


def _write_topics(cat: ProjectCatalog, slug: str, root: Path) -> dict[str, Any]:
    rows = cat.con.execute(
        """
        SELECT topic_id, branch, title, text, token_count,
               timestamp_start, timestamp_end, recipe_version, member_count
        FROM topics
        ORDER BY branch ASC
        """
    ).fetchall()
    used: set[str] = set()
    entries: list[dict[str, Any]] = []
    for r in rows:
        branch = str(r["branch"])
        fname = safe_filename(branch, used) + ".md"
        uri = topics_uri(slug, branch)
        members = cat.con.execute(
            """
            SELECT s.session_uid, s.title, s.harness, s.started_at, s.ended_at
            FROM topic_members m JOIN sessions s ON s.session_uid ="""
            """ m.session_uid
            WHERE m.topic_id = ?
            ORDER BY s.session_uid ASC
            """,
            (str(r["topic_id"]),),
        ).fetchall()
        member_lines = "\n".join(
            f"- [{m['session_uid']}]"
            f"({session_turns_uri(slug, str(m['session_uid']))})"
            f" — {m['title'] or '(untitled)'} ({m['harness']})"
            for m in members
        )
        _write_text(
            root / "topics" / fname,
            f"# {r['title']}\n\n"
            f"> Source: {uri}\n"
            f"> Branch: `{branch}` | Members: {r['member_count']} | "
            f"Span: {r['timestamp_start']} → {r['timestamp_end']}\n\n"
            f"{r['text']}\n\n"
            f"## Member sessions\n\n{member_lines or '(none)'}\n",
        )
        entries.append(
            {
                "branch": branch,
                "uri": uri,
                "path": f"topics/{fname}",
                "title": r["title"],
                "member_count": int(r["member_count"]),
            }
        )
    _write_json(
        root / "topics" / "index.json",
        {"project_slug": slug, "topic_count": len(entries), "topics": entries},
    )
    return {"count": len(entries), "files": len(entries) + 1}


def _write_entities(
    cat: ProjectCatalog, slug: str, root: Path
) -> dict[str, Any]:
    rows = cat.con.execute(
        """
        SELECT entity_id, entity_type, name, description, mention_count,
               extractor_version
        FROM entities
        ORDER BY mention_count DESC, name ASC
        """
    ).fetchall()
    rel_rows = cat.con.execute(
        """
        SELECT source_entity_id, relation,"""
        """ target_entity_id, description, strength
        FROM entity_relations
        ORDER BY relation_id ASC
        """
    ).fetchall()
    relations: dict[str, list[dict[str, Any]]] = {}
    for rel in rel_rows:
        relations.setdefault(str(rel["source_entity_id"]), []).append(
            {
                "direction": "out",
                "relation": str(rel["relation"]),
                "entity_id": str(rel["target_entity_id"]),
                "strength": rel["strength"],
            }
        )
        relations.setdefault(str(rel["target_entity_id"]), []).append(
            {
                "direction": "in",
                "relation": str(rel["relation"]),
                "entity_id": str(rel["source_entity_id"]),
                "strength": rel["strength"],
            }
        )
    mention_rows = cat.con.execute(
        """
        SELECT entity_id, chunk_id FROM entity_mentions
        ORDER BY entity_id ASC, chunk_id ASC
        """
    ).fetchall()
    mentions: dict[str, list[str]] = {}
    for m in mention_rows:
        mentions.setdefault(str(m["entity_id"]), []).append(str(m["chunk_id"]))
    entries = [
        {
            "entity_id": str(r["entity_id"]),
            "uri": entities_uri(slug, str(r["entity_id"])),
            "entity_type": str(r["entity_type"]),
            "name": str(r["name"]),
            "description": str(r["description"]),
            "mention_count": int(r["mention_count"]),
            "mention_uris": [
                chunk_uri(slug, cid)
                for cid in mentions.get(str(r["entity_id"]), [])
            ],
            "relations": relations.get(str(r["entity_id"]), []),
            "extractor_version": r["extractor_version"],
        }
        for r in rows
    ]
    _write_json(
        root / "entities" / "index.json",
        {
            "project_slug": slug,
            "entity_count": len(entries),
            "entities": entries,
        },
    )
    return {"count": len(entries), "files": 1}


def _write_claims(cat: ProjectCatalog, slug: str, root: Path) -> dict[str, Any]:
    rows = cat.con.execute(
        """
        SELECT claim_id, chunk_id, session_uid, artifact_uid, harness, profile,
               record_kind, claim_type, statement, speaker_role, turn_start,
               turn_end, recorded_start, recorded_end, event_at, confidence,
               extractor_version
        FROM claims
        ORDER BY COALESCE(recorded_start, '') DESC, claim_id ASC
        """
    ).fetchall()
    rel_rows = cat.con.execute(
        """
        SELECT source_claim_id, relation, target_claim_id, confidence
        FROM claim_relations
        ORDER BY relation_id ASC
        """
    ).fetchall()
    relations: dict[str, list[dict[str, Any]]] = {}
    for rel in rel_rows:
        relations.setdefault(str(rel["source_claim_id"]), []).append(
            {
                "relation": str(rel["relation"]),
                "claim_id": str(rel["target_claim_id"]),
                "confidence": rel["confidence"],
            }
        )
    entries = []
    for r in rows:
        entry: dict[str, Any] = {
            "claim_id": str(r["claim_id"]),
            "uri": chunk_uri(slug, str(r["chunk_id"])),
            "claim_type": str(r["claim_type"]),
            "statement": str(r["statement"]),
            "speaker_role": r["speaker_role"],
            "harness": r["harness"],
            "record_kind": r["record_kind"],
            "recorded_start": r["recorded_start"],
            "recorded_end": r["recorded_end"],
            "event_at": r["event_at"],
            "confidence": r["confidence"],
            "relations": relations.get(str(r["claim_id"]), []),
            "extractor_version": r["extractor_version"],
        }
        if (
            r["session_uid"]
            and r["turn_start"] is not None
            and r["turn_end"] is not None
        ):
            entry["turns_uri"] = session_turns_uri(
                slug,
                str(r["session_uid"]),
                int(r["turn_start"]),
                int(r["turn_end"]),
            )
        elif r["session_uid"]:
            entry["turns_uri"] = session_turns_uri(slug, str(r["session_uid"]))
        elif r["artifact_uid"]:
            entry["turns_uri"] = artifact_uri(slug, str(r["artifact_uid"]))
        else:
            entry["turns_uri"] = None
        entries.append(entry)
    _write_json(
        root / "claims" / "index.json",
        {"project_slug": slug, "claim_count": len(entries), "claims": entries},
    )
    return {"count": len(entries), "files": 1}


_README_TEMPLATE = """# {slug} — session history projection

READ-ONLY SNAPSHOT. This tree is a point-in-time rendering of the
`{slug}` catalog for browsing with `ls`, `cat`, and `grep`. Editing files
here changes nothing: re-project after the next sync to refresh.

{trust}

## Layout

- `index.json` — section counts and this snapshot's catalog fingerprint.
- `sessions/index.json` — every session with its URI, metadata, and paths.
- `sessions/<session>/meta.json` — one session's metadata and turn files.
- `sessions/<session>/summary.md` — extractive session summary, when present.
- `sessions/<session>/turns/NNNN-MMMM.md` — turn ranges, newest session first
  in the index. Each file's first line cites its `session-rag://` URI.
- `artifacts/index.json` + `artifacts/<artifact>.md` — plans, walkthroughs,
  memories with full content.
- `topics/index.json` + `topics/<branch>.md` — workstream summaries with
  member session links.
- `entities/index.json` — extracted entities with descriptions, mention
  chunk URIs, and relations (empty unless `[entities]` ran at sync).
- `claims/index.json` — extracted claims with provenance URIs and relations
  (empty unless `[claims]` ran at sync).

Filenames use percent-encoded record ids. Long names end in a stable hash,
and a `~2` suffix breaks collisions. Each `index.json` maps every `path`
back to its id and canonical URI. Mount this directory as a Stash source
folder to browse it from any supported harness.
"""


def _check_destination(root: Path, slug: str) -> None:
    if root.is_symlink():
        raise ValueError(f"Projection destination is a symlink: {root}")
    if not root.exists():
        return

    marker = root / _OWNERSHIP_MARKER
    expected = slug.encode()
    owned = False
    if root.is_dir():
        try:
            fd = os.open(marker, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            pass
        else:
            try:
                owned = stat.S_ISREG(os.fstat(fd).st_mode) and (
                    os.read(fd, len(expected) + 1) == expected
                )
            finally:
                os.close(fd)
    if not owned:
        raise ValueError(
            f"Projection destination {root} is not owned by {slug!r}. "
            "Use a fresh output directory."
        )


@contextmanager
def _projection_lock(root: Path) -> Generator[None, None, None]:
    digest = hashlib.sha256(root.name.encode()).hexdigest()
    lock_path = root.parent / f".session-rag-projection-{digest}.lock"
    fd = os.open(
        lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600
    )
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Invalid projection lock file: {lock_path}")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _publish_projection(staged: Path, root: Path, slug: str) -> None:
    with _projection_lock(root):
        _check_destination(root, slug)
        if not root.exists():
            staged.rename(root)
            return

        recovery_dir = Path(
            tempfile.mkdtemp(prefix=".session-rag-previous-", dir=root.parent)
        )
        previous = recovery_dir / root.name
        try:
            root.rename(previous)
            try:
                _check_destination(previous, slug)
                staged.rename(root)
            except BaseException as publish_error:
                try:
                    previous.rename(root)
                except OSError as recovery_error:
                    publish_error.add_note(
                        f"Previous projection is at {previous}: "
                        f"{recovery_error}"
                    )
                raise
        finally:
            if not previous.exists() and not previous.is_symlink():
                recovery_dir.rmdir()
        shutil.rmtree(recovery_dir)


def project_filesystem(
    cfg: AppConfig,
    project_target: str,
    out_dir: str | Path,
    sections: list[str] | None = None,
    turns_per_file: int = 50,
) -> dict[str, Any]:
    """Render a project's catalog as a read-only filesystem tree."""
    wanted = list(sections) if sections else list(VALID_SECTIONS)
    unknown = [s for s in wanted if s not in VALID_SECTIONS]
    if unknown:
        raise ValueError(f"Unknown projection section(s): {', '.join(unknown)}")
    if turns_per_file < 1:
        raise ValueError("turns_per_file must be at least 1")
    registered_paths: list[str] = []
    if cfg.registry_db_path.is_file():
        with RegistryStore(cfg.store_dir, read_only=True) as registry:
            resolver = ProjectResolver(
                cfg.projects, registry.existing_slugs_by_root()
            )
            project = resolver.resolve_slug_or_path(project_target)
            if entry := registry.get_project(project.project_slug):
                registered_paths = [entry["project_root"], *entry["aliases"]]
    else:
        project = ProjectResolver(cfg.projects).resolve_slug_or_path(
            project_target
        )
    slug = project.project_slug
    if not slug or slug in {".", ".."} or any(char in slug for char in "/\\\0"):
        raise ValueError(f"Unsafe project slug for projection: {slug!r}")

    proj_dir = cfg.project_dir(slug)
    catalog_path = proj_dir / "catalog.sqlite"
    if not catalog_path.is_file():
        raise FileNotFoundError(f"No catalog for project {slug!r}")

    out_base = Path(out_dir).expanduser()
    if out_base.is_symlink():
        raise ValueError(
            f"Projection output directory is a symlink: {out_base}"
        )
    out_base = out_base.resolve()
    root = out_base / slug
    protected = [catalog_path]
    protected.extend(
        Path(path)
        for path in (project.project_root, project.worktree, *registered_paths)
        if path
    )
    for path in protected:
        if path.absolute().is_relative_to(
            root
        ) or path.resolve().is_relative_to(root):
            raise ValueError(
                f"Projection destination {root} contains protected path {path}"
            )
    out_base.mkdir(parents=True, exist_ok=True)
    with _projection_lock(root):
        _check_destination(root, slug)
    staged = Path(
        tempfile.mkdtemp(prefix=".session-rag-staging-", dir=out_base)
    )
    try:
        summary = _render_projection(
            proj_dir, slug, staged, root, wanted, turns_per_file
        )
        _publish_projection(staged, root, slug)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    return summary


def _render_projection(
    proj_dir: Path,
    slug: str,
    staged: Path,
    root: Path,
    wanted: list[str],
    turns_per_file: int,
) -> dict[str, Any]:
    writers = {
        "sessions": lambda cat: _write_sessions(
            cat, slug, staged, turns_per_file
        ),
        "artifacts": lambda cat: _write_artifacts(cat, slug, staged),
        "topics": lambda cat: _write_topics(cat, slug, staged),
        "entities": lambda cat: _write_entities(cat, slug, staged),
        "claims": lambda cat: _write_claims(cat, slug, staged),
    }
    section_stats: dict[str, Any] = {}
    with ProjectCatalog(proj_dir, slug, read_only=True) as cat:
        cat.con.execute("BEGIN")
        chunk_count = cat.con.execute("SELECT COUNT(*) FROM chunks").fetchone()[
            0
        ]
        for name in wanted:
            section_stats[name] = writers[name](cat)
    generated_at = datetime.now(UTC).isoformat()
    _write_text(
        staged / "README.md",
        _README_TEMPLATE.format(slug=slug, trust=CONTENT_TRUST_NOTICE),
    )
    summary = {
        "project_slug": slug,
        "project_root": str(root),
        "generated_at": generated_at,
        "schema_version": SCHEMA_VERSION,
        "chunk_count": int(chunk_count),
        "sections": section_stats,
        "total_files": sum(s["files"] for s in section_stats.values()) + 3,
    }
    _write_json(staged / "index.json", summary)
    _write_text(staged / _OWNERSHIP_MARKER, slug)
    return summary
