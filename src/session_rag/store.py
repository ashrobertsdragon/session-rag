"""Two-tier project-first SQLite store.

Global registry plus per-project catalog (FTS5 + changelog).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import sqlite3
import time
from collections.abc import Generator, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from session_rag.chunking import TokenCounter, get_token_counter, split_passages
from session_rag.graph import (
    PRODUCED_DURING,
    SPAWNED_SUBAGENT,
    build_artifact_edges,
    build_session_edges,
    make_edge,
)
from session_rag.graph import (
    neighbors as graph_neighbors_query,
)
from session_rag.hierarchy import (
    SUMMARY_RECIPE_VERSION,
    SummaryDraft,
    summarize_artifact,
    summarize_session,
)
from session_rag.models import (
    ArtifactRecord,
    ChangelogEntry,
    ChunkRecord,
    ClaimRecord,
    ClaimRelation,
    EntityMention,
    EntityRecord,
    EntityRelation,
    GraphEdge,
    ProjectInfo,
    SessionRecord,
    ToolCallSummary,
    TurnRecord,
)
from session_rag.project_resolver import GLOBAL_SLUG, slug_candidates

SCHEMA_VERSION = "10"

_CHUNK_COLUMNS = (
    "chunk_id",
    "session_uid",
    "artifact_uid",
    "project_slug",
    "project_root",
    "project_name",
    "raw_workspace_path",
    "worktree",
    "text",
    "content_hash",
    "token_count",
    "char_count",
    "chunk_index",
    "total_chunks",
    "record_kind",
    "harness",
    "profile",
    "session_id",
    "parent_session_id",
    "is_subagent",
    "agent_role",
    "title",
    "git_branch",
    "model",
    "source_path",
    "artifact_name",
    "turn_start",
    "turn_end",
    "timestamp_start",
    "timestamp_end",
    "has_thinking",
    "has_tool_calls",
    "tool_names_json",
    "redaction_count",
    "context_text",
    "context_version",
)
_CHUNK_FTS_FIELDS = (
    "harness",
    "record_kind",
    "title",
    "artifact_name",
    "git_branch",
    "tool_names_json",
    "text",
    "context_text",
)
_PASSAGE_METADATA_FIELDS = (
    "session_uid",
    "artifact_uid",
    "project_slug",
    "harness",
    "record_kind",
)


_CHUNKS_FTS_COLUMNS_SQL = """chunk_id UNINDEXED,
    harness,
    record_kind UNINDEXED,
    title,
    artifact_name,
    git_branch,
    tool_names,
    text,
    context,
    tokenize = 'unicode61 remove_diacritics 2'"""


def _table_columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {
        str(r[1]) for r in con.execute(f"PRAGMA table_info({table})").fetchall()
    }


def _ensure_context_columns(con: sqlite3.Connection) -> None:
    """Add contextual-key columns to pre-v2 catalogs."""
    if "context_text" not in _table_columns(con, "chunks"):
        con.execute(
            "ALTER TABLE chunks ADD COLUMN context_text TEXT NOT NULL"
            " DEFAULT ''"
        )
    if "context_version" not in _table_columns(con, "chunks"):
        con.execute("ALTER TABLE chunks ADD COLUMN context_version TEXT")
    if "context" in _table_columns(con, "chunks_fts"):
        return

    rows = con.execute(
        """SELECT rowid, chunk_id, harness, record_kind, title, artifact_name,
                  git_branch, tool_names_json, text, context_text FROM chunks"""
    ).fetchall()
    con.execute("DROP TABLE chunks_fts")
    con.execute(
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(\n    "
        f"{_CHUNKS_FTS_COLUMNS_SQL}\n)"
    )
    con.executemany(
        """INSERT INTO chunks_fts (
            rowid, chunk_id, harness, record_kind, title, artifact_name,
            git_branch, tool_names, text, context)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                int(r[0]),
                str(r[1]),
                str(r[2]),
                str(r[3]),
                str(r[4] or ""),
                str(r[5] or ""),
                str(r[6] or ""),
                " ".join(json.loads(r[7] or "[]")),
                str(r[8]),
                str(r[9] or ""),
            )
            for r in rows
        ],
    )


def _migrate_catalog(con: sqlite3.Connection) -> None:
    _ensure_context_columns(con)
    if "passage_recipe" not in _table_columns(con, "chunks"):
        con.execute("ALTER TABLE chunks ADD COLUMN passage_recipe TEXT")
    changelog_columns = _table_columns(con, "chunk_changelog")
    for column in ("session_uid", "artifact_uid"):
        if column not in changelog_columns:
            con.execute(f"ALTER TABLE chunk_changelog ADD COLUMN {column} TEXT")

    con.execute(
        """DELETE FROM claims_fts WHERE NOT EXISTS (
               SELECT 1 FROM claims WHERE claims.claim_id = claims_fts.claim_id
           )"""
    )
    con.execute(
        """DELETE FROM passages_fts WHERE NOT EXISTS (
               SELECT 1 FROM passages
               WHERE passages.rowid = passages_fts.rowid
                 AND passages.passage_id = passages_fts.passage_id
           )"""
    )
    con.execute(
        """INSERT INTO passages_fts (rowid, passage_id, text)
           SELECT rowid, passage_id, text FROM passages
           WHERE NOT EXISTS (
               SELECT 1 FROM passages_fts
               WHERE passages_fts.rowid = passages.rowid
           )"""
    )
    con.execute(
        """UPDATE entities SET mention_count = (
            SELECT COUNT(*) FROM entity_mentions m
            WHERE m.entity_id = entities.entity_id
        )"""
    )
    con.execute("DELETE FROM entities WHERE mention_count = 0")
    con.execute(
        """DELETE FROM entities_fts WHERE NOT EXISTS (
               SELECT 1 FROM entities
               WHERE entities.entity_id = entities_fts.entity_id
           )"""
    )
    for kind, rows_table in (
        ("claims", "claims"),
        ("entities", "entity_mentions"),
    ):
        con.execute(
            f"""INSERT OR IGNORE INTO extraction_state
                (chunk_id, kind, content_hash, version)
                SELECT c.chunk_id, ?, c.content_hash, MIN(r.extractor_version)
                FROM chunks c JOIN {rows_table} r ON r.chunk_id = c.chunk_id
                GROUP BY c.chunk_id
                HAVING COUNT(*) = COUNT(r.extractor_version)
                   AND MIN(r.extractor_version) = MAX(r.extractor_version)""",
            (kind,),
        )


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat().replace("+00:00", "Z")


def _ensure_supported_schema(con: sqlite3.Connection) -> None:
    """Refuse catalogs written by a newer session-rag release.

    Running an old migrate path over a newer schema would silently
    mislabel it with the older version, so fail loudly instead.
    """
    has_meta = con.execute(
        "SELECT 1 FROM sqlite_schema "
        "WHERE type = 'table' AND name = 'catalog_meta'"
    ).fetchone()
    if has_meta is None:
        return
    row = con.execute(
        "SELECT value FROM catalog_meta WHERE key = 'schema_version'"
    ).fetchone()
    if row is None:
        return
    try:
        newer = int(str(row["value"])) > int(SCHEMA_VERSION)
    except ValueError:
        return
    if newer:
        raise RuntimeError(
            f"Catalog schema v{row['value']} is newer than this "
            f"session-rag supports (v{SCHEMA_VERSION}); upgrade "
            "session-rag instead of opening it."
        )


def ensure_private_dir(path: Path) -> None:
    """Create a directory with owner-only permissions.

    Ensure the target directory exists and uses mode 0700.
    """
    path.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)


def chmod_private_file(path: Path) -> None:
    """Restrict a file to owner-only 0600 permissions."""
    if path.exists():
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)


@contextlib.contextmanager
def _write_tx(con: sqlite3.Connection) -> Generator[None, None, None]:
    """Run a transaction with an explicit BEGIN IMMEDIATE lock.

    Concurrent writers wait on busy_timeout while it is held.
    """
    con.execute("BEGIN IMMEDIATE")
    try:
        yield
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def _connect_sqlite(
    db_path: Path, *, read_only: bool = False
) -> sqlite3.Connection:
    if read_only:
        con = sqlite3.connect(
            f"{db_path.resolve().as_uri()}?mode=ro",
            uri=True,
            timeout=30.0,
            isolation_level=None,
        )
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        return con
    ensure_private_dir(db_path.parent)
    con = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        deadline = time.monotonic() + 30.0
        while True:
            try:
                con.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as exc:
                if (
                    exc.sqlite_errorcode != sqlite3.SQLITE_BUSY
                    or time.monotonic() >= deadline
                ):
                    raise
                time.sleep(0.05)
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA foreign_keys=ON")
    except BaseException:
        con.close()
        raise
    chmod_private_file(db_path)
    for suffix in ("-wal", "-shm"):
        chmod_private_file(Path(f"{db_path}{suffix}"))
    return con


REGISTRY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    project_slug   TEXT PRIMARY KEY,
    project_root   TEXT NOT NULL,
    project_name   TEXT NOT NULL,
    harnesses_json TEXT NOT NULL DEFAULT '[]',
    session_count  INTEGER NOT NULL DEFAULT 0,
    artifact_count INTEGER NOT NULL DEFAULT 0,
    chunk_count    INTEGER NOT NULL DEFAULT 0,
    last_synced_at TEXT,
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_projects_root ON projects(project_root);

CREATE TABLE IF NOT EXISTS project_aliases (
    raw_path      TEXT PRIMARY KEY,
    project_slug  TEXT NOT NULL REFERENCES projects(project_slug)
        ON DELETE CASCADE,
    alias_kind    TEXT NOT NULL DEFAULT 'workspace',
    last_seen_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS source_files (
    source_path    TEXT PRIMARY KEY,
    harness        TEXT NOT NULL,
    profile        TEXT NOT NULL,
    record_kind    TEXT NOT NULL,
    project_slug   TEXT,
    mtime_ns       INTEGER NOT NULL,
    size_bytes     INTEGER NOT NULL,
    sha256         TEXT NOT NULL,
    status         TEXT NOT NULL,
    error_message  TEXT,
    last_synced_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_source_files_project
    ON source_files(project_slug);
"""


_PROJECT_CATALOG_SCHEMA_TEMPLATE = """
CREATE TABLE IF NOT EXISTS catalog_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_uid        TEXT PRIMARY KEY,
    harness            TEXT NOT NULL,
    profile            TEXT NOT NULL,
    session_id         TEXT NOT NULL,
    record_kind        TEXT NOT NULL,
    source_path        TEXT NOT NULL,
    project_slug       TEXT NOT NULL,
    project_root       TEXT NOT NULL,
    project_name       TEXT NOT NULL,
    raw_workspace_path TEXT,
    worktree           TEXT,
    parent_session_id  TEXT,
    is_subagent        INTEGER NOT NULL DEFAULT 0,
    agent_role         TEXT,
    title              TEXT,
    git_branch         TEXT,
    model              TEXT,
    interactive        INTEGER,
    agf_summaries_json TEXT NOT NULL DEFAULT '[]',
    started_at         TEXT,
    ended_at           TEXT,
    turn_count         INTEGER NOT NULL DEFAULT 0,
    redaction_count    INTEGER NOT NULL DEFAULT 0,
    collected_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS turns (
    session_uid     TEXT NOT NULL REFERENCES sessions(session_uid)
        ON DELETE CASCADE,
    turn_index      INTEGER NOT NULL,
    role            TEXT NOT NULL,
    timestamp       TEXT,
    model           TEXT,
    text            TEXT NOT NULL,
    thinking        TEXT,
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    redaction_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (session_uid, turn_index)
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_uid       TEXT PRIMARY KEY,
    harness            TEXT NOT NULL,
    profile            TEXT NOT NULL,
    record_kind        TEXT NOT NULL,
    source_path        TEXT NOT NULL,
    artifact_name      TEXT NOT NULL,
    project_slug       TEXT NOT NULL,
    project_root       TEXT NOT NULL,
    project_name       TEXT NOT NULL,
    raw_workspace_path TEXT,
    session_id         TEXT,
    title              TEXT,
    summary            TEXT,
    updated_at         TEXT,
    content            TEXT NOT NULL,
    redaction_count    INTEGER NOT NULL DEFAULT 0,
    collected_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id           TEXT PRIMARY KEY,
    session_uid        TEXT REFERENCES sessions(session_uid) ON DELETE CASCADE,
    artifact_uid       TEXT REFERENCES artifacts(artifact_uid)
        ON DELETE CASCADE,
    project_slug       TEXT NOT NULL,
    project_root       TEXT NOT NULL,
    project_name       TEXT NOT NULL,
    raw_workspace_path TEXT,
    worktree           TEXT,
    text               TEXT NOT NULL,
    content_hash       TEXT NOT NULL,
    token_count        INTEGER NOT NULL,
    char_count         INTEGER NOT NULL,
    chunk_index        INTEGER NOT NULL,
    total_chunks       INTEGER NOT NULL,
    record_kind        TEXT NOT NULL,
    harness            TEXT NOT NULL,
    profile            TEXT NOT NULL,
    session_id         TEXT,
    parent_session_id  TEXT,
    is_subagent        INTEGER NOT NULL DEFAULT 0,
    agent_role         TEXT,
    title              TEXT,
    git_branch         TEXT,
    model              TEXT,
    source_path        TEXT NOT NULL,
    artifact_name      TEXT,
    turn_start         INTEGER,
    turn_end           INTEGER,
    timestamp_start    TEXT,
    timestamp_end      TEXT,
    has_thinking       INTEGER NOT NULL DEFAULT 0,
    has_tool_calls     INTEGER NOT NULL DEFAULT 0,
    tool_names_json    TEXT NOT NULL DEFAULT '[]',
    redaction_count    INTEGER NOT NULL DEFAULT 0,
    collected_at       TEXT NOT NULL,
    context_text       TEXT NOT NULL DEFAULT '',
    context_version    TEXT,
    passage_recipe     TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    {chunks_fts_columns}
);

CREATE TABLE IF NOT EXISTS chunk_changelog (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id     TEXT NOT NULL,
    op           TEXT NOT NULL CHECK(op IN ('upsert', 'delete')),
    content_hash TEXT,
    recorded_at  TEXT NOT NULL,
    session_uid  TEXT,
    artifact_uid TEXT
);

CREATE TABLE IF NOT EXISTS extraction_state (
    chunk_id     TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    kind         TEXT NOT NULL CHECK(kind IN ('claims', 'entities')),
    content_hash TEXT NOT NULL,
    version      TEXT NOT NULL,
    PRIMARY KEY (chunk_id, kind)
);

CREATE TABLE IF NOT EXISTS summaries (
    summary_id       TEXT PRIMARY KEY,
    level            TEXT NOT NULL,
    session_uid      TEXT REFERENCES sessions(session_uid) ON DELETE CASCADE,
    artifact_uid     TEXT REFERENCES artifacts(artifact_uid) ON DELETE CASCADE,
    project_slug     TEXT NOT NULL,
    harness          TEXT NOT NULL,
    profile          TEXT NOT NULL,
    record_kind      TEXT NOT NULL,
    title            TEXT,
    text             TEXT NOT NULL,
    token_count      INTEGER NOT NULL DEFAULT 0,
    timestamp_start  TEXT,
    timestamp_end    TEXT,
    recipe_version   TEXT NOT NULL,
    collected_at     TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS summaries_fts USING fts5(
    summary_id UNINDEXED,
    harness,
    title,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS passages (
    passage_id   TEXT PRIMARY KEY,
    chunk_id     TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    session_uid  TEXT,
    artifact_uid TEXT,
    project_slug TEXT NOT NULL,
    harness      TEXT NOT NULL,
    record_kind  TEXT NOT NULL,
    passage_index INTEGER NOT NULL,
    text         TEXT NOT NULL,
    token_count  INTEGER NOT NULL DEFAULT 0
);

CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
    passage_id UNINDEXED,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS graph_edges (
    edge_id     TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_id   TEXT NOT NULL,
    relation    TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id   TEXT NOT NULL,
    collected_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id          TEXT PRIMARY KEY,
    chunk_id          TEXT NOT NULL REFERENCES chunks(chunk_id)
        ON DELETE CASCADE,
    session_uid       TEXT,
    artifact_uid      TEXT,
    project_slug      TEXT NOT NULL,
    harness           TEXT NOT NULL,
    profile           TEXT NOT NULL,
    record_kind       TEXT NOT NULL,
    claim_type        TEXT NOT NULL,
    statement         TEXT NOT NULL,
    speaker_role      TEXT,
    turn_start        INTEGER,
    turn_end          INTEGER,
    recorded_start    TEXT,
    recorded_end      TEXT,
    event_at          TEXT,
    confidence        REAL,
    extractor_version TEXT,
    collected_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claim_relations (
    relation_id       TEXT PRIMARY KEY,
    chunk_id          TEXT NOT NULL REFERENCES chunks(chunk_id)
        ON DELETE CASCADE,
    source_claim_id   TEXT NOT NULL REFERENCES claims(claim_id)
        ON DELETE CASCADE,
    relation          TEXT NOT NULL,
    target_claim_id   TEXT NOT NULL REFERENCES claims(claim_id)
        ON DELETE CASCADE,
    confidence        REAL,
    extractor_version TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS claims_fts USING fts5(
    claim_id UNINDEXED,
    statement,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS topics (
    topic_id        TEXT PRIMARY KEY,
    branch          TEXT NOT NULL,
    project_slug    TEXT NOT NULL,
    title           TEXT NOT NULL,
    text            TEXT NOT NULL,
    token_count     INTEGER NOT NULL DEFAULT 0,
    timestamp_start TEXT,
    timestamp_end   TEXT,
    recipe_version  TEXT NOT NULL,
    member_count    INTEGER NOT NULL DEFAULT 0,
    collected_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS topic_members (
    topic_id    TEXT NOT NULL REFERENCES topics(topic_id) ON DELETE CASCADE,
    session_uid TEXT NOT NULL REFERENCES sessions(session_uid)
        ON DELETE CASCADE,
    PRIMARY KEY (topic_id, session_uid)
);

CREATE VIRTUAL TABLE IF NOT EXISTS topics_fts USING fts5(
    topic_id UNINDEXED,
    title,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id         TEXT PRIMARY KEY,
    entity_type       TEXT NOT NULL,
    name              TEXT NOT NULL,
    normalized        TEXT NOT NULL,
    description       TEXT NOT NULL DEFAULT '',
    mention_count     INTEGER NOT NULL DEFAULT 0,
    extractor_version TEXT,
    collected_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entity_mentions (
    entity_id         TEXT NOT NULL REFERENCES entities(entity_id)
        ON DELETE CASCADE,
    chunk_id          TEXT NOT NULL REFERENCES chunks(chunk_id)
        ON DELETE CASCADE,
    session_uid       TEXT,
    extractor_version TEXT,
    PRIMARY KEY (entity_id, chunk_id)
);

CREATE TABLE IF NOT EXISTS entity_relations (
    relation_id       TEXT PRIMARY KEY,
    chunk_id          TEXT NOT NULL REFERENCES chunks(chunk_id)
        ON DELETE CASCADE,
    source_entity_id  TEXT NOT NULL REFERENCES entities(entity_id)
        ON DELETE CASCADE,
    relation          TEXT NOT NULL,
    target_entity_id  TEXT NOT NULL REFERENCES entities(entity_id)
        ON DELETE CASCADE,
    description       TEXT NOT NULL DEFAULT '',
    strength          REAL,
    extractor_version TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS entities_fts USING fts5(
    entity_id UNINDEXED,
    name,
    description,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE INDEX IF NOT EXISTS idx_sessions_ended ON sessions(ended_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_harness ON sessions(harness);
CREATE INDEX IF NOT EXISTS idx_graph_source
    ON graph_edges(source_type, source_id);
CREATE INDEX IF NOT EXISTS idx_graph_target
    ON graph_edges(target_type, target_id);
CREATE INDEX IF NOT EXISTS idx_claims_chunk ON claims(chunk_id);
CREATE INDEX IF NOT EXISTS idx_claims_session ON claims(session_uid);
CREATE INDEX IF NOT EXISTS idx_claims_type ON claims(claim_type);
CREATE INDEX IF NOT EXISTS idx_claim_relations_source
    ON claim_relations(source_claim_id);
CREATE INDEX IF NOT EXISTS idx_claim_relations_target
    ON claim_relations(target_claim_id);
CREATE INDEX IF NOT EXISTS idx_topics_branch ON topics(branch);
CREATE INDEX IF NOT EXISTS idx_topic_members_session
    ON topic_members(session_uid);
CREATE INDEX IF NOT EXISTS idx_entities_normalized
    ON entities(entity_type, normalized);
CREATE INDEX IF NOT EXISTS idx_entity_mentions_chunk
    ON entity_mentions(chunk_id);
CREATE INDEX IF NOT EXISTS idx_entity_relations_source
    ON entity_relations(source_entity_id);
CREATE INDEX IF NOT EXISTS idx_entity_relations_target
    ON entity_relations(target_entity_id);
CREATE INDEX IF NOT EXISTS idx_chunks_session ON chunks(session_uid);
CREATE INDEX IF NOT EXISTS idx_chunks_artifact ON chunks(artifact_uid);
CREATE INDEX IF NOT EXISTS idx_chunks_harness ON chunks(harness);
CREATE INDEX IF NOT EXISTS idx_changelog_seq ON chunk_changelog(seq);
CREATE INDEX IF NOT EXISTS idx_changelog_chunk_seq
    ON chunk_changelog(chunk_id, seq);
"""

PROJECT_CATALOG_SCHEMA_SQL = _PROJECT_CATALOG_SCHEMA_TEMPLATE.format(
    chunks_fts_columns=_CHUNKS_FTS_COLUMNS_SQL
)


class RegistryStore:
    """Global index of projects, aliases, and watermarks.

    Track registered projects, path aliases, and source file states.
    """

    def __init__(self, store_dir: Path, *, read_only: bool = False) -> None:
        """Initialize the registry, creating its database if needed."""
        self.store_dir = store_dir
        self.db_path = store_dir / "registry.sqlite"
        self.con = _connect_sqlite(self.db_path, read_only=read_only)
        if not read_only:
            self.con.executescript(REGISTRY_SCHEMA_SQL)

    def close(self) -> None:
        """Close the registry database connection."""
        self.con.close()

    def __enter__(self) -> RegistryStore:
        """Return this store for use as a context manager."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Close the store when exiting the context manager."""
        self.close()

    def existing_slugs_by_root(self) -> dict[str, str]:
        """Map known project roots to their slugs."""
        rows = self.con.execute(
            "SELECT project_root, project_slug FROM projects "
            "WHERE project_root != '' ORDER BY created_at, project_slug"
        ).fetchall()
        slugs: dict[str, str] = {}
        for row in rows:
            slugs.setdefault(str(row["project_root"]), str(row["project_slug"]))
        return slugs

    def reserve_project(self, project: ProjectInfo) -> str:
        """Atomically claim a slug and return the registered identity."""
        with _write_tx(self.con):
            slug = project.project_slug
            if not project.is_global:
                registered = self.slug_for_root(project.project_root)
                if registered:
                    slug = registered
                elif self._slug_owned_by_other(slug, project.project_root):
                    slug = next(
                        candidate
                        for candidate in slug_candidates(project.project_root)
                        if not self._slug_owned_by_other(
                            candidate, project.project_root
                        )
                    )
            self._upsert_project(project, slug)
        return slug

    def slug_for_root(self, root: str) -> str | None:
        """Look up the existing catalog slug for a canonical root."""
        if not root:
            return None
        row = self.con.execute(
            "SELECT project_slug FROM projects WHERE project_root = ? "
            "ORDER BY created_at, project_slug LIMIT 1",
            (root,),
        ).fetchone()
        return str(row["project_slug"]) if row else None

    def _slug_owned_by_other(self, slug: str, root: str) -> bool:
        if slug == GLOBAL_SLUG:
            return True
        row = self.con.execute(
            "SELECT project_root FROM projects WHERE project_slug = ?", (slug,)
        ).fetchone()
        return row is not None and row["project_root"] != root

    def upsert_project(self, project: ProjectInfo) -> None:
        """Insert or update a project and alias without reassigning its slug."""
        with _write_tx(self.con):
            if not project.is_global and self._slug_owned_by_other(
                project.project_slug, project.project_root
            ):
                raise ValueError(
                    f"Project slug already reserved: {project.project_slug}"
                )
            self._upsert_project(project, project.project_slug)

    def _upsert_project(self, project: ProjectInfo, slug: str) -> None:
        now = _utc_now()
        self.con.execute(
            """
            INSERT INTO projects
                (project_slug, project_root, project_name, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(project_slug) DO UPDATE SET
                project_root = CASE WHEN excluded.project_root != ''
                    THEN excluded.project_root
                    ELSE projects.project_root END,
                project_name = excluded.project_name
            """,
            (
                slug,
                project.project_root,
                project.project_name,
                now,
            ),
        )
        if project.raw_workspace_path:
            alias_kind = "worktree" if project.worktree else "workspace"
            self.con.execute(
                """
                INSERT INTO project_aliases
                    (raw_path, project_slug, alias_kind, last_seen_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(raw_path) DO UPDATE SET
                    project_slug = excluded.project_slug,
                    alias_kind = excluded.alias_kind,
                    last_seen_at = excluded.last_seen_at
                """,
                (
                    project.raw_workspace_path,
                    slug,
                    alias_kind,
                    now,
                ),
            )

    def update_project_stats(
        self,
        project_slug: str,
        harnesses: list[str],
        session_count: int,
        artifact_count: int,
        chunk_count: int,
        last_synced_at: str,
    ) -> None:
        """Refresh cached sync statistics for a project."""
        with _write_tx(self.con):
            self.con.execute(
                """
                UPDATE projects
                SET harnesses_json = ?,
                    session_count = ?,
                    artifact_count = ?,
                    chunk_count = ?,
                    last_synced_at = ?
                WHERE project_slug = ?
                """,
                (
                    json.dumps(sorted(set(harnesses))),
                    session_count,
                    artifact_count,
                    chunk_count,
                    last_synced_at,
                    project_slug,
                ),
            )

    @staticmethod
    def _row_to_project_dict(r: sqlite3.Row) -> dict[str, Any]:
        aliases = json.loads(r["aliases_json"]) if r["aliases_json"] else []
        return {
            "project_slug": r["project_slug"],
            "project_root": r["project_root"],
            "project_name": r["project_name"],
            "harnesses": json.loads(r["harnesses_json"]),
            "session_count": r["session_count"],
            "artifact_count": r["artifact_count"],
            "chunk_count": r["chunk_count"],
            "last_synced_at": r["last_synced_at"],
            "aliases": [a for a in aliases if a],
        }

    def list_projects(self) -> list[dict[str, Any]]:
        """List all registered projects with their aliases."""
        rows = self.con.execute(
            """
            SELECT p.*,
                   (SELECT json_group_array(raw_path)
                    FROM project_aliases a
                    WHERE a.project_slug = p.project_slug) AS aliases_json
            FROM projects p
            ORDER BY p.chunk_count DESC, p.project_slug ASC
            """
        ).fetchall()
        return [self._row_to_project_dict(r) for r in rows]

    def get_project(self, project_slug: str) -> dict[str, Any] | None:
        """Return one project by slug, or None when missing."""
        row = self.con.execute(
            """
            SELECT p.*,
                   (SELECT json_group_array(raw_path)
                    FROM project_aliases a
                    WHERE a.project_slug = p.project_slug) AS aliases_json
            FROM projects p
            WHERE p.project_slug = ?
            """,
            (project_slug,),
        ).fetchone()
        return self._row_to_project_dict(row) if row else None

    def delete_project(self, project_slug: str) -> dict[str, int]:
        """Delete a project's registry rows, aliases, and source states.

        Return per-table removed row counts.
        """
        with _write_tx(self.con):
            aliases = self.con.execute(
                "DELETE FROM project_aliases WHERE project_slug = ?",
                (project_slug,),
            ).rowcount
            sources = self.con.execute(
                "DELETE FROM source_files WHERE project_slug = ?",
                (project_slug,),
            ).rowcount
            projects = self.con.execute(
                "DELETE FROM projects WHERE project_slug = ?",
                (project_slug,),
            ).rowcount
        return {
            "projects": max(0, projects),
            "project_aliases": max(0, aliases),
            "source_files": max(0, sources),
        }

    def get_source_state(self, source_path: str) -> dict[str, Any] | None:
        """Return the recorded sync state for a source path."""
        row = self.con.execute(
            "SELECT * FROM source_files WHERE source_path = ?", (source_path,)
        ).fetchone()
        return dict(row) if row else None

    def upsert_source_state(
        self,
        source_path: str,
        harness: str,
        profile: str,
        record_kind: str,
        project_slug: str | None,
        mtime_ns: int,
        size_bytes: int,
        sha256: str,
        status: str,
        error_message: str | None = None,
    ) -> None:
        """Insert or update the sync state of a source file."""
        with _write_tx(self.con):
            self.con.execute(
                """
                INSERT INTO source_files (
                    source_path, harness, profile, record_kind,
                    project_slug, mtime_ns, size_bytes, sha256, status,
                    error_message, last_synced_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_path) DO UPDATE SET
                    harness = excluded.harness,
                    profile = excluded.profile,
                    record_kind = excluded.record_kind,
                    project_slug = excluded.project_slug,
                    mtime_ns = excluded.mtime_ns,
                    size_bytes = excluded.size_bytes,
                    sha256 = excluded.sha256,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    last_synced_at = excluded.last_synced_at
                """,
                (
                    source_path,
                    harness,
                    profile,
                    record_kind,
                    project_slug,
                    mtime_ns,
                    size_bytes,
                    sha256,
                    status,
                    error_message,
                    _utc_now(),
                ),
            )


@contextlib.contextmanager
def project_lock(project_dir: Path) -> Generator[None, None, None]:
    """Hold an exclusive flock for a project directory.

    Serialize concurrent hooks and syncs touching one project.
    """
    ensure_private_dir(project_dir.parent)
    ensure_private_dir(project_dir)
    lock_path = project_dir / ".sync.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_f:
        chmod_private_file(lock_path)
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=row["chunk_id"],
        session_uid=row["session_uid"],
        artifact_uid=row["artifact_uid"],
        project_slug=row["project_slug"],
        project_root=row["project_root"],
        project_name=row["project_name"],
        raw_workspace_path=row["raw_workspace_path"],
        worktree=row["worktree"],
        text=row["text"],
        content_hash=row["content_hash"],
        token_count=int(row["token_count"]),
        char_count=int(row["char_count"]),
        chunk_index=int(row["chunk_index"]),
        total_chunks=int(row["total_chunks"]),
        record_kind=row["record_kind"],
        harness=row["harness"],
        profile=row["profile"],
        session_id=row["session_id"],
        parent_session_id=row["parent_session_id"],
        is_subagent=bool(row["is_subagent"]),
        agent_role=row["agent_role"],
        title=row["title"],
        git_branch=row["git_branch"],
        model=row["model"],
        source_path=row["source_path"],
        artifact_name=row["artifact_name"],
        turn_start=row["turn_start"],
        turn_end=row["turn_end"],
        timestamp_start=row["timestamp_start"],
        timestamp_end=row["timestamp_end"],
        has_thinking=bool(row["has_thinking"]),
        has_tool_calls=bool(row["has_tool_calls"]),
        tool_names=json.loads(row["tool_names_json"] or "[]"),
        redaction_count=int(row["redaction_count"]),
        collected_at=row["collected_at"],
        context_text=row["context_text"] or "",
        context_version=row["context_version"],
    )


class ProjectCatalog:
    """Per-project SQLite catalog for one project.

    Unify all harnesses and record kinds in a single database.
    """

    def __init__(
        self, project_dir: Path, project_slug: str, *, read_only: bool = False
    ) -> None:
        """Open the catalog, creating and migrating it if needed."""
        self.project_dir = project_dir
        self.project_slug = project_slug
        self.db_path = project_dir / "catalog.sqlite"
        if read_only:
            self.con = _connect_sqlite(self.db_path, read_only=True)
            _ensure_supported_schema(self.con)
            return
        ensure_private_dir(project_dir.parent)
        self.con = _connect_sqlite(self.db_path)
        _ensure_supported_schema(self.con)
        has_meta = self.con.execute(
            "SELECT 1 FROM sqlite_schema "
            "WHERE type = 'table' AND name = 'catalog_meta'"
        ).fetchone()
        if (
            has_meta is not None
            and self.get_meta("schema_version") == SCHEMA_VERSION
            and self.get_meta("project_slug") == project_slug
        ):
            return
        self.con.executescript(PROJECT_CATALOG_SCHEMA_SQL)
        with _write_tx(self.con):
            if self.get_meta("schema_version") != SCHEMA_VERSION:
                _migrate_catalog(self.con)
                self.set_meta("schema_version", SCHEMA_VERSION, commit=False)
            if self.get_meta("project_slug") != project_slug:
                self.set_meta("project_slug", project_slug, commit=False)

    def close(self) -> None:
        """Close the catalog database connection."""
        self.con.close()

    def __enter__(self) -> ProjectCatalog:
        """Return this catalog for use as a context manager."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Close the catalog when exiting the context manager."""
        self.close()

    def get_meta(self, key: str) -> str | None:
        """Return a catalog metadata value by key."""
        row = self.con.execute(
            "SELECT value FROM catalog_meta WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str, commit: bool = True) -> None:
        """Store a catalog metadata key and value."""
        if commit and not self.con.in_transaction:
            with _write_tx(self.con):
                self.con.execute(
                    "INSERT INTO catalog_meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )
        else:
            self.con.execute(
                "INSERT INTO catalog_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def _replace_owner_chunks(
        self,
        owner_col: str,
        owner_uid: str,
        new_chunks: list[ChunkRecord],
        *,
        passage_tokens: int = 200,
        counter: TokenCounter | None = None,
    ) -> int:
        """Upsert one owner's chunks while preserving stable rows.

        Preserve derived rows for chunks whose content is unchanged.
        """
        now = _utc_now()
        tc = counter or get_token_counter()
        passage_recipe = f"1:{tc.name}:{passage_tokens}"
        old_rows = self.con.execute(
            f"SELECT rowid, * FROM chunks WHERE {owner_col} = ?", (owner_uid,)
        ).fetchall()
        old_chunks = {row["chunk_id"]: row for row in old_rows}
        new_ids = {c.chunk_id for c in new_chunks}
        removed = [row for cid, row in old_chunks.items() if cid not in new_ids]

        self._clear_chunk_extractions([row["chunk_id"] for row in removed])
        for row in removed:
            chunk_id = row["chunk_id"]
            self._delete_chunk_fts(row["rowid"], chunk_id)
            self._delete_passages(chunk_id)
            self.con.execute(
                "DELETE FROM chunks WHERE rowid = ?", (row["rowid"],)
            )
            self.con.execute(
                """INSERT INTO chunk_changelog
                       (chunk_id, op, content_hash, recorded_at,
                        session_uid, artifact_uid)
                   VALUES (?, 'delete', NULL, ?, ?, ?)""",
                (chunk_id, now, row["session_uid"], row["artifact_uid"]),
            )

        changed_count = len(removed)
        for chunk in new_chunks:
            previous = old_chunks.get(chunk.chunk_id)
            values = {
                column: json.dumps(chunk.tool_names)
                if column == "tool_names_json"
                else getattr(chunk, column)
                for column in _CHUNK_COLUMNS
            }
            content_changed = previous is None or (
                previous["content_hash"] != chunk.content_hash
                or previous["text"] != chunk.text
            )
            if previous is not None and not content_changed:
                if not chunk.context_text and chunk.context_version is None:
                    values["context_text"] = previous["context_text"]
                    values["context_version"] = previous["context_version"]
            elif previous is not None:
                self._clear_chunk_extractions([chunk.chunk_id])

            changed = (
                set(_CHUNK_COLUMNS)
                if previous is None
                else {
                    key
                    for key, value in values.items()
                    if previous[key] != value
                }
            )
            if changed:
                rowid = self._upsert_chunk(
                    values, chunk.collected_at, passage_recipe
                )
                self.con.execute(
                    """INSERT INTO chunk_changelog
                           (chunk_id, op, content_hash, recorded_at,
                            session_uid, artifact_uid)
                       VALUES (?, 'upsert', ?, ?, ?, ?)""",
                    (
                        chunk.chunk_id,
                        chunk.content_hash,
                        now,
                        chunk.session_uid,
                        chunk.artifact_uid,
                    ),
                )
                changed_count += 1
                if changed.intersection(_CHUNK_FTS_FIELDS):
                    self._index_chunk(rowid, chunk, str(values["context_text"]))
            elif (
                previous is not None
                and previous["passage_recipe"] != passage_recipe
            ):
                self.con.execute(
                    "UPDATE chunks SET passage_recipe = ? WHERE rowid = ?",
                    (passage_recipe, previous["rowid"]),
                )

            if (
                previous is None
                or previous["text"] != chunk.text
                or previous["passage_recipe"] != passage_recipe
            ):
                self._replace_chunk_passages(chunk, passage_tokens, tc)
            elif changed.intersection(_PASSAGE_METADATA_FIELDS):
                assignments = ", ".join(
                    f"{column} = ?" for column in _PASSAGE_METADATA_FIELDS
                )
                self.con.execute(
                    f"UPDATE passages SET {assignments} WHERE chunk_id = ?",
                    (
                        *[
                            values[column]
                            for column in _PASSAGE_METADATA_FIELDS
                        ],
                        chunk.chunk_id,
                    ),
                )
        return changed_count

    def _upsert_chunk(
        self,
        values: dict[str, str | int | bool | None],
        collected_at: str,
        passage_recipe: str,
    ) -> int:
        columns = (*_CHUNK_COLUMNS, "collected_at", "passage_recipe")
        placeholders = ", ".join("?" for _ in columns)
        updates = ", ".join(
            f"{column} = excluded.{column}" for column in columns[1:]
        )
        row = self.con.execute(
            f"""INSERT INTO chunks ({", ".join(columns)})
                VALUES ({placeholders})
                ON CONFLICT(chunk_id) DO UPDATE SET {updates}
                RETURNING rowid""",
            (*values.values(), collected_at, passage_recipe),
        ).fetchone()
        return int(row[0])

    def _delete_chunk_fts(self, rowid: int, chunk_id: str) -> None:
        deleted = self.con.execute(
            "DELETE FROM chunks_fts WHERE rowid = ?", (rowid,)
        )
        if deleted.rowcount == 0:
            self.con.execute(
                "DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk_id,)
            )

    def _index_chunk(
        self, rowid: int, chunk: ChunkRecord, context: str
    ) -> None:
        self._delete_chunk_fts(rowid, chunk.chunk_id)
        self.con.execute(
            """INSERT INTO chunks_fts (
                   rowid, chunk_id, harness, record_kind, title, artifact_name,
                   git_branch, tool_names, text, context
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                rowid,
                chunk.chunk_id,
                chunk.harness,
                chunk.record_kind,
                chunk.title or "",
                chunk.artifact_name or "",
                chunk.git_branch or "",
                " ".join(chunk.tool_names),
                chunk.text,
                context,
            ),
        )

    def _delete_passages(self, chunk_id: str) -> None:
        self.con.execute(
            """DELETE FROM passages_fts WHERE rowid IN (
                   SELECT rowid FROM passages WHERE chunk_id = ?
               )""",
            (chunk_id,),
        )
        self.con.execute("DELETE FROM passages WHERE chunk_id = ?", (chunk_id,))

    def _replace_chunk_passages(
        self, chunk: ChunkRecord, passage_tokens: int, counter: TokenCounter
    ) -> None:
        self._delete_passages(chunk.chunk_id)
        for index, text in enumerate(
            split_passages(chunk.text, passage_tokens, counter)
        ):
            passage_id = f"{chunk.chunk_id}:p{index}"
            rowid = self.con.execute(
                """INSERT INTO passages (
                       passage_id, chunk_id, session_uid, artifact_uid,
                       project_slug,
                       harness, record_kind, passage_index, text, token_count
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    passage_id,
                    chunk.chunk_id,
                    chunk.session_uid,
                    chunk.artifact_uid,
                    chunk.project_slug,
                    chunk.harness,
                    chunk.record_kind,
                    index,
                    text,
                    counter.count(text),
                ),
            ).lastrowid
            self.con.execute(
                "DELETE FROM passages_fts WHERE rowid = ? OR passage_id = ?",
                (rowid, passage_id),
            )
            self.con.execute(
                "INSERT INTO passages_fts (rowid, passage_id, text) "
                "VALUES (?, ?, ?)",
                (rowid, passage_id, text),
            )

    def _replace_summary(
        self,
        draft: SummaryDraft,
        *,
        session_uid: str | None,
        artifact_uid: str | None,
        harness: str,
        profile: str,
        record_kind: str,
        title: str | None,
        collected_at: str,
    ) -> None:
        """Replace one summary node and its FTS row.

        Call this inside the owning upsert transaction.
        """
        row = self.con.execute(
            "SELECT rowid FROM summaries_fts WHERE summary_id = ?",
            (draft.summary_id,),
        ).fetchone()
        if row is not None:
            self.con.execute(
                "DELETE FROM summaries_fts WHERE rowid = ?", (int(row[0]),)
            )
        self.con.execute(
            "DELETE FROM summaries WHERE summary_id = ?", (draft.summary_id,)
        )
        cur = self.con.execute(
            """
            INSERT INTO summaries (
                summary_id, level, session_uid, artifact_uid, project_slug,
                harness, profile, record_kind, title, text, token_count,
                timestamp_start, timestamp_end, recipe_version, collected_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                draft.summary_id,
                draft.level,
                session_uid,
                artifact_uid,
                self.project_slug,
                harness,
                profile,
                record_kind,
                title,
                draft.text,
                draft.token_count,
                draft.timestamp_start,
                draft.timestamp_end,
                SUMMARY_RECIPE_VERSION,
                collected_at,
            ),
        )
        self.con.execute(
            """
            INSERT INTO summaries_fts (rowid, summary_id, harness, title, text)
            VALUES (?, ?, ?, ?, ?)
            """,
            (cur.lastrowid, draft.summary_id, harness, title or "", draft.text),
        )

    def _resolve_session_uid(
        self, harness: str, profile: str, session_id: str
    ) -> str | None:
        uid = f"{harness}:{profile}:{session_id}"
        row = self.con.execute(
            "SELECT 1 FROM sessions WHERE session_uid = ?", (uid,)
        ).fetchone()
        return uid if row else None

    def _store_edges(self, edges: list[GraphEdge], collected_at: str) -> None:
        self.con.executemany(
            """
            INSERT INTO graph_edges (
                edge_id, source_type, source_id, relation,
                target_type, target_id, collected_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(edge_id) DO UPDATE SET
                collected_at = excluded.collected_at
            """,
            [
                (
                    e.edge_id,
                    e.source_type,
                    e.source_id,
                    e.relation,
                    e.target_type,
                    e.target_id,
                    collected_at,
                )
                for e in edges
            ],
        )

    def _rebuild_session_edges(
        self, session: SessionRecord, collected_at: str
    ) -> None:
        uid = session.session_uid
        self.con.execute(
            """
            DELETE FROM graph_edges
            WHERE (source_type = 'session' AND source_id = ?)
               OR (relation IN (?, ?) AND target_type = 'session'
                  AND target_id = ?)
            """,
            (uid, SPAWNED_SUBAGENT, PRODUCED_DURING, uid),
        )
        edges = build_session_edges(session, self._resolve_session_uid)
        child_rows = self.con.execute(
            """
            SELECT session_uid FROM sessions
            WHERE harness = ? AND profile = ?
              AND parent_session_id = ? AND is_subagent != 0
            """,
            (session.harness, session.profile, session.session_id),
        ).fetchall()
        for row in child_rows:
            edges.append(
                make_edge(
                    "session",
                    uid,
                    SPAWNED_SUBAGENT,
                    "session",
                    str(row["session_uid"]),
                )
            )
        artifact_rows = self.con.execute(
            """
            SELECT artifact_uid FROM artifacts
            WHERE harness = ? AND profile = ? AND session_id = ?
            """,
            (session.harness, session.profile, session.session_id),
        ).fetchall()
        for row in artifact_rows:
            edges.append(
                make_edge(
                    "artifact",
                    str(row["artifact_uid"]),
                    PRODUCED_DURING,
                    "session",
                    uid,
                )
            )
        self._store_edges(edges, collected_at)

    def _rebuild_artifact_edges(
        self, artifact: ArtifactRecord, collected_at: str
    ) -> None:
        self.con.execute(
            "DELETE FROM graph_edges WHERE source_type = 'artifact' "
            "AND source_id = ?",
            (artifact.artifact_uid,),
        )
        self._store_edges(
            build_artifact_edges(artifact, self._resolve_session_uid),
            collected_at,
        )

    def graph_neighbors(
        self,
        node_type: str,
        node_id: str,
        relations: list[str] | tuple[str, ...] | None = None,
        direction: str = "both",
    ) -> list[GraphEdge]:
        """Return graph edges adjacent to the given node."""
        return graph_neighbors_query(
            self.con, node_type, node_id, relations, direction
        )

    def upsert_session(
        self,
        session: SessionRecord,
        chunks: list[ChunkRecord],
        *,
        passage_tokens: int = 200,
        counter: TokenCounter | None = None,
    ) -> int:
        """Upsert a session with its turns and chunks atomically.

        Return the count of changed chunks.
        """
        now = _utc_now()
        with _write_tx(self.con):
            self.con.execute(
                """
                INSERT INTO sessions (
                    session_uid, harness, profile, session_id,
                    record_kind, source_path, project_slug, project_root,
                    project_name, raw_workspace_path, worktree,
                    parent_session_id, is_subagent, agent_role, title,
                    git_branch, model, interactive, agf_summaries_json,
                    started_at, ended_at, turn_count, redaction_count,
                    collected_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_uid) DO UPDATE SET
                    record_kind = excluded.record_kind,
                    source_path = excluded.source_path,
                    project_root = excluded.project_root,
                    project_name = excluded.project_name,
                    raw_workspace_path = excluded.raw_workspace_path,
                    worktree = excluded.worktree,
                    parent_session_id = excluded.parent_session_id,
                    is_subagent = excluded.is_subagent,
                    agent_role = excluded.agent_role,
                    title = excluded.title,
                    git_branch = excluded.git_branch,
                    model = excluded.model,
                    interactive = excluded.interactive,
                    agf_summaries_json = excluded.agf_summaries_json,
                    started_at = excluded.started_at,
                    ended_at = excluded.ended_at,
                    turn_count = excluded.turn_count,
                    redaction_count = excluded.redaction_count,
                    collected_at = excluded.collected_at
                """,
                (
                    session.session_uid,
                    session.harness,
                    session.profile,
                    session.session_id,
                    session.record_kind,
                    session.source_path,
                    session.project_slug,
                    session.project_root,
                    session.project_name,
                    session.raw_workspace_path,
                    session.worktree,
                    session.parent_session_id,
                    int(session.is_subagent),
                    session.agent_role,
                    session.title,
                    session.git_branch,
                    session.model,
                    None
                    if session.interactive is None
                    else int(session.interactive),
                    json.dumps(session.agf_summaries),
                    session.started_at,
                    session.ended_at,
                    len(session.turns),
                    session.redaction_count,
                    now,
                ),
            )
            self.con.execute(
                "DELETE FROM turns WHERE session_uid = ?",
                (session.session_uid,),
            )
            for t in session.turns:
                self.con.execute(
                    """
                    INSERT INTO turns (
                        session_uid, turn_index, role, timestamp, model,
                        text, thinking, tool_calls_json, redaction_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session.session_uid,
                        t.turn_index,
                        t.role,
                        t.timestamp,
                        t.model,
                        t.text,
                        t.thinking,
                        json.dumps([tc.to_dict() for tc in t.tool_calls]),
                        t.redaction_count,
                    ),
                )
            self._rebuild_session_edges(session, now)
            self._replace_summary(
                summarize_session(session),
                session_uid=session.session_uid,
                artifact_uid=None,
                harness=session.harness,
                profile=session.profile,
                record_kind=session.record_kind,
                title=session.title,
                collected_at=now,
            )
            return self._replace_owner_chunks(
                "session_uid",
                session.session_uid,
                chunks,
                passage_tokens=passage_tokens,
                counter=counter,
            )

    def upsert_artifact(
        self,
        artifact: ArtifactRecord,
        chunks: list[ChunkRecord],
        *,
        passage_tokens: int = 200,
        counter: TokenCounter | None = None,
    ) -> int:
        """Upsert an artifact with its chunks atomically.

        Return the count of changed chunks.
        """
        now = _utc_now()
        with _write_tx(self.con):
            self.con.execute(
                """
                INSERT INTO artifacts (
                    artifact_uid, harness, profile, record_kind,
                    source_path, artifact_name, project_slug, project_root,
                    project_name, raw_workspace_path, session_id, title,
                    summary, updated_at, content, redaction_count,
                    collected_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(artifact_uid) DO UPDATE SET
                    source_path = excluded.source_path,
                    project_root = excluded.project_root,
                    project_name = excluded.project_name,
                    raw_workspace_path = excluded.raw_workspace_path,
                    session_id = excluded.session_id,
                    title = excluded.title,
                    summary = excluded.summary,
                    updated_at = excluded.updated_at,
                    content = excluded.content,
                    redaction_count = excluded.redaction_count,
                    collected_at = excluded.collected_at
                """,
                (
                    artifact.artifact_uid,
                    artifact.harness,
                    artifact.profile,
                    artifact.record_kind,
                    artifact.source_path,
                    artifact.artifact_name,
                    artifact.project_slug,
                    artifact.project_root,
                    artifact.project_name,
                    artifact.raw_workspace_path,
                    artifact.session_id,
                    artifact.title,
                    artifact.summary,
                    artifact.updated_at,
                    artifact.content,
                    artifact.redaction_count,
                    now,
                ),
            )
            self._rebuild_artifact_edges(artifact, now)
            self._replace_summary(
                summarize_artifact(artifact),
                session_uid=None,
                artifact_uid=artifact.artifact_uid,
                harness=artifact.harness,
                profile=artifact.profile,
                record_kind=artifact.record_kind,
                title=artifact.title,
                collected_at=now,
            )
            return self._replace_owner_chunks(
                "artifact_uid",
                artifact.artifact_uid,
                chunks,
                passage_tokens=passage_tokens,
                counter=counter,
            )

    def load_owner_contexts(
        self, owner_col: str, owner_uid: str
    ) -> dict[str, tuple[str, str, str | None]]:
        """Return stored context tuples per chunk id.

        The enrichment pass reuses stored contexts for unchanged chunks so
        repeat syncs do not regenerate context for stable content.
        """
        if owner_col not in ("session_uid", "artifact_uid"):
            raise ValueError(f"Invalid owner column {owner_col!r}")
        rows = self.con.execute(
            "SELECT chunk_id, content_hash, context_text, context_version "
            f"FROM chunks WHERE {owner_col} = ?",
            (owner_uid,),
        ).fetchall()
        return {
            str(r["chunk_id"]): (
                str(r["content_hash"]),
                str(r["context_text"] or ""),
                r["context_version"],
            )
            for r in rows
        }

    def owners_needing_enrichment(
        self, versions: dict[str, str], harnesses: set[str]
    ) -> list[tuple[str | None, str | None]]:
        """Return owners with stale or missing enrichment data."""
        if not versions or not harnesses:
            return []
        stale: list[str] = []
        params: list[str] = sorted(harnesses)
        if "enrichment" in versions:
            stale.append(
                "(c.context_version IS NOT ? OR trim(c.context_text) = '')"
            )
            params.append(versions["enrichment"])
        for kind in ("claims", "entities"):
            if kind in versions:
                stale.append(
                    """NOT EXISTS (SELECT 1 FROM extraction_state e
                                   WHERE e.chunk_id = c.chunk_id AND e.kind = ?
                                     AND e.content_hash = c.content_hash
                                     AND e.version = ?)"""
                )
                params.extend((kind, versions[kind]))
        placeholders = ",".join("?" for _ in harnesses)
        rows = self.con.execute(
            f"""SELECT DISTINCT c.session_uid, c.artifact_uid FROM chunks c
                WHERE c.harness IN ({placeholders}) AND ({" OR ".join(stale)})
                ORDER BY c.session_uid, c.artifact_uid""",
            params,
        )
        return [(row["session_uid"], row["artifact_uid"]) for row in rows]

    def session_turn_roles(self, session_uid: str) -> dict[int, str]:
        """Map each turn index of a session to its role."""
        rows = self.con.execute(
            "SELECT turn_index, role FROM turns WHERE session_uid = ?",
            (session_uid,),
        )
        return {int(row["turn_index"]): str(row["role"]) for row in rows}

    def update_chunk_contexts(self, chunks: list[ChunkRecord]) -> None:
        """Publish generated contexts for unchanged chunks.

        Skip chunks whose content no longer matches the model input.
        """
        now = _utc_now()
        with _write_tx(self.con):
            for chunk in chunks:
                if chunk.context_version is None:
                    continue
                row = self.con.execute(
                    """UPDATE chunks SET context_text = ?, context_version = ?
                       WHERE chunk_id = ? AND content_hash = ? AND text = ?
                         AND (context_text IS NOT ? OR context_version IS NOT ?)
                       RETURNING rowid, *""",
                    (
                        chunk.context_text,
                        chunk.context_version,
                        chunk.chunk_id,
                        chunk.content_hash,
                        chunk.text,
                        chunk.context_text,
                        chunk.context_version,
                    ),
                ).fetchone()
                if row is None:
                    continue
                live = _row_to_chunk(row)
                self._index_chunk(row["rowid"], live, chunk.context_text)
                self.con.execute(
                    """INSERT INTO chunk_changelog
                           (chunk_id, op, content_hash, recorded_at,
                            session_uid, artifact_uid)
                       VALUES (?, 'upsert', ?, ?, ?, ?)""",
                    (
                        live.chunk_id,
                        live.content_hash,
                        now,
                        live.session_uid,
                        live.artifact_uid,
                    ),
                )

    def _load_extraction_states(
        self, owner_col: str, owner_uid: str, kind: str
    ) -> dict[str, tuple[str, str | None]]:
        if owner_col not in ("session_uid", "artifact_uid"):
            raise ValueError(f"Invalid owner column {owner_col!r}")
        rows = self.con.execute(
            f"""SELECT c.chunk_id, c.content_hash, e.version
                FROM chunks c
                LEFT JOIN extraction_state e
                  ON e.chunk_id = c.chunk_id AND e.kind = ?
                  AND e.content_hash = c.content_hash
                WHERE c.{owner_col} = ?""",
            (kind, owner_uid),
        )
        return {
            str(row["chunk_id"]): (str(row["content_hash"]), row["version"])
            for row in rows
        }

    def load_claim_states(
        self, owner_col: str, owner_uid: str
    ) -> dict[str, tuple[str, str | None]]:
        """Return per-chunk claim extraction states for an owner."""
        return self._load_extraction_states(owner_col, owner_uid, "claims")

    def load_entity_states(
        self, owner_col: str, owner_uid: str
    ) -> dict[str, tuple[str, str | None]]:
        """Return per-chunk entity extraction states for an owner."""
        return self._load_extraction_states(owner_col, owner_uid, "entities")

    def _record_extraction_state(
        self, kind: str, versions: dict[str, str]
    ) -> None:
        self.con.executemany(
            """INSERT INTO extraction_state
                   (chunk_id, kind, content_hash, version)
               SELECT chunk_id, ?, content_hash, ?
               FROM chunks WHERE chunk_id = ?
               ON CONFLICT(chunk_id, kind) DO UPDATE SET
                   content_hash = excluded.content_hash,
                   version = excluded.version""",
            [
                (kind, version, chunk_id)
                for chunk_id, version in versions.items()
            ],
        )

    def _delete_extraction_state(self, kind: str, chunk_ids: list[str]) -> None:
        self.con.executemany(
            "DELETE FROM extraction_state WHERE chunk_id = ? AND kind = ?",
            [(chunk_id, kind) for chunk_id in chunk_ids],
        )

    def _clear_chunk_extractions(self, chunk_ids: list[str]) -> None:
        self._delete_chunk_claims(chunk_ids)
        self._delete_chunk_entities(chunk_ids)
        self.con.executemany(
            "DELETE FROM extraction_state WHERE chunk_id = ?",
            [(chunk_id,) for chunk_id in chunk_ids],
        )

    def _verify_extracted_content(self, extracted: dict[str, str]) -> None:
        for chunk_id, content_hash in extracted.items():
            row = self.con.execute(
                "SELECT content_hash FROM chunks WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            if row is None or row["content_hash"] != content_hash:
                raise ValueError(f"Chunk {chunk_id} changed during extraction")

    def delete_chunk_claims(self, chunk_ids: list[str]) -> None:
        """Delete claims and claim state for the given chunks."""
        with _write_tx(self.con):
            self._delete_chunk_claims(chunk_ids)
            self._delete_extraction_state("claims", chunk_ids)

    def insert_claims(
        self, claims: list[ClaimRecord], relations: list[ClaimRelation]
    ) -> None:
        """Insert claims with relations and record versions."""
        with _write_tx(self.con):
            self._insert_claims(claims, relations)
            self._record_extraction_state(
                "claims",
                {
                    c.chunk_id: c.extractor_version
                    for c in claims
                    if c.extractor_version
                },
            )

    def replace_chunk_claims(
        self,
        extracted: dict[str, str],
        version: str,
        claims: list[ClaimRecord],
        relations: list[ClaimRelation],
    ) -> None:
        """Publish claim results as one transaction.

        Record successful extractions, including empty results.
        """
        if not extracted:
            return
        with _write_tx(self.con):
            self._verify_extracted_content(extracted)
            self._delete_chunk_claims(list(extracted))
            self._insert_claims(claims, relations)
            self._record_extraction_state(
                "claims", dict.fromkeys(extracted, version)
            )

    def delete_chunk_entities(self, chunk_ids: list[str]) -> None:
        """Delete entities and entity state for given chunks."""
        with _write_tx(self.con):
            self._delete_chunk_entities(chunk_ids)
            self._delete_extraction_state("entities", chunk_ids)

    def insert_entities(
        self,
        entities: list[EntityRecord],
        mentions: list[EntityMention],
        relations: list[EntityRelation],
    ) -> None:
        """Insert entities with mentions and record versions."""
        with _write_tx(self.con):
            self._insert_entities(entities, mentions, relations)
            self._record_extraction_state(
                "entities",
                {
                    m.chunk_id: m.extractor_version
                    for m in mentions
                    if m.extractor_version
                },
            )

    def replace_chunk_entities(
        self,
        extracted: dict[str, str],
        version: str,
        entities: list[EntityRecord],
        mentions: list[EntityMention],
        relations: list[EntityRelation],
    ) -> None:
        """Publish entity results as one transaction.

        Record successful extractions, including empty results.
        """
        if not extracted:
            return
        with _write_tx(self.con):
            self._verify_extracted_content(extracted)
            self._delete_chunk_entities(list(extracted))
            self._insert_entities(entities, mentions, relations)
            self._record_extraction_state(
                "entities", dict.fromkeys(extracted, version)
            )

    def _delete_chunk_claims(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        ph = ",".join("?" for _ in chunk_ids)
        self.con.execute(
            f"DELETE FROM claim_relations WHERE chunk_id IN ({ph})", chunk_ids
        )
        self.con.execute(
            f"""DELETE FROM claims_fts WHERE claim_id IN (
                SELECT claim_id FROM claims WHERE chunk_id IN ({ph})
            )""",
            chunk_ids,
        )
        self.con.execute(
            f"DELETE FROM claims WHERE chunk_id IN ({ph})", chunk_ids
        )

    def _insert_claims(
        self, claims: list[ClaimRecord], relations: list[ClaimRelation]
    ) -> None:
        if not claims and not relations:
            return
        if claims:
            ph = ",".join("?" for _ in claims)
            self.con.execute(
                f"DELETE FROM claims_fts WHERE claim_id IN ({ph})",
                [c.claim_id for c in claims],
            )
        self.con.executemany(
            """
            INSERT INTO claims (
                claim_id, chunk_id, session_uid, artifact_uid, project_slug,
                harness, profile, record_kind, claim_type, statement,
                speaker_role, turn_start, turn_end, recorded_start,
                recorded_end,
                event_at, confidence, extractor_version, collected_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(claim_id) DO UPDATE SET
                statement = excluded.statement,
                event_at = excluded.event_at,
                confidence = excluded.confidence,
                extractor_version = excluded.extractor_version,
                collected_at = excluded.collected_at
            """,
            [
                (
                    c.claim_id,
                    c.chunk_id,
                    c.session_uid,
                    c.artifact_uid,
                    c.project_slug,
                    c.harness,
                    c.profile,
                    c.record_kind,
                    c.claim_type,
                    c.statement,
                    c.speaker_role,
                    c.turn_start,
                    c.turn_end,
                    c.recorded_start,
                    c.recorded_end,
                    c.event_at,
                    c.confidence,
                    c.extractor_version,
                    c.collected_at,
                )
                for c in claims
            ],
        )
        self.con.executemany(
            "INSERT INTO claims_fts (claim_id, statement) VALUES (?, ?)",
            [(c.claim_id, c.statement) for c in claims],
        )
        self.con.executemany(
            """
            INSERT INTO claim_relations (
                relation_id, chunk_id, source_claim_id, relation,
                target_claim_id, confidence, extractor_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(relation_id) DO UPDATE SET
                confidence = excluded.confidence,
                extractor_version = excluded.extractor_version
            """,
            [
                (
                    r.relation_id,
                    r.chunk_id,
                    r.source_claim_id,
                    r.relation,
                    r.target_claim_id,
                    r.confidence,
                    r.extractor_version,
                )
                for r in relations
            ],
        )

    def _delete_chunk_entities(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        ph = ",".join("?" for _ in chunk_ids)
        affected = [
            str(r["entity_id"])
            for r in self.con.execute(
                "SELECT DISTINCT entity_id FROM entity_mentions "
                f"WHERE chunk_id IN ({ph})",
                chunk_ids,
            ).fetchall()
        ]
        self.con.execute(
            f"DELETE FROM entity_relations WHERE chunk_id IN ({ph})", chunk_ids
        )
        self.con.execute(
            f"DELETE FROM entity_mentions WHERE chunk_id IN ({ph})", chunk_ids
        )
        if affected:
            aph = ",".join("?" for _ in affected)
            orphaned = [
                str(r["entity_id"])
                for r in self.con.execute(
                    f"""SELECT entity_id FROM entities
                        WHERE entity_id IN ({aph})
                        AND NOT EXISTS (
                            SELECT 1 FROM entity_mentions m
                            WHERE m.entity_id = entities.entity_id
                        )""",
                    affected,
                ).fetchall()
            ]
            if orphaned:
                oph = ",".join("?" for _ in orphaned)
                self.con.execute(
                    f"DELETE FROM entities_fts WHERE entity_id IN ({oph})",
                    orphaned,
                )
                self.con.execute(
                    f"DELETE FROM entities WHERE entity_id IN ({oph})", orphaned
                )
            self.con.execute(
                f"""UPDATE entities SET mention_count = (
                    SELECT COUNT(*) FROM entity_mentions m
                    WHERE m.entity_id = entities.entity_id
                ) WHERE entity_id IN ({aph})""",
                affected,
            )

    def _insert_entities(
        self,
        entities: list[EntityRecord],
        mentions: list[EntityMention],
        relations: list[EntityRelation],
    ) -> None:
        if not entities and not mentions and not relations:
            return
        self.con.executemany(
            """
            INSERT INTO entities (
                entity_id, entity_type, name, normalized, description,
                mention_count, extractor_version, collected_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(entity_id) DO UPDATE SET
                name = CASE WHEN length(excluded.name) > length(entities.name)
                    THEN excluded.name ELSE entities.name END,
                description = CASE
                    WHEN length(excluded.description)
                        > length(entities.description)
                    THEN excluded.description ELSE entities.description END,
                extractor_version = excluded.extractor_version
            """,
            [
                (
                    e.entity_id,
                    e.entity_type,
                    e.name,
                    e.normalized,
                    e.description,
                    0,
                    e.extractor_version,
                    e.collected_at,
                )
                for e in entities
            ],
        )
        self.con.executemany(
            """
            INSERT INTO entity_mentions
                (entity_id, chunk_id, session_uid, extractor_version)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(entity_id, chunk_id) DO UPDATE SET
                extractor_version = excluded.extractor_version
            """,
            [
                (m.entity_id, m.chunk_id, m.session_uid, m.extractor_version)
                for m in mentions
            ],
        )
        self.con.executemany(
            """
            INSERT INTO entity_relations (
                relation_id, chunk_id, source_entity_id, relation,
                target_entity_id, description, strength, extractor_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(relation_id) DO UPDATE SET
                description = excluded.description,
                strength = excluded.strength,
                extractor_version = excluded.extractor_version
            """,
            [
                (
                    r.relation_id,
                    r.chunk_id,
                    r.source_entity_id,
                    r.relation,
                    r.target_entity_id,
                    r.description,
                    r.strength,
                    r.extractor_version,
                )
                for r in relations
            ],
        )
        affected = sorted(
            {e.entity_id for e in entities} | {m.entity_id for m in mentions}
        )
        if affected:
            aph = ",".join("?" for _ in affected)
            self.con.execute(
                f"DELETE FROM entities_fts WHERE entity_id IN ({aph})", affected
            )
            self.con.executemany(
                """
                INSERT INTO entities_fts (entity_id, name, description)
                SELECT entity_id, name, description
                FROM entities WHERE entity_id = ?
                """,
                [(eid,) for eid in affected],
            )
            self.con.execute(
                f"""UPDATE entities SET mention_count = (
                    SELECT COUNT(*) FROM entity_mentions m
                    WHERE m.entity_id = entities.entity_id
                ) WHERE entity_id IN ({aph})""",
                affected,
            )

    def rebuild_topics(self) -> int:
        """Rebuild branch-cohort topics deterministically.

        Return the number of topics built.
        """
        from session_rag.topics import TOPIC_RECIPE_VERSION, build_topic_drafts

        rows = self.con.execute(
            """
            SELECT session_uid, harness, title, git_branch, started_at, ended_at
            FROM sessions
            ORDER BY session_uid ASC
            """
        ).fetchall()
        drafts = build_topic_drafts([dict(r) for r in rows])
        now = _utc_now()
        with _write_tx(self.con):
            self.con.execute("DELETE FROM topic_members")
            self.con.execute("DELETE FROM topics_fts")
            self.con.execute("DELETE FROM topics")
            for draft in drafts:
                self.con.execute(
                    """
                    INSERT INTO topics (
                        topic_id, branch, project_slug, title, text,
                        token_count, timestamp_start, timestamp_end,
                        recipe_version, member_count, collected_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        draft.topic_id,
                        draft.branch,
                        self.project_slug,
                        draft.title,
                        draft.text,
                        draft.token_count,
                        draft.timestamp_start,
                        draft.timestamp_end,
                        TOPIC_RECIPE_VERSION,
                        len(draft.member_uids),
                        now,
                    ),
                )
                self.con.executemany(
                    "INSERT INTO topic_members (topic_id, session_uid) "
                    "VALUES (?, ?)",
                    [(draft.topic_id, uid) for uid in draft.member_uids],
                )
                self.con.execute(
                    "INSERT INTO topics_fts (topic_id, title, text) "
                    "VALUES (?, ?, ?)",
                    (draft.topic_id, draft.title, draft.text),
                )
        return len(drafts)

    def _iter_owner_rows(
        self, table: Literal["sessions", "artifacts"]
    ) -> Iterator[sqlite3.Row]:

        last_rowid = 0
        while rowids := self.con.execute(
            f"SELECT rowid FROM {table} WHERE rowid > ? "
            "ORDER BY rowid LIMIT 256",
            (last_rowid,),
        ).fetchall():
            for (last_rowid,) in rowids:
                row = self.con.execute(
                    f"SELECT * FROM {table} WHERE rowid = ?", (last_rowid,)
                ).fetchone()
                if row is not None:
                    yield row

    def iter_sessions(self) -> Iterator[SessionRecord]:
        """Load one session and its turns at a time for rechunking."""
        for r in self._iter_owner_rows("sessions"):
            t_rows = self.con.execute(
                "SELECT * FROM turns WHERE session_uid = ? "
                "ORDER BY turn_index ASC",
                (r["session_uid"],),
            ).fetchall()
            turns = [
                TurnRecord(
                    turn_index=int(tr["turn_index"]),
                    role=tr["role"],
                    timestamp=tr["timestamp"],
                    model=tr["model"],
                    text=tr["text"],
                    thinking=tr["thinking"],
                    tool_calls=[
                        ToolCallSummary.from_dict(tc)
                        for tc in json.loads(tr["tool_calls_json"] or "[]")
                    ],
                    redaction_count=int(tr["redaction_count"]),
                )
                for tr in t_rows
            ]
            yield SessionRecord(
                session_uid=r["session_uid"],
                harness=r["harness"],
                profile=r["profile"],
                session_id=r["session_id"],
                record_kind=r["record_kind"],
                source_path=r["source_path"],
                project_slug=r["project_slug"],
                project_root=r["project_root"],
                project_name=r["project_name"],
                raw_workspace_path=r["raw_workspace_path"],
                worktree=r["worktree"],
                parent_session_id=r["parent_session_id"],
                is_subagent=bool(r["is_subagent"]),
                agent_role=r["agent_role"],
                title=r["title"],
                git_branch=r["git_branch"],
                model=r["model"],
                interactive=None
                if r["interactive"] is None
                else bool(r["interactive"]),
                agf_summaries=json.loads(r["agf_summaries_json"] or "[]"),
                started_at=r["started_at"],
                ended_at=r["ended_at"],
                redaction_count=int(r["redaction_count"]),
                turns=turns,
            )

    def iter_artifacts(self) -> Iterator[ArtifactRecord]:
        """Load one artifact at a time for rechunking."""
        for r in self._iter_owner_rows("artifacts"):
            yield ArtifactRecord(
                artifact_uid=r["artifact_uid"],
                harness=r["harness"],
                profile=r["profile"],
                record_kind=r["record_kind"],
                source_path=r["source_path"],
                artifact_name=r["artifact_name"],
                project_slug=r["project_slug"],
                project_root=r["project_root"],
                project_name=r["project_name"],
                raw_workspace_path=r["raw_workspace_path"],
                session_id=r["session_id"],
                title=r["title"],
                summary=r["summary"],
                updated_at=r["updated_at"],
                content=r["content"],
                redaction_count=int(r["redaction_count"]),
            )

    def iter_chunks(
        self,
        harnesses: list[str] | None = None,
        record_kinds: list[str] | None = None,
        since: str | None = None,
    ) -> list[ChunkRecord]:
        """Return chunks matching the given optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if harnesses:
            placeholders = ",".join("?" for _ in harnesses)
            clauses.append(f"harness IN ({placeholders})")
            params.extend(harnesses)
        if record_kinds:
            placeholders = ",".join("?" for _ in record_kinds)
            clauses.append(f"record_kind IN ({placeholders})")
            params.extend(record_kinds)
        if since:
            clauses.append("(timestamp_end >= ? OR timestamp_start >= ?)")
            params.extend([since, since])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.con.execute(
            f"SELECT * FROM chunks {where} "
            "ORDER BY timestamp_start ASC, chunk_id ASC",
            params,
        ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def latest_changelog_seq(self) -> int:
        """Return the latest changelog sequence number."""
        row = self.con.execute(
            "SELECT COALESCE(MAX(seq), 0) AS m FROM chunk_changelog"
        ).fetchone()
        return int(row["m"]) if row else 0

    def count_changed_chunks(self, since_seq: int) -> int:
        """Count distinct chunks changed after a sequence."""
        row = self.con.execute(
            "SELECT COUNT(DISTINCT chunk_id) FROM chunk_changelog "
            "WHERE seq > ?",
            (since_seq,),
        ).fetchone()
        return int(row[0])

    def _owner_chunk_rows(
        self, fields: str, session_uid: str | None, artifact_uid: str | None
    ) -> list[sqlite3.Row]:
        owner_uid = session_uid or artifact_uid
        if not owner_uid:
            return []
        owner_col = "session_uid" if session_uid else "artifact_uid"
        return self.con.execute(
            f"SELECT {fields} FROM chunks WHERE {owner_col} = ? "
            "ORDER BY chunk_index, chunk_id",
            (owner_uid,),
        ).fetchall()

    def owner_chunk_texts(
        self, session_uid: str | None, artifact_uid: str | None
    ) -> list[tuple[str, int, str]]:
        """Return chunk id, index, and text for an owner."""
        rows = self._owner_chunk_rows(
            "chunk_id, chunk_index, text", session_uid, artifact_uid
        )
        return [
            (str(r["chunk_id"]), int(r["chunk_index"]), str(r["text"]))
            for r in rows
        ]

    def owner_chunks(
        self, session_uid: str | None, artifact_uid: str | None
    ) -> list[ChunkRecord]:
        """Return full chunk records for an owner."""
        return [
            _row_to_chunk(r)
            for r in self._owner_chunk_rows("*", session_uid, artifact_uid)
        ]

    def get_changes(self, since_seq: int = 0) -> list[ChangelogEntry]:
        """Return compacted per-chunk deltas after a sequence.

        Use a single JOIN query against the changelog table.
        """
        columns = _table_columns(self.con, "chunk_changelog")
        session_uid = (
            "COALESCE(cl.session_uid, c.session_uid)"
            if "session_uid" in columns
            else "c.session_uid"
        )
        artifact_uid = (
            "COALESCE(cl.artifact_uid, c.artifact_uid)"
            if "artifact_uid" in columns
            else "c.artifact_uid"
        )
        rows = self.con.execute(
            f"""
            SELECT cl.seq AS cl_seq,
                   cl.chunk_id AS cl_chunk_id,
                   cl.op AS cl_op,
                   cl.content_hash AS cl_content_hash,
                   cl.recorded_at AS cl_recorded_at,
                   {session_uid} AS cl_session_uid,
                   {artifact_uid} AS cl_artifact_uid,
                   c.*
            FROM chunk_changelog cl
            LEFT JOIN chunks c ON cl.op = 'upsert' AND c.chunk_id = cl.chunk_id
            WHERE cl.seq > ?
              AND cl.seq = (
                  SELECT MAX(cl2.seq) FROM chunk_changelog cl2
                  WHERE cl2.chunk_id = cl.chunk_id AND cl2.seq > ?
              )
            ORDER BY cl.seq ASC
            """,
            (since_seq, since_seq),
        ).fetchall()
        entries: list[ChangelogEntry] = []
        for r in rows:
            op = str(r["cl_op"])
            chunk_dict: dict[str, Any] | None = None
            if op == "upsert":
                if r["chunk_id"] is None:
                    continue
                chunk_dict = _row_to_chunk(r).to_export_dict()
            entries.append(
                ChangelogEntry(
                    seq=int(r["cl_seq"]),
                    chunk_id=str(r["cl_chunk_id"]),
                    op=op,
                    content_hash=r["cl_content_hash"],
                    recorded_at=str(r["cl_recorded_at"]),
                    chunk=chunk_dict,
                    session_uid=r["cl_session_uid"],
                    artifact_uid=r["cl_artifact_uid"],
                )
            )
        return entries

    def stats(self) -> dict[str, Any]:
        """Compute aggregate statistics for this catalog."""
        sess_count = int(
            self.con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        )
        turn_count = int(
            self.con.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        )
        art_count = int(
            self.con.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]
        )
        chunk_count = int(
            self.con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        )
        edge_count = int(
            self.con.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
        )
        claim_count = int(
            self.con.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
        )
        claim_rel_count = int(
            self.con.execute("SELECT COUNT(*) FROM claim_relations").fetchone()[
                0
            ]
        )
        topic_count = int(
            self.con.execute("SELECT COUNT(*) FROM topics").fetchone()[0]
        )
        entity_count = int(
            self.con.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        )
        entity_rel_count = int(
            self.con.execute(
                "SELECT COUNT(*) FROM entity_relations"
            ).fetchone()[0]
        )
        tok_row = self.con.execute(
            "SELECT COALESCE(SUM(token_count), 0), "
            "COALESCE(AVG(token_count), 0), COALESCE(MAX(token_count), 0), "
            "COALESCE(SUM(redaction_count), 0) FROM chunks"
        ).fetchone()
        by_harness = {
            str(r[0]): int(r[1])
            for r in self.con.execute(
                "SELECT harness, COUNT(*) FROM chunks GROUP BY harness "
                "ORDER BY COUNT(*) DESC"
            ).fetchall()
        }
        by_kind = {
            str(r[0]): int(r[1])
            for r in self.con.execute(
                "SELECT record_kind, COUNT(*) FROM chunks "
                "GROUP BY record_kind ORDER BY COUNT(*) DESC"
            ).fetchall()
        }
        harnesses_present = sorted(
            {
                str(r[0])
                for r in self.con.execute(
                    "SELECT DISTINCT harness FROM sessions UNION "
                    "SELECT DISTINCT harness FROM artifacts"
                ).fetchall()
            }
        )
        return {
            "project_slug": self.project_slug,
            "harnesses": harnesses_present,
            "session_count": sess_count,
            "turn_count": turn_count,
            "artifact_count": art_count,
            "chunk_count": chunk_count,
            "graph_edge_count": edge_count,
            "claim_count": claim_count,
            "claim_relation_count": claim_rel_count,
            "topic_count": topic_count,
            "entity_count": entity_count,
            "entity_relation_count": entity_rel_count,
            "total_tokens": int(tok_row[0]),
            "avg_chunk_tokens": round(float(tok_row[1]), 1),
            "max_chunk_tokens": int(tok_row[2]),
            "total_redactions": int(tok_row[3]),
            "chunks_by_harness": by_harness,
            "chunks_by_kind": by_kind,
            "latest_changelog_seq": self.latest_changelog_seq(),
            "last_refreshed_at": self.get_meta("last_refreshed_at"),
        }

    def write_project_manifest(
        self, project_root: str, project_name: str, aliases: list[str]
    ) -> None:
        """Write the project.json manifest for this catalog."""
        st = self.stats()
        payload = {
            "schema_version": SCHEMA_VERSION,
            "project_slug": self.project_slug,
            "project_root": project_root,
            "project_name": project_name,
            "known_paths": sorted(set(aliases)),
            "stats": st,
            "updated_at": _utc_now(),
        }
        manifest_path = self.project_dir / "project.json"
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        chmod_private_file(tmp)
        os.replace(tmp, manifest_path)
