"""Atomic per-project JSONL/Parquet exporters and changelog feed."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from session_rag.models import ChangelogEntry, ChunkRecord
from session_rag.store import (
    ProjectCatalog,
    chmod_private_file,
    ensure_private_dir,
)

EXPORT_SCHEMA_VERSION = 2

EXPORT_FILENAMES = {"jsonl": "chunks.jsonl", "parquet": "chunks.parquet"}

PARQUET_SCHEMA = pa.schema(
    [
        ("chunk_id", pa.string()),
        ("project_slug", pa.string()),
        ("project_root", pa.string()),
        ("project_name", pa.string()),
        ("raw_workspace_path", pa.string()),
        ("worktree", pa.string()),
        ("text", pa.string()),
        ("content_hash", pa.string()),
        ("token_count", pa.int32()),
        ("char_count", pa.int32()),
        ("chunk_index", pa.int32()),
        ("total_chunks", pa.int32()),
        ("record_kind", pa.string()),
        ("harness", pa.string()),
        ("profile", pa.string()),
        ("session_uid", pa.string()),
        ("artifact_uid", pa.string()),
        ("session_id", pa.string()),
        ("parent_session_id", pa.string()),
        ("is_subagent", pa.bool_()),
        ("agent_role", pa.string()),
        ("title", pa.string()),
        ("git_branch", pa.string()),
        ("model", pa.string()),
        ("source_path", pa.string()),
        ("artifact_name", pa.string()),
        ("turn_start", pa.int32()),
        ("turn_end", pa.int32()),
        ("timestamp_start", pa.string()),
        ("timestamp_end", pa.string()),
        ("has_thinking", pa.bool_()),
        ("has_tool_calls", pa.bool_()),
        ("tool_names", pa.list_(pa.string())),
        ("redaction_count", pa.int32()),
        ("collected_at", pa.string()),
        ("context_text", pa.string()),
        ("context_version", pa.string()),
    ]
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 16):
            h.update(block)
    return h.hexdigest()


def _write_jsonl_atomic(rows: list[dict[str, Any]], dest: Path) -> str:
    ensure_private_dir(dest.parent)
    tmp = dest.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    chmod_private_file(tmp)
    os.replace(tmp, dest)
    return _sha256_file(dest)


def _write_parquet_atomic(rows: list[dict[str, Any]], dest: Path) -> str:
    ensure_private_dir(dest.parent)
    tmp = dest.with_suffix(".parquet.tmp")
    if rows:
        columns = {
            field.name: [r[field.name] for r in rows]
            for field in PARQUET_SCHEMA
        }
        table = pa.table(columns, schema=PARQUET_SCHEMA)
    else:
        table = pa.table(
            {
                field.name: pa.array([], type=field.type)
                for field in PARQUET_SCHEMA
            },
            schema=PARQUET_SCHEMA,
        )
    pq.write_table(table, tmp, compression="zstd")
    chmod_private_file(tmp)
    os.replace(tmp, dest)
    return _sha256_file(dest)


def export_project(
    catalog: ProjectCatalog,
    formats: tuple[str, ...] = ("jsonl", "parquet"),
    output_dir: Path | None = None,
    harnesses: list[str] | None = None,
    record_kinds: list[str] | None = None,
    since: str | None = None,
) -> dict[str, Any]:
    """Export one snapshot while the caller holds the project lock."""
    export_dir = output_dir or (catalog.project_dir / "exports")
    ensure_private_dir(export_dir)

    with catalog.con:
        catalog.con.execute("BEGIN")
        chunks: list[ChunkRecord] = catalog.iter_chunks(
            harnesses=harnesses, record_kinds=record_kinds, since=since
        )
        latest_seq = catalog.latest_changelog_seq()
        fingerprint = _export_chunker_fingerprint(catalog)
    rows = [c.to_export_dict() for c in chunks]

    manifest_path = export_dir / "manifest.json"
    manifest_path.unlink(missing_ok=True)
    files_meta: dict[str, dict[str, Any]] = {}
    if "jsonl" in formats:
        jsonl_path = export_dir / EXPORT_FILENAMES["jsonl"]
        digest = _write_jsonl_atomic(rows, jsonl_path)
        files_meta["jsonl"] = {
            "path": str(jsonl_path),
            "sha256": digest,
            "size_bytes": jsonl_path.stat().st_size,
        }
    if "parquet" in formats:
        parquet_path = export_dir / EXPORT_FILENAMES["parquet"]
        digest = _write_parquet_atomic(rows, parquet_path)
        files_meta["parquet"] = {
            "path": str(parquet_path),
            "sha256": digest,
            "size_bytes": parquet_path.stat().st_size,
        }

    counts_by_harness: dict[str, int] = {}
    counts_by_kind: dict[str, int] = {}
    total_tokens = 0
    for c in chunks:
        counts_by_harness[c.harness] = counts_by_harness.get(c.harness, 0) + 1
        counts_by_kind[c.record_kind] = counts_by_kind.get(c.record_kind, 0) + 1
        total_tokens += c.token_count

    manifest = {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "project_slug": catalog.project_slug,
        "exported_at": datetime.now(tz=UTC).isoformat().replace("+00:00", "Z"),
        "latest_changelog_seq": latest_seq,
        "chunker_fingerprint": fingerprint,
        "complete": not (harnesses or record_kinds or since),
        "chunk_count": len(chunks),
        "total_tokens": total_tokens,
        "counts_by_harness": counts_by_harness,
        "counts_by_kind": counts_by_kind,
        "files": files_meta,
    }
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    chmod_private_file(tmp_manifest)
    os.replace(tmp_manifest, manifest_path)
    return manifest


def _export_chunker_fingerprint(catalog: ProjectCatalog) -> str | None:
    if catalog.get_meta("chunking_dirty") == "1":
        return None
    return catalog.get_meta("chunker_fingerprint")


def export_is_current(
    catalog: ProjectCatalog, formats: tuple[str, ...]
) -> bool:
    """Check the published snapshot and requested output files."""
    export_dir = catalog.project_dir / "exports"
    try:
        manifest = json.loads(
            (export_dir / "manifest.json").read_text(encoding="utf-8")
        )
        if (
            manifest["schema_version"] != EXPORT_SCHEMA_VERSION
            or manifest["project_slug"] != catalog.project_slug
            or manifest["complete"] is not True
            or manifest["latest_changelog_seq"]
            != catalog.latest_changelog_seq()
            or manifest["chunker_fingerprint"]
            != _export_chunker_fingerprint(catalog)
        ):
            return False
        return all(
            (export_dir / EXPORT_FILENAMES[fmt]).stat().st_size
            == manifest["files"][fmt]["size_bytes"]
            for fmt in formats
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def serialize_changelog_entries(entries: list[ChangelogEntry]) -> list[str]:
    """Serialize changelog entries as JSONL lines for ingestion."""
    lines: list[str] = []
    for e in entries:
        lines.append(
            json.dumps(
                {
                    "seq": e.seq,
                    "op": e.op,
                    "chunk_id": e.chunk_id,
                    "content_hash": e.content_hash,
                    "recorded_at": e.recorded_at,
                    "session_uid": e.session_uid,
                    "artifact_uid": e.artifact_uid,
                    "chunk": e.chunk,
                },
                ensure_ascii=False,
            )
        )
    return lines
