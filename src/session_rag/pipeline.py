"""Incrementally sync all harnesses into per-project stores."""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import shlex
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from session_rag.agf_enricher import AgfIndex, collect_agf_index
from session_rag.chunking import (
    chunk_artifact,
    chunk_session,
    get_token_counter,
)
from session_rag.claims import ClaimExtractor, chunk_speaker_role
from session_rag.config import AppConfig
from session_rag.embedding_sync import EmbeddingSyncer, embed_enabled_hint
from session_rag.enrichment import (
    ChatClient,
    ContextEnricher,
    EnrichmentError,
    OpenAIChatClient,
)
from session_rag.entities import EntityExtractor
from session_rag.exporters import export_is_current, export_project
from session_rag.filters import project_allowed, source_file_allowed
from session_rag.models import (
    ArtifactRecord,
    ChunkRecord,
    ProjectInfo,
    SessionRecord,
)
from session_rag.parsers import sha256_file, stat_source
from session_rag.parsers.antigravity import (
    iter_antigravity_fts_fallback,
    load_antigravity_snapshot,
    parse_antigravity_artifact,
    parse_antigravity_transcript,
)
from session_rag.parsers.claude import (
    DiscoveredClaudeSource,
    discover_claude_sources,
    parse_claude_memory,
    parse_claude_session,
    peek_claude_workspace,
    resolve_encoded_dir_workspace,
)
from session_rag.parsers.codex import (
    discover_codex_sources,
    parse_codex_memory,
    parse_codex_session,
    peek_codex_workspace,
)
from session_rag.parsers.muse import (
    DiscoveredMuseSession,
    discover_muse_sessions,
    parse_muse_session,
    peek_muse_workspace,
)
from session_rag.project_resolver import ProjectResolver
from session_rag.redaction import Redactor
from session_rag.store import (
    SCHEMA_VERSION,
    ProjectCatalog,
    RegistryStore,
    project_lock,
)

logger = logging.getLogger(__name__)


type SourceMetadata = tuple[str, str, str, int, int, str]
type StagedSource = tuple[SessionRecord | ArtifactRecord, SourceMetadata]


def _read_staged_sources(path: Path) -> Iterator[StagedSource]:
    """Replay one project from a spool written by this sync."""
    with path.open("rb") as spool:
        while spool.peek(1):
            source: StagedSource = pickle.load(spool)
            yield source


def _matches_target(project: ProjectInfo, target: ProjectInfo | None) -> bool:
    if target is None:
        return True
    if target.is_global or not target.project_root:
        return project.project_slug == target.project_slug
    return not project.is_global and project.project_root == target.project_root


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat().replace("+00:00", "Z")


def _parse_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass(slots=True)
class SyncReport:
    """Incremental sync outcome counters and warnings."""

    projects_touched: list[str] = field(default_factory=list)
    files_scanned: int = 0
    files_skipped_unchanged: int = 0
    files_skipped_other_project: int = 0
    files_filtered_out: int = 0
    sessions_upserted: int = 0
    artifacts_upserted: int = 0
    chunks_changed: int = 0
    chunks_embedded: int = 0
    chunks_deleted_from_vectors: int = 0
    chunks_enriched: int = 0
    claims_extracted: int = 0
    entities_extracted: int = 0
    redactions_applied: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    exports: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-serializable dict."""
        return {
            "projects_touched": sorted(set(self.projects_touched)),
            "files_scanned": self.files_scanned,
            "files_skipped_unchanged": self.files_skipped_unchanged,
            "files_skipped_other_project": self.files_skipped_other_project,
            "files_filtered_out": self.files_filtered_out,
            "sessions_upserted": self.sessions_upserted,
            "artifacts_upserted": self.artifacts_upserted,
            "chunks_changed": self.chunks_changed,
            "chunks_embedded": self.chunks_embedded,
            "chunks_deleted_from_vectors": self.chunks_deleted_from_vectors,
            "chunks_enriched": self.chunks_enriched,
            "claims_extracted": self.claims_extracted,
            "entities_extracted": self.entities_extracted,
            "redactions_applied": self.redactions_applied,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "exports": self.exports,
        }


class _SyncChatClients:
    def __init__(self, cfg: AppConfig, stack: ExitStack) -> None:
        self.cfg = cfg
        self.stack = stack
        self.clients: dict[str, ChatClient] = {}
        self.failures: dict[str, str] = {}

    def get(self, layer: str) -> ChatClient:
        if layer in self.failures:
            raise EnrichmentError(self.failures[layer])
        if layer in self.clients:
            return self.clients[layer]
        try:
            if layer == "enrichment":
                client = OpenAIChatClient(self.cfg.enrichment)
            else:
                cfg = (
                    self.cfg.claims if layer == "claims" else self.cfg.entities
                )
                client = OpenAIChatClient(
                    cfg, max_tokens=cfg.max_tokens, label=layer
                )
            self.clients[layer] = self.stack.enter_context(client)
        except EnrichmentError as exc:
            self.failures[layer] = str(exc)
            raise
        return self.clients[layer]


class SyncPipeline:
    """Coordinate incremental sync into per-project stores.

    Handle discovery, project resolution, enrichment, redaction,
    chunking, storage, and export.
    """

    def __init__(self, cfg: AppConfig) -> None:
        """Store config and build the redactor and counters."""
        self.cfg = cfg
        self.redactor = Redactor(
            enabled=cfg.redaction.enabled,
            extra_patterns=cfg.redaction.extra_patterns,
        )
        self.counter = get_token_counter()
        self._last_refresh_monotonic: dict[str, float] = {}

    def _build_resolver(self, registry: RegistryStore) -> ProjectResolver:
        return ProjectResolver(
            explicit_mappings=self.cfg.projects,
            existing_slugs_by_root=registry.existing_slugs_by_root(),
        )

    def _apply_project_to_session(
        self, session: SessionRecord, proj: ProjectInfo
    ) -> None:
        session.project_slug = proj.project_slug
        session.project_root = proj.project_root
        session.project_name = proj.project_name
        if proj.worktree and not session.worktree:
            session.worktree = proj.worktree

    def _apply_project_to_artifact(
        self, artifact: ArtifactRecord, proj: ProjectInfo
    ) -> None:
        artifact.project_slug = proj.project_slug
        artifact.project_root = proj.project_root
        artifact.project_name = proj.project_name

    def _source_needs_sync(
        self,
        registry: RegistryStore,
        source_path: str,
        mtime_ns: int,
        size_bytes: int,
        force_full: bool,
    ) -> tuple[bool, dict[str, Any] | None]:
        if force_full:
            return True, None
        prev = registry.get_source_state(source_path)
        if prev is None:
            return True, None
        if (
            int(prev["mtime_ns"]) == mtime_ns
            and int(prev["size_bytes"]) == size_bytes
        ):
            return False, prev
        return True, prev

    def _record_unchanged_hash(
        self,
        registry: RegistryStore,
        source_path: str,
        harness: str,
        profile: str,
        prev: dict[str, Any],
        mtime_ns: int,
        size_bytes: int,
        digest: str,
        report: SyncReport,
    ) -> None:
        registry.upsert_source_state(
            source_path,
            harness,
            profile,
            str(prev["record_kind"]),
            prev["project_slug"],
            mtime_ns,
            size_bytes,
            digest,
            status=str(prev["status"]),
        )
        report.files_skipped_unchanged += 1

    def _source_profile(self, harness: str, path: Path) -> str | None:
        roots = {
            "codex": self.cfg.harnesses.codex_roots,
            "antigravity": self.cfg.harnesses.antigravity_roots,
            "muse": self.cfg.harnesses.muse_roots,
            "claude": self.cfg.harnesses.claude_roots,
        }.get(harness, {})
        for profile, root in roots.items():
            if source_file_allowed(path, root):
                return profile
        return None

    def _run_post_sync_command(
        self,
        project_slug: str,
        project_dir: Path,
        changed_chunks: int,
        report: SyncReport,
    ) -> None:
        cmd_tpl = self.cfg.hooks.post_sync_command
        if not cmd_tpl or changed_chunks <= 0:
            return
        export_dir = project_dir / "exports"
        values = {
            "project_slug": project_slug,
            "project_dir": str(project_dir),
            "export_dir": str(export_dir),
            "changed_chunks": str(changed_chunks),
        }
        try:
            args = [tok.format_map(values) for tok in shlex.split(cmd_tpl)]
            proc = subprocess.run(
                args, capture_output=True, text=True, timeout=120, check=False
            )
            if proc.returncode != 0:
                report.warnings.append(
                    f"post_sync_command failed ({proc.returncode})"
                    f" for {project_slug}: {proc.stderr.strip()[:200]}"
                )
        except Exception as exc:
            report.warnings.append(
                f"post_sync_command error for {project_slug}: {exc}"
            )

    def _maybe_embed_project(
        self,
        project_slug: str,
        changed_chunks: int,
        embed_flag: bool | None,
        report: SyncReport,
    ) -> None:
        do_embed = (
            (
                self.cfg.embeddings.enabled
                and self.cfg.embeddings.auto_embed_on_sync
            )
            if embed_flag is None
            else embed_flag
        )
        if not do_embed or changed_chunks <= 0:
            return
        try:
            res = EmbeddingSyncer(self.cfg).embed_project(project_slug)
            report.chunks_embedded += res.chunks_upserted
            report.chunks_deleted_from_vectors += res.chunks_deleted
            if (
                embed_flag is True
                and not self.cfg.embeddings.enabled
                and res.chunks_upserted > 0
            ):
                report.warnings.append(embed_enabled_hint(self.cfg))
        except Exception as exc:
            report.warnings.append(
                f"embedding sync failed for {project_slug}: {exc}"
            )

    def _maybe_enrich_owner_chunks(
        self,
        catalog: ProjectCatalog,
        owner_col: str,
        owner_uid: str,
        title: str | None,
        chunks: list[ChunkRecord],
        report: SyncReport,
        clients: _SyncChatClients | None = None,
    ) -> int:
        """Fill contextual keys for fresh chunks.

        Run on the sync path only; hooks stay fast.
        """
        if not self.cfg.enrichment.enabled or not chunks:
            return 0
        stored = catalog.load_owner_contexts(owner_col, owner_uid)
        version = self.cfg.enrichment.context_version()
        if all(
            (previous := stored.get(chunk.chunk_id)) is not None
            and previous[0] == chunk.content_hash
            and previous[1].strip()
            and previous[2] == version
            for chunk in chunks
        ):
            for chunk in chunks:
                _, chunk.context_text, chunk.context_version = stored[
                    chunk.chunk_id
                ]
            return 0
        try:
            with ExitStack() as stack:
                client = (clients or _SyncChatClients(self.cfg, stack)).get(
                    "enrichment"
                )
                enricher = ContextEnricher(self.cfg.enrichment, client)
                enriched, failed = enricher.enrich_owner_chunks(
                    chunks, title=title, stored=stored
                )
        except Exception as exc:
            report.warnings.append(
                f"contextual enrichment failed for {owner_uid}: {exc}"
            )
            return 0
        report.chunks_enriched += enriched
        if failed:
            report.warnings.append(
                f"Context generation failed for {failed} "
                f"chunk(s) in {owner_uid}"
            )
        return enriched

    def _maybe_extract_owner_claims(
        self,
        catalog: ProjectCatalog,
        owner_col: str,
        owner_uid: str,
        turn_roles: dict[int, str],
        title: str | None,
        chunks: list[ChunkRecord],
        report: SyncReport,
        clients: _SyncChatClients | None = None,
    ) -> None:
        """Extract historical claims for fresh chunks.

        Run on the sync path only; hooks stay fast.
        """
        if not self.cfg.claims.enabled or not chunks:
            return
        stored = catalog.load_claim_states(owner_col, owner_uid)
        version = self.cfg.claims.extractor_version()
        hashes = {c.chunk_id: c.content_hash for c in chunks}
        if all(
            stored.get(chunk_id) == (digest, version)
            for chunk_id, digest in hashes.items()
        ):
            return
        try:
            with ExitStack() as stack:
                client = (clients or _SyncChatClients(self.cfg, stack)).get(
                    "claims"
                )
                extractor = ClaimExtractor(self.cfg.claims, client)
                speakers = {
                    chunk.chunk_id: chunk_speaker_role(chunk, turn_roles)
                    for chunk in chunks
                }
                claims, relations, extracted_ids, _, failed = (
                    extractor.extract_owner_claims(
                        chunks,
                        title=title,
                        speakers=speakers,
                        stored=stored,
                        collected_at=_utc_now(),
                    )
                )
                catalog.replace_chunk_claims(
                    {cid: hashes[cid] for cid in extracted_ids},
                    version,
                    claims,
                    relations,
                )
        except Exception as exc:
            report.warnings.append(
                f"claim extraction failed for {owner_uid}: {exc}"
            )
            return
        report.claims_extracted += len(claims)
        if failed:
            report.warnings.append(
                f"Claim generation failed for {failed} chunk(s) in {owner_uid}"
            )

    def _maybe_extract_owner_entities(
        self,
        catalog: ProjectCatalog,
        owner_col: str,
        owner_uid: str,
        title: str | None,
        chunks: list[ChunkRecord],
        report: SyncReport,
        clients: _SyncChatClients | None = None,
    ) -> None:
        """Extract technical entities for fresh chunks.

        Run on the sync path only; hooks stay fast.
        """
        if not self.cfg.entities.enabled or not chunks:
            return
        stored = catalog.load_entity_states(owner_col, owner_uid)
        version = self.cfg.entities.extractor_version()
        hashes = {c.chunk_id: c.content_hash for c in chunks}
        if all(
            stored.get(chunk_id) == (digest, version)
            for chunk_id, digest in hashes.items()
        ):
            return
        try:
            with ExitStack() as stack:
                client = (clients or _SyncChatClients(self.cfg, stack)).get(
                    "entities"
                )
                extractor = EntityExtractor(self.cfg.entities, client)
                entities, mentions, relations, extracted_ids, _, failed = (
                    extractor.extract_owner_entities(
                        chunks,
                        title=title,
                        stored=stored,
                        collected_at=_utc_now(),
                    )
                )
                catalog.replace_chunk_entities(
                    {cid: hashes[cid] for cid in extracted_ids},
                    version,
                    entities,
                    mentions,
                    relations,
                )
        except Exception as exc:
            report.warnings.append(
                f"entity extraction failed for {owner_uid}: {exc}"
            )
            return
        report.entities_extracted += len(mentions)
        if failed:
            report.warnings.append(
                f"Entity generation failed for {failed} chunk(s) in {owner_uid}"
            )

    def _enrichment_versions(self) -> dict[str, str]:
        versions: dict[str, str] = {}
        if self.cfg.enrichment.enabled:
            versions["enrichment"] = self.cfg.enrichment.context_version()
        if self.cfg.claims.enabled:
            versions["claims"] = self.cfg.claims.extractor_version()
        if self.cfg.entities.enabled:
            versions["entities"] = self.cfg.entities.extractor_version()
        return versions

    def _enrich_catalog(
        self,
        catalog: ProjectCatalog,
        owners: list[tuple[str | None, str | None]],
        clients: _SyncChatClients,
        report: SyncReport,
    ) -> None:
        for session_uid, artifact_uid in owners:
            owner_uid = session_uid or artifact_uid
            if not owner_uid:
                continue
            chunks = catalog.owner_chunks(session_uid, artifact_uid)
            if not chunks:
                continue
            first = chunks[0]
            project = ProjectInfo(
                first.project_slug,
                first.project_root,
                first.project_name,
                first.raw_workspace_path,
            )
            if not project_allowed(project, self.cfg.filters):
                continue
            owner_col = "session_uid" if session_uid else "artifact_uid"
            if self._maybe_enrich_owner_chunks(
                catalog,
                owner_col,
                owner_uid,
                first.title,
                chunks,
                report,
                clients,
            ):
                catalog.update_chunk_contexts(chunks)
            turn_roles = (
                catalog.session_turn_roles(session_uid)
                if self.cfg.claims.enabled and session_uid
                else {}
            )
            self._maybe_extract_owner_claims(
                catalog,
                owner_col,
                owner_uid,
                turn_roles,
                first.title,
                chunks,
                report,
                clients,
            )
            self._maybe_extract_owner_entities(
                catalog,
                owner_col,
                owner_uid,
                first.title,
                chunks,
                report,
                clients,
            )

    @staticmethod
    def _needs_rechunk(catalog: ProjectCatalog, fingerprint: str) -> bool:
        return (
            catalog.get_meta("chunker_fingerprint") != fingerprint
            or catalog.get_meta("chunking_dirty") == "1"
        )

    def _write_session(
        self, catalog: ProjectCatalog, session: SessionRecord, now: str
    ) -> int:
        return catalog.upsert_session(
            session,
            chunk_session(
                session,
                self.cfg.chunking,
                self.cfg.content,
                collected_at=now,
                counter=self.counter,
            ),
            passage_tokens=self.cfg.chunking.passage_tokens,
            counter=self.counter,
        )

    def _write_artifact(
        self, catalog: ProjectCatalog, artifact: ArtifactRecord, now: str
    ) -> None:
        catalog.upsert_artifact(
            artifact,
            chunk_artifact(
                artifact,
                self.cfg.chunking,
                collected_at=now,
                counter=self.counter,
            ),
            passage_tokens=self.cfg.chunking.passage_tokens,
            counter=self.counter,
        )

    @staticmethod
    def _checkpoint_source(
        registry: RegistryStore,
        record: SessionRecord | ArtifactRecord,
        slug: str,
        source: SourceMetadata,
    ) -> None:
        path, harness, profile, mtime, size, digest = source
        registry.upsert_source_state(
            path,
            harness,
            profile,
            record.record_kind,
            slug,
            mtime,
            size,
            digest,
            status="ok",
        )

    @staticmethod
    def _publish_project_stats(
        registry: RegistryStore, catalog: ProjectCatalog, now: str
    ) -> None:
        slug = catalog.project_slug
        project = registry.get_project(slug)
        catalog.write_project_manifest(
            project["project_root"] if project else "",
            project["project_name"] if project else slug,
            project["aliases"] if project else [],
        )
        stats = catalog.stats()
        registry.update_project_stats(
            slug,
            stats["harnesses"],
            stats["session_count"],
            stats["artifact_count"],
            stats["chunk_count"],
            now,
        )

    def sync(
        self,
        target_project: str | None = None,
        harnesses: set[str] | None = None,
        use_agf: bool | None = None,
        force_full: bool = False,
        rechunk: bool = False,
        export_formats: tuple[str, ...] = ("jsonl", "parquet"),
        embed: bool | None = None,
        *,
        use_llm: bool = True,
    ) -> SyncReport:
        """Sync all projects or a single target project."""
        report = SyncReport()
        enabled_harnesses = (
            (harnesses & self.cfg.harnesses.enabled_harnesses())
            if harnesses is not None
            else self.cfg.harnesses.enabled_harnesses()
        )
        run_agf = self.cfg.agf.enabled if use_agf is None else use_agf
        chunk_fp = self.cfg.chunker_fingerprint()

        versions = self._enrichment_versions() if use_llm else {}
        with (
            ExitStack() as stack,
            RegistryStore(self.cfg.store_dir) as registry,
            tempfile.TemporaryDirectory(
                prefix="session-rag-stage-"
            ) as spool_dir,
        ):
            clients = _SyncChatClients(self.cfg, stack)
            resolver = self._build_resolver(registry)
            target = (
                resolver.resolve_slug_or_path(target_project)
                if target_project
                else None
            )

            agf_index = AgfIndex()
            if run_agf:
                agf_index = collect_agf_index(
                    self.cfg.agf,
                    claude_roots=self.cfg.harnesses.claude_roots
                    if "claude" in enabled_harnesses
                    else None,
                )
                report.warnings.extend(agf_index.warnings)

            pending: dict[str, Path] = {}
            reserved: dict[str | None, ProjectInfo] = {}

            def stage_source(
                record: SessionRecord | ArtifactRecord,
                source_meta: SourceMetadata,
            ) -> None:
                proj = reserved.get(
                    record.raw_workspace_path
                ) or resolver.resolve(record.raw_workspace_path)
                if not _matches_target(proj, target):
                    report.files_skipped_other_project += 1
                    return
                if not project_allowed(proj, self.cfg.filters):
                    report.files_filtered_out += 1
                    registry.upsert_source_state(
                        source_meta[0],
                        source_meta[1],
                        source_meta[2],
                        record.record_kind,
                        proj.project_slug,
                        source_meta[3],
                        source_meta[4],
                        source_meta[5],
                        status="filtered",
                    )
                    return
                if record.raw_workspace_path not in reserved:
                    proj.project_slug = registry.reserve_project(proj)
                    reserved[record.raw_workspace_path] = proj
                    if not _matches_target(proj, target):
                        report.files_skipped_other_project += 1
                        return
                if isinstance(record, SessionRecord):
                    self._apply_project_to_session(record, proj)
                    redactions = self.redactor.redact_session(record)
                else:
                    self._apply_project_to_artifact(record, proj)
                    redactions = self.redactor.redact_artifact(record)
                report.redactions_applied += redactions.total_hits

                spool_path = pending.setdefault(
                    proj.project_slug, Path(spool_dir) / str(len(pending))
                )
                with spool_path.open("ab") as spool:
                    pickle.dump(
                        (record, source_meta),
                        spool,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )

            def stage_session(
                sess: SessionRecord, meta: SourceMetadata
            ) -> None:
                agf_index.enrich_session(sess)
                stage_source(sess, meta)

            if "codex" in enabled_harnesses:
                self._collect_codex(
                    registry,
                    resolver,
                    target,
                    force_full,
                    report,
                    stage_session,
                    stage_source,
                )

            if "antigravity" in enabled_harnesses:
                self._collect_antigravity(
                    registry,
                    resolver,
                    target,
                    force_full,
                    report,
                    stage_session,
                    stage_source,
                )

            if "muse" in enabled_harnesses:
                self._collect_muse(
                    registry,
                    resolver,
                    target,
                    force_full,
                    report,
                    stage_session,
                )

            if "claude" in enabled_harnesses:
                self._collect_claude(
                    registry,
                    resolver,
                    target,
                    force_full,
                    report,
                    stage_session,
                    stage_source,
                )

            touched_slugs = set(pending)
            if target is None:
                candidates = [
                    project["project_slug"]
                    for project in registry.list_projects()
                ]
            elif target.project_root and not target.is_global:
                registered_slug = registry.slug_for_root(target.project_root)
                candidates = [registered_slug] if registered_slug else []
            else:
                candidates = [target.project_slug]

            for slug in candidates:
                if slug in touched_slugs:
                    continue
                project_dir = self.cfg.project_dir(slug)
                if (project_dir / "catalog.sqlite").is_file():
                    with ProjectCatalog(
                        project_dir, slug, read_only=True
                    ) as catalog:
                        if (
                            rechunk
                            or catalog.get_meta("schema_version")
                            != SCHEMA_VERSION
                            or self._needs_rechunk(catalog, chunk_fp)
                            or catalog.get_meta("topics_current") != "1"
                            or catalog.owners_needing_enrichment(
                                versions, enabled_harnesses
                            )
                            or (
                                export_formats
                                and (
                                    force_full
                                    or not export_is_current(
                                        catalog, export_formats
                                    )
                                )
                            )
                        ):
                            touched_slugs.add(slug)

            for slug in sorted(touched_slugs):
                proj_dir = self.cfg.project_dir(slug)
                spool_path = pending.get(slug)
                with (
                    project_lock(proj_dir),
                    ProjectCatalog(proj_dir, slug) as catalog,
                ):
                    previous_seq = catalog.latest_changelog_seq()
                    need_rechunk = rechunk or self._needs_rechunk(
                        catalog, chunk_fp
                    )
                    now = _utc_now()
                    session_ids: set[str] = set()
                    artifact_ids: set[str] = set()

                    if spool_path or need_rechunk:
                        catalog.set_meta("topics_current", "0")
                    if need_rechunk:
                        catalog.set_meta("chunking_dirty", "1")
                    if spool_path is not None:
                        for record, smeta in _read_staged_sources(spool_path):
                            if isinstance(record, SessionRecord):
                                self._write_session(catalog, record, now)
                                session_ids.add(record.session_uid)
                                report.sessions_upserted += 1
                            else:
                                self._write_artifact(catalog, record, now)
                                artifact_ids.add(record.artifact_uid)
                                report.artifacts_upserted += 1
                            self._checkpoint_source(
                                registry, record, slug, smeta
                            )

                    if need_rechunk:
                        for existing_s in catalog.iter_sessions():
                            if existing_s.session_uid not in session_ids:
                                self._write_session(catalog, existing_s, now)
                        for existing_a in catalog.iter_artifacts():
                            if existing_a.artifact_uid not in artifact_ids:
                                self._write_artifact(catalog, existing_a, now)
                        catalog.set_meta("chunker_fingerprint", chunk_fp)
                        catalog.set_meta("chunking_dirty", "0")

                    owners = catalog.owners_needing_enrichment(
                        versions, enabled_harnesses
                    )
                    if owners:
                        self._enrich_catalog(catalog, owners, clients, report)
                    rebuild_topics = catalog.get_meta("topics_current") != "1"
                    if rebuild_topics:
                        catalog.rebuild_topics()
                    if spool_path or need_rechunk or owners or rebuild_topics:
                        catalog.set_meta("last_refreshed_at", now)
                        self._publish_project_stats(registry, catalog, now)
                    if rebuild_topics:
                        catalog.set_meta("topics_current", "1")

                    proj_changed = catalog.count_changed_chunks(previous_seq)
                    if export_formats and (
                        force_full
                        or not export_is_current(catalog, export_formats)
                    ):
                        report.exports[slug] = export_project(
                            catalog, formats=export_formats
                        )
                    elif not (
                        spool_path or need_rechunk or owners or rebuild_topics
                    ):
                        continue

                report.chunks_changed += proj_changed
                report.projects_touched.append(slug)
                self._run_post_sync_command(
                    slug, proj_dir, proj_changed, report
                )
                self._maybe_embed_project(slug, proj_changed, embed, report)

        return report

    def sync_single_transcript(
        self,
        harness: str,
        transcript_path: Path,
        cwd: str | None = None,
        export_formats: tuple[str, ...] = ("jsonl", "parquet"),
        embed: bool | None = None,
    ) -> SyncReport:
        """Fast single-file ingestion path used by harness lifecycle hooks."""
        report = SyncReport()
        if harness not in self.cfg.harnesses.enabled_harnesses():
            return report
        profile = self._source_profile(harness, transcript_path)
        if profile is None:
            return report

        mtime_ns, size_bytes = stat_source(transcript_path)
        digest = sha256_file(transcript_path)
        smeta = (
            str(transcript_path),
            harness,
            profile,
            mtime_ns,
            size_bytes,
            digest,
        )
        chunk_fp = self.cfg.chunker_fingerprint()

        sess: SessionRecord | None = None
        if harness == "codex":
            sess = parse_codex_session(
                transcript_path, profile, self.cfg.content, self.cfg.collection
            )
        elif harness == "claude":
            src = DiscoveredClaudeSource(
                path=transcript_path,
                profile=profile,
                root=self.cfg.harnesses.claude_roots[profile],
                kind="subagent"
                if "subagents" in transcript_path.parts
                else "session",
                encoded_project_dir=transcript_path.parent
                if "subagents" not in transcript_path.parts
                else transcript_path.parent.parent.parent,
                session_id=transcript_path.stem,
                parent_session_id=transcript_path.parent.parent.name
                if "subagents" in transcript_path.parts
                else None,
            )
            sess = parse_claude_session(
                src, self.cfg.content, self.cfg.collection
            )
        elif harness == "muse":
            is_sub = "subagent" in transcript_path.parts
            parent_id = None
            if is_sub:
                idx = transcript_path.parts.index("subagent")
                parent_id = transcript_path.parts[idx - 1] if idx >= 1 else None
            src_m = DiscoveredMuseSession(
                path=transcript_path,
                profile=profile,
                session_id=transcript_path.parent.name,
                parent_session_id=parent_id,
                is_subagent=is_sub,
            )
            sess = parse_muse_session(
                src_m,
                self.cfg.content,
                self.cfg.collection,
                fallback_workspace=cwd,
            )
        elif harness == "antigravity":
            cid = transcript_path.parent.parent.parent.name
            meta = None
            ag_root = self.cfg.harnesses.antigravity_roots.get(profile)
            if ag_root and ag_root.is_dir():
                summaries, snap_con = load_antigravity_snapshot(ag_root)
                if snap_con is not None:
                    snap_con.close()
                meta = summaries.get(cid)
            sess = parse_antigravity_transcript(
                transcript_path,
                cid,
                profile,
                meta,
                self.cfg.content,
                self.cfg.collection,
            )

        if sess is None:
            return report
        if not sess.raw_workspace_path and cwd:
            sess.raw_workspace_path = cwd

        with RegistryStore(self.cfg.store_dir) as registry:
            resolver = self._build_resolver(registry)
            proj = resolver.resolve(sess.raw_workspace_path)
            if not project_allowed(proj, self.cfg.filters):
                report.files_filtered_out += 1
                return report
            proj.project_slug = registry.reserve_project(proj)
            self._apply_project_to_session(sess, proj)
            st_red = self.redactor.redact_session(sess)
            report.redactions_applied += st_red.total_hits
            proj_dir = self.cfg.project_dir(proj.project_slug)
            now = _utc_now()
            with (
                project_lock(proj_dir),
                ProjectCatalog(proj_dir, proj.project_slug) as catalog,
            ):
                if catalog.get_meta("chunker_fingerprint") != chunk_fp:
                    catalog.set_meta("chunking_dirty", "1")
                catalog.set_meta("topics_current", "0")
                changed = self._write_session(catalog, sess, now)
                catalog.rebuild_topics()
                catalog.set_meta("last_refreshed_at", now)
                self._publish_project_stats(registry, catalog, now)
                catalog.set_meta("topics_current", "1")
                self._checkpoint_source(
                    registry, sess, proj.project_slug, smeta
                )
                if export_formats and not export_is_current(
                    catalog, export_formats
                ):
                    report.exports[proj.project_slug] = export_project(
                        catalog, formats=export_formats
                    )

            report.files_scanned = 1
            report.sessions_upserted = 1
            report.chunks_changed = changed
            report.projects_touched.append(proj.project_slug)
            self._run_post_sync_command(
                proj.project_slug, proj_dir, changed, report
            )
            self._maybe_embed_project(proj.project_slug, changed, embed, report)

        return report

    def refresh_project_if_stale(
        self, project_path_or_slug: str
    ) -> SyncReport | None:
        """Refresh a project on MCP read when auto-refresh applies.

        Respect the cooldown to keep reads snappy.
        """
        if not self.cfg.mcp.auto_refresh:
            logger.debug(
                "Skipping refresh for %s: auto_refresh disabled",
                project_path_or_slug,
            )
            return None
        cooldown = max(0, self.cfg.mcp.refresh_cooldown_seconds)
        with RegistryStore(self.cfg.store_dir) as registry:
            resolver = self._build_resolver(registry)
            proj = resolver.resolve_slug_or_path(project_path_or_slug)
            slug = (
                registry.slug_for_root(proj.project_root)
                if proj.project_root and not proj.is_global
                else proj.project_slug
            )
        cooldown_key = (
            proj.project_slug
            if proj.is_global
            else proj.project_root or proj.project_slug
        )
        now_mono = time.monotonic()
        last_mono = self._last_refresh_monotonic.get(cooldown_key)
        if last_mono is not None and (now_mono - last_mono) < cooldown:
            logger.debug(
                "Skipping refresh for %s: in-memory cooldown (%.1fs < %ds)",
                slug,
                now_mono - last_mono,
                cooldown,
            )
            return None

        proj_dir = self.cfg.project_dir(slug) if slug is not None else None
        if (
            slug is not None
            and proj_dir is not None
            and (proj_dir / "catalog.sqlite").is_file()
        ):
            with ProjectCatalog(proj_dir, slug, read_only=True) as cat:
                last = _parse_utc(cat.get_meta("last_refreshed_at"))
            if last is not None:
                age = (datetime.now(tz=UTC) - last).total_seconds()
                if age < cooldown:
                    self._last_refresh_monotonic[cooldown_key] = now_mono
                    logger.debug(
                        "Skipping refresh for %s: catalog cooldown "
                        "(%.1fs < %ds)",
                        slug,
                        age,
                        cooldown,
                    )
                    return None

        t0 = time.monotonic()
        report = self.sync(
            target_project=project_path_or_slug,
            use_agf=False,
            export_formats=("jsonl", "parquet"),
            embed=False,
            use_llm=False,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self._last_refresh_monotonic[cooldown_key] = time.monotonic()
        if (
            slug is not None
            and proj_dir is not None
            and (proj_dir / "catalog.sqlite").is_file()
        ):
            with project_lock(proj_dir), ProjectCatalog(proj_dir, slug) as cat:
                cat.set_meta("last_refreshed_at", _utc_now())
        logger.debug(
            "Refreshed project %s in %.1fms (scanned=%d, changed_chunks=%d)",
            slug,
            elapsed_ms,
            report.files_scanned,
            report.chunks_changed,
        )
        return report

    def _collect_codex(
        self,
        registry: RegistryStore,
        resolver: ProjectResolver,
        target: ProjectInfo | None,
        force_full: bool,
        report: SyncReport,
        stage_session: Callable[[SessionRecord, SourceMetadata], None],
        stage_artifact: Callable[[ArtifactRecord, SourceMetadata], None],
    ) -> None:
        sources = discover_codex_sources(
            self.cfg.harnesses.codex_roots, self.cfg.collection
        )
        for src in sources:
            report.files_scanned += 1
            try:
                mtime_ns, size_bytes = stat_source(src.path)
            except OSError as exc:
                report.errors.append(f"codex stat {src.path}: {exc}")
                continue

            needs, prev = self._source_needs_sync(
                registry, str(src.path), mtime_ns, size_bytes, force_full
            )
            if not needs:
                report.files_skipped_unchanged += 1
                continue

            if target is not None and src.kind == "session":
                peek_ws = peek_codex_workspace(src.path)
                if peek_ws and not _matches_target(
                    resolver.resolve(peek_ws), target
                ):
                    report.files_skipped_other_project += 1
                    continue

            digest = sha256_file(src.path)
            if not force_full and prev is not None and prev["sha256"] == digest:
                self._record_unchanged_hash(
                    registry,
                    str(src.path),
                    "codex",
                    src.profile,
                    prev,
                    mtime_ns,
                    size_bytes,
                    digest,
                    report,
                )
                continue

            smeta = (
                str(src.path),
                "codex",
                src.profile,
                mtime_ns,
                size_bytes,
                digest,
            )
            if src.kind == "session":
                sess = parse_codex_session(
                    src.path, src.profile, self.cfg.content, self.cfg.collection
                )
                if sess is None:
                    registry.upsert_source_state(
                        str(src.path),
                        "codex",
                        src.profile,
                        "transcript",
                        None,
                        mtime_ns,
                        size_bytes,
                        digest,
                        status="skipped",
                    )
                    continue
                stage_session(sess, smeta)
            else:
                root = self.cfg.harnesses.codex_roots[src.profile]
                art = parse_codex_memory(src.path, src.profile, root)
                if art is None:
                    continue
                stage_artifact(art, smeta)

    def _collect_antigravity(
        self,
        registry: RegistryStore,
        resolver: ProjectResolver,
        target: ProjectInfo | None,
        force_full: bool,
        report: SyncReport,
        stage_session: Callable[[SessionRecord, SourceMetadata], None],
        stage_artifact: Callable[[ArtifactRecord, SourceMetadata], None],
    ) -> None:
        for profile, ag_root in self.cfg.harnesses.antigravity_roots.items():
            if not ag_root.is_dir():
                continue
            summaries, snap_con = load_antigravity_snapshot(ag_root)
            brain_dir = ag_root / "brain"
            seen_cids: set[str] = set()
            try:
                if brain_dir.is_dir():
                    for conv_dir in sorted(brain_dir.iterdir()):
                        if not conv_dir.is_dir():
                            continue
                        cid = conv_dir.name
                        meta = summaries.get(cid)
                        if (
                            target is not None
                            and meta
                            and meta.workspace_uri
                            and not _matches_target(
                                resolver.resolve(meta.workspace_uri), target
                            )
                        ):
                            report.files_skipped_other_project += 1
                            continue

                        tr_path = (
                            conv_dir
                            / ".system_generated"
                            / "logs"
                            / "transcript.jsonl"
                        )
                        if source_file_allowed(tr_path, ag_root):
                            seen_cids.add(cid)
                            report.files_scanned += 1
                            mtime_ns, size_bytes = stat_source(tr_path)
                            needs, prev = self._source_needs_sync(
                                registry,
                                str(tr_path),
                                mtime_ns,
                                size_bytes,
                                force_full,
                            )
                            if not needs:
                                report.files_skipped_unchanged += 1
                            else:
                                digest = sha256_file(tr_path)
                                if (
                                    not force_full
                                    and prev
                                    and prev["sha256"] == digest
                                ):
                                    self._record_unchanged_hash(
                                        registry,
                                        str(tr_path),
                                        "antigravity",
                                        profile,
                                        prev,
                                        mtime_ns,
                                        size_bytes,
                                        digest,
                                        report,
                                    )
                                else:
                                    sess = parse_antigravity_transcript(
                                        tr_path,
                                        cid,
                                        profile,
                                        meta,
                                        self.cfg.content,
                                        self.cfg.collection,
                                    )
                                    if sess is None:
                                        registry.upsert_source_state(
                                            str(tr_path),
                                            "antigravity",
                                            profile,
                                            "transcript",
                                            None,
                                            mtime_ns,
                                            size_bytes,
                                            digest,
                                            status="skipped",
                                        )
                                    else:
                                        stage_session(
                                            sess,
                                            (
                                                str(tr_path),
                                                "antigravity",
                                                profile,
                                                mtime_ns,
                                                size_bytes,
                                                digest,
                                            ),
                                        )

                        if self.cfg.collection.include_artifacts:
                            for md_path in sorted(conv_dir.glob("*.md")):
                                if not source_file_allowed(md_path, ag_root):
                                    continue
                                report.files_scanned += 1
                                mtime_ns, size_bytes = stat_source(md_path)
                                needs, prev = self._source_needs_sync(
                                    registry,
                                    str(md_path),
                                    mtime_ns,
                                    size_bytes,
                                    force_full,
                                )
                                if not needs:
                                    report.files_skipped_unchanged += 1
                                    continue
                                digest = sha256_file(md_path)
                                if (
                                    not force_full
                                    and prev
                                    and prev["sha256"] == digest
                                ):
                                    self._record_unchanged_hash(
                                        registry,
                                        str(md_path),
                                        "antigravity",
                                        profile,
                                        prev,
                                        mtime_ns,
                                        size_bytes,
                                        digest,
                                        report,
                                    )
                                    continue
                                art = parse_antigravity_artifact(
                                    md_path,
                                    cid,
                                    profile,
                                    meta,
                                    source_root=ag_root,
                                )
                                if art is not None:
                                    stage_artifact(
                                        art,
                                        (
                                            str(md_path),
                                            "antigravity",
                                            profile,
                                            mtime_ns,
                                            size_bytes,
                                            digest,
                                        ),
                                    )

                if (
                    snap_con is not None
                    and self.cfg.collection.include_antigravity_fts_fallback
                ):
                    db_path = ag_root / "conversation_summaries.db"
                    for sess in iter_antigravity_fts_fallback(
                        snap_con,
                        db_path,
                        profile,
                        summaries,
                        self.cfg.collection,
                        seen_cids,
                    ):
                        if (
                            target is not None
                            and sess.raw_workspace_path
                            and not _matches_target(
                                resolver.resolve(sess.raw_workspace_path),
                                target,
                            )
                        ):
                            report.files_skipped_other_project += 1
                            continue
                        virtual_src = sess.source_path
                        report.files_scanned += 1

                        snapshot_data = json.dumps(
                            asdict(sess), sort_keys=True
                        ).encode("utf-8")
                        v_hash = hashlib.sha256(snapshot_data).hexdigest()
                        prev = registry.get_source_state(virtual_src)
                        if not force_full and prev and prev["sha256"] == v_hash:
                            report.files_skipped_unchanged += 1
                            continue
                        stage_session(
                            sess,
                            (
                                virtual_src,
                                "antigravity",
                                profile,
                                0,
                                len(snapshot_data),
                                v_hash,
                            ),
                        )
            finally:
                if snap_con is not None:
                    snap_con.close()

    def _collect_muse(
        self,
        registry: RegistryStore,
        resolver: ProjectResolver,
        target: ProjectInfo | None,
        force_full: bool,
        report: SyncReport,
        stage_session: Callable[[SessionRecord, SourceMetadata], None],
    ) -> None:
        sources = discover_muse_sessions(
            self.cfg.harnesses.muse_roots, self.cfg.collection
        )
        parent_ws_cache: dict[str, str | None] = {}

        ordered = sorted(sources, key=lambda s: (s.is_subagent, str(s.path)))
        for src in ordered:
            report.files_scanned += 1
            try:
                mtime_ns, size_bytes = stat_source(src.path)
            except OSError as exc:
                report.errors.append(f"muse stat {src.path}: {exc}")
                continue

            needs, prev = self._source_needs_sync(
                registry, str(src.path), mtime_ns, size_bytes, force_full
            )
            if not needs:
                if (
                    not src.is_subagent
                    and src.session_id not in parent_ws_cache
                ):
                    parent_ws_cache[src.session_id] = peek_muse_workspace(
                        src.path
                    )
                report.files_skipped_unchanged += 1
                continue

            fallback_ws = (
                parent_ws_cache.get(src.parent_session_id)
                if src.parent_session_id
                else None
            )
            if target is not None:
                peek_ws = peek_muse_workspace(src.path) or fallback_ws
                if peek_ws and not _matches_target(
                    resolver.resolve(peek_ws), target
                ):
                    report.files_skipped_other_project += 1
                    continue

            digest = sha256_file(src.path)
            if not force_full and prev and prev["sha256"] == digest:
                self._record_unchanged_hash(
                    registry,
                    str(src.path),
                    "muse",
                    src.profile,
                    prev,
                    mtime_ns,
                    size_bytes,
                    digest,
                    report,
                )
                continue

            sess = parse_muse_session(
                src,
                self.cfg.content,
                self.cfg.collection,
                fallback_workspace=fallback_ws,
            )
            if sess is None:
                registry.upsert_source_state(
                    str(src.path),
                    "muse",
                    src.profile,
                    "transcript",
                    None,
                    mtime_ns,
                    size_bytes,
                    digest,
                    status="skipped",
                )
                continue
            if not src.is_subagent:
                parent_ws_cache[src.session_id] = sess.raw_workspace_path
            stage_session(
                sess,
                (
                    str(src.path),
                    "muse",
                    src.profile,
                    mtime_ns,
                    size_bytes,
                    digest,
                ),
            )

    def _collect_claude(
        self,
        registry: RegistryStore,
        resolver: ProjectResolver,
        target: ProjectInfo | None,
        force_full: bool,
        report: SyncReport,
        stage_session: Callable[[SessionRecord, SourceMetadata], None],
        stage_artifact: Callable[[ArtifactRecord, SourceMetadata], None],
    ) -> None:
        sources = discover_claude_sources(
            self.cfg.harnesses.claude_roots, self.cfg.collection
        )
        enc_ws_cache: dict[Path, str | None] = {}

        for src in sources:
            report.files_scanned += 1
            try:
                mtime_ns, size_bytes = stat_source(src.path)
            except OSError as exc:
                report.errors.append(f"claude stat {src.path}: {exc}")
                continue

            needs, prev = self._source_needs_sync(
                registry, str(src.path), mtime_ns, size_bytes, force_full
            )
            if not needs:
                report.files_skipped_unchanged += 1
                continue

            if src.encoded_project_dir not in enc_ws_cache:
                enc_ws_cache[src.encoded_project_dir] = (
                    resolve_encoded_dir_workspace(
                        src.encoded_project_dir, src.root
                    )
                )
            enc_ws = enc_ws_cache[src.encoded_project_dir]

            if target is not None:
                peek_ws = (
                    peek_claude_workspace(src.path)
                    if src.kind in ("session", "subagent")
                    else enc_ws
                ) or enc_ws
                if peek_ws and not _matches_target(
                    resolver.resolve(peek_ws), target
                ):
                    report.files_skipped_other_project += 1
                    continue

            digest = sha256_file(src.path)
            if not force_full and prev and prev["sha256"] == digest:
                self._record_unchanged_hash(
                    registry,
                    str(src.path),
                    "claude",
                    src.profile,
                    prev,
                    mtime_ns,
                    size_bytes,
                    digest,
                    report,
                )
                continue

            smeta = (
                str(src.path),
                "claude",
                src.profile,
                mtime_ns,
                size_bytes,
                digest,
            )
            if src.kind in ("session", "subagent"):
                sess = parse_claude_session(
                    src, self.cfg.content, self.cfg.collection
                )
                if sess is None:
                    registry.upsert_source_state(
                        str(src.path),
                        "claude",
                        src.profile,
                        "transcript",
                        None,
                        mtime_ns,
                        size_bytes,
                        digest,
                        status="skipped",
                    )
                    continue
                if not sess.raw_workspace_path and enc_ws:
                    sess.raw_workspace_path = enc_ws
                stage_session(sess, smeta)
            else:
                art = parse_claude_memory(src, enc_ws)
                if art is not None:
                    stage_artifact(art, smeta)
