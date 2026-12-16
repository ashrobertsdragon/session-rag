"""CLI entry point for session-rag."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any

from session_rag import __version__
from session_rag.chunking import get_token_counter
from session_rag.config import AppConfig, load_config
from session_rag.embedding_sync import EmbeddingSyncer, embed_enabled_hint
from session_rag.embeddings import EmbeddingError, LlamaCppServerManager
from session_rag.eval import build_eval_catalog, load_eval_set, run_eval
from session_rag.exporters import export_project, serialize_changelog_entries
from session_rag.hooks import render_integration_snippets, run_ingest_hook
from session_rag.mcp_server import run_mcp_stdio
from session_rag.models import VALID_SEARCH_LEVELS, SearchFilters, SummaryHit
from session_rag.pipeline import SyncPipeline
from session_rag.presentation import (
    PresentationReport,
    ResultItem,
    present_hits,
)
from session_rag.project_resolver import ProjectResolver
from session_rag.purge import PurgeError, purge_project
from session_rag.qdrant_container import (
    qdrant_down,
    qdrant_logs,
    qdrant_status,
    qdrant_up,
)
from session_rag.retriever import HybridRetriever, ProjectReader
from session_rag.store import ProjectCatalog, RegistryStore, project_lock
from session_rag.vector_store import VectorStoreError


def _parse_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    items = [v.strip() for v in value.split(",") if v.strip()]
    return items or None


def _cmd_sync(args: argparse.Namespace, cfg: AppConfig) -> int:
    if args.include_project:
        cfg.filters.include_projects.extend(args.include_project)
    if args.exclude_project:
        cfg.filters.exclude_projects.extend(args.exclude_project)

    harnesses = set(_parse_csv(args.harness) or []) or None
    export_formats = tuple(_parse_csv(args.export) or ())
    embed_flag: bool | None = (
        True if args.embed else (False if args.no_embed else None)
    )
    pipeline = SyncPipeline(cfg)
    report = pipeline.sync(
        target_project=args.project,
        harnesses=harnesses,
        use_agf=False if args.no_agf else None,
        force_full=args.full,
        rechunk=args.rechunk,
        export_formats=export_formats,
        embed=embed_flag,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        emb_suffix = (
            f", embedded={report.chunks_embedded}"
            if (report.chunks_embedded or report.chunks_deleted_from_vectors)
            else ""
        )
        print(
            f"Synced {len(set(report.projects_touched))} project(s) "
            f"(scanned={report.files_scanned}, "
            f"unchanged={report.files_skipped_unchanged}, "
            f"sessions={report.sessions_upserted}, "
            f"artifacts={report.artifacts_upserted}, "
            f"chunks_changed={report.chunks_changed}, "
            f"redactions={report.redactions_applied}{emb_suffix})"
        )
        if report.projects_touched:
            print(
                "Projects updated:",
                ", ".join(sorted(set(report.projects_touched))),
            )
        for w in report.warnings:
            print(f"WARNING: {w}", file=sys.stderr)
        for e in report.errors:
            print(f"ERROR: {e}", file=sys.stderr)
    return 0


def _cmd_purge(args: argparse.Namespace, cfg: AppConfig) -> int:
    if args.all:
        with RegistryStore(cfg.store_dir) as registry:
            slugs = [p["project_slug"] for p in registry.list_projects()]
        if not slugs:
            print("No projects registered; nothing to purge.")
            return 0
    else:
        slug = ProjectReader(cfg).resolve_project(args.project)["project_slug"]
        slugs = [slug]

    if not args.yes:
        scope = (
            "ALL registered projects" if args.all else f"project {slugs[0]!r}"
        )
        extras = (
            " (including Qdrant vectors)"
            if args.include_vectors
            else " (local store and registry rows; vectors kept)"
        )
        rebuild = (
            "session-rag sync [--project <slug>] and "
            "session-rag embed --project <slug> --rebuild"
            if args.include_vectors
            else "session-rag sync [--project <slug>]"
        )
        print(
            f"This will permanently delete {scope}{extras}. "
            f"Rebuild afterwards with: {rebuild}. "
            "Type 'yes' to continue: ",
            end="",
            flush=True,
        )
        try:
            answer = sys.stdin.readline()
        except OSError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("Aborted.", file=sys.stderr)
            return 1

    reports: dict[str, Any] = {}
    for slug in sorted(slugs):
        try:
            reports[slug] = purge_project(
                cfg, slug, include_vectors=args.include_vectors
            )
        except PurgeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for slug, rep in reports.items():
            rows = rep["registry_rows_removed"]
            print(
                f"Purged {slug}: files_removed={rep['files_removed']}, "
                f"registry_rows={rows['projects']} project(s)/"
                f"{rows['source_files']} source(s), vectors={rep['vectors']}"
            )
    return 0


def _cmd_ingest_hook(args: argparse.Namespace, cfg: AppConfig) -> int:
    raw_stdin = ""
    if not sys.stdin.isatty():
        try:
            raw_stdin = sys.stdin.read()
        except OSError:
            raw_stdin = ""
    report = run_ingest_hook(
        cfg=cfg,
        harness=args.harness,
        raw_stdin=raw_stdin,
        cwd_override=args.cwd,
        transcript_override=args.transcript,
        foreground=args.foreground,
        config_path=args.config,
    )
    if args.foreground and args.json and report is not None:
        print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_export(args: argparse.Namespace, cfg: AppConfig) -> int:
    formats = tuple(_parse_csv(args.format) or ["jsonl", "parquet"])
    harnesses = _parse_csv(args.harness)
    record_kinds = _parse_csv(args.record_kind)

    with RegistryStore(cfg.store_dir) as registry:
        resolver = ProjectResolver(
            explicit_mappings=cfg.projects,
            existing_slugs_by_root=registry.existing_slugs_by_root(),
        )
        if args.project:
            slugs = [resolver.resolve_slug_or_path(args.project).project_slug]
        else:
            slugs = [p["project_slug"] for p in registry.list_projects()]

    manifests: dict[str, Any] = {}
    for slug in slugs:
        proj_dir = cfg.project_dir(slug)
        if not (proj_dir / "catalog.sqlite").is_file():
            continue
        out_dir = (
            Path(args.output_dir).expanduser() / slug
            if args.output_dir
            else None
        )
        with (
            project_lock(proj_dir),
            ProjectCatalog(proj_dir, slug, read_only=True) as cat,
        ):
            manifests[slug] = export_project(
                cat,
                formats=formats,
                output_dir=out_dir,
                harnesses=harnesses,
                record_kinds=record_kinds,
                since=args.since,
            )
    if args.json:
        print(json.dumps(manifests, indent=2))
    else:
        for slug, m in manifests.items():
            print(
                f"{slug}: {m['chunk_count']} chunks "
                f"({m['total_tokens']} tokens) -> {list(m['files'].keys())}"
            )
    return 0


def _cmd_project_fs(args: argparse.Namespace, cfg: AppConfig) -> int:
    from session_rag.projection import project_filesystem

    sections = _parse_csv(args.sections) or None
    try:
        summary = project_filesystem(
            cfg,
            args.project,
            args.output_dir,
            sections=sections,
            turns_per_file=args.turns_per_file,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        parts = ", ".join(
            f"{name}={stat['count']}"
            for name, stat in summary["sections"].items()
        )
        print(
            f"{summary['project_slug']}: {parts} -> {summary['project_root']}"
        )
    return 0


def _cmd_changes(args: argparse.Namespace, cfg: AppConfig) -> int:
    reader = ProjectReader(cfg)
    resolved = reader.resolve_project(args.project)
    slug = resolved["project_slug"]
    proj_dir = cfg.project_dir(slug)
    if not (proj_dir / "catalog.sqlite").is_file():
        print(f"No catalog found for project '{slug}'", file=sys.stderr)
        return 1
    with ProjectCatalog(proj_dir, slug, read_only=True) as cat:
        entries = cat.get_changes(since_seq=args.since_seq)
    for line in serialize_changelog_entries(entries):
        print(line)
    return 0


def _cmd_mcp(args: argparse.Namespace, cfg: AppConfig) -> int:
    run_mcp_stdio(
        cfg=cfg,
        default_project=args.default_project,
        auto_refresh=False if args.no_auto_refresh else None,
    )
    return 0


def _render_query_markdown(
    project_slug: str,
    project_root: str,
    items: list[ResultItem],
    report: PresentationReport,
) -> str:
    parts = [f"# Project: {project_slug} ({project_root})"]
    omitted = report.get("omitted_items", 0)
    if not items and not omitted:
        parts.append("No matching history chunks found.")
    for index, item in enumerate(items, 1):
        if item.get("truncated"):
            parts.append(f"{index}. <{item['uri']}> (text omitted)")
            continue
        label = (
            item.get("title")
            or item.get("summary_id")
            or item.get("artifact_name")
            or item.get("session_id")
            or item["chunk_id"]
        )
        badge = (
            f"[{item['harness']}/{item['record_kind']}] "
            if item.get("harness")
            else ""
        )
        turns = (
            f" turns {item['turn_start']}-{item['turn_end']}"
            if item.get("turn_start") is not None
            else ""
        )
        score = float(str(item["score"]))
        lines = [
            f"## {index}. {badge}{label}{turns} "
            f"(score={score:.4f}, source={item['retrieval_source']})"
        ]
        if "summary_id" in item:
            owner = (
                item["session_uid"]
                or item["artifact_uid"]
                or item["summary_id"]
            )
            details = f"{item['level']}: `{owner}`"
        else:
            details = (
                f"session_uid: `{item['session_uid']}` "
                f"| chunk_id: `{item['chunk_id']}`"
            )
        lines.append(f"- {details} | time: `{item['timestamp_start']}`")
        lines.append(f"- [Source]({item['uri']})")
        body = (
            item.get("text")
            or item.get("passage_snippet")
            or item.get("snippet")
        )
        if body:
            lines.extend(["", str(body)])
        children = item.get("child_chunks")
        if isinstance(children, list) and children:
            lines.append("")
            for child in children:
                if isinstance(child, dict) and child.get("snippet"):
                    lines.append(
                        f"- Evidence `{child['chunk_id']}`: {child['snippet']}"
                    )
                elif isinstance(child, dict) and child.get("uri"):
                    lines.append(
                        f"- [Evidence `{child['chunk_id']}`]({child['uri']})"
                    )
        parts.append("\n".join(lines))
    if omitted:
        parts.append(
            f"Omitted {omitted} of {len(items) + omitted} "
            "results due to the token budget."
        )
    if report.get("over_budget"):
        parts.append("Response metadata exceeds the token budget.")
    return "\n\n".join(parts) + "\n"


def _cmd_query(args: argparse.Namespace, cfg: AppConfig) -> int:
    reader = ProjectReader(cfg)
    has_tools: bool | None = None
    if args.has_tools:
        has_tools = True
    elif args.no_tools:
        has_tools = False
    expand_graph: bool | None = None
    if args.graph_expansion:
        expand_graph = True
    elif args.no_graph_expansion:
        expand_graph = False
    resolved, hits = reader.search_history(
        project_target=args.project,
        query=args.query,
        harnesses=_parse_csv(args.harness),
        record_kinds=_parse_csv(args.record_kind),
        since=args.since,
        until=args.until,
        limit=args.limit,
        include_global=args.include_global,
        include_subagents=args.include_subagents,
        mode=args.mode,
        order=args.order,
        level=args.level,
        branches=_parse_csv(args.branch),
        models=_parse_csv(args.model),
        profiles=_parse_csv(args.profile),
        agent_roles=_parse_csv(args.agent_role),
        roles=_parse_csv(args.role),
        tools=_parse_csv(args.tool),
        has_tools=has_tools,
        exclude_sessions=_parse_csv(args.exclude_session),
        expand_graph=expand_graph,
    )
    slug, root = resolved["project_slug"], resolved["project_root"]

    def render(items: list[ResultItem], report: PresentationReport) -> str:
        if args.format == "markdown":
            return _render_query_markdown(slug, root, items, report)
        return (
            json.dumps(
                {
                    "project_slug": slug,
                    "project_root": root,
                    "hits": items,
                    "presentation": report,
                },
                indent=2,
            )
            + "\n"
        )

    effective_mode = "full" if args.full_text else args.presentation
    budget = (
        None
        if args.max_tokens is None
        else max(1, min(args.max_tokens, 100000))
    )
    rendered = [
        h.to_dict(include_full_text=(effective_mode == "full")) for h in hits
    ]
    shown, report = present_hits(
        rendered, effective_mode, budget, get_token_counter(), render=render
    )
    print(render(shown, report), end="")
    return 0


def _cmd_timeline(args: argparse.Namespace, cfg: AppConfig) -> int:
    reader = ProjectReader(cfg)
    resolved, sessions = reader.list_sessions(
        project_target=args.project,
        harnesses=_parse_csv(args.harness),
        include_subagents=args.include_subagents,
        include_summaries=args.include_summaries,
        limit=args.limit,
        offset=args.offset,
        branches=_parse_csv(args.branch),
    )
    if args.json:
        print(json.dumps({"project": resolved, "sessions": sessions}, indent=2))
        return 0
    print(
        f"Timeline for {resolved['project_slug']} ({len(sessions)} sessions):"
    )
    for s in sessions:
        ts = (s["ended_at"] or s["started_at"] or "-")[:19]
        branch = s["git_branch"] or "-"
        title = (s["title"] or "(untitled)")[:70]
        print(
            f"  {ts}  [{s['harness']:<11}]  "
            f"{s['turn_count']:>3}t  {branch:<24}  {title}  "
            f"({s['session_uid']})"
        )
    return 0


def _cmd_artifacts(args: argparse.Namespace, cfg: AppConfig) -> int:
    reader = ProjectReader(cfg)
    resolved, artifacts = reader.list_artifacts(
        project_target=args.project,
        kinds=_parse_csv(args.kind),
        include_full_summary=args.full_summary,
    )
    if args.json:
        print(
            json.dumps({"project": resolved, "artifacts": artifacts}, indent=2)
        )
        return 0
    print(
        f"Artifacts/memories for {resolved['project_slug']} ({len(artifacts)}):"
    )
    for a in artifacts:
        ts = (a["updated_at"] or "-")[:19]
        print(
            f"  {ts}  [{a['harness']:<11}/{a['record_kind']:<8}]  "
            f"{a['artifact_name']}  ({a['artifact_uid']})"
        )
    return 0


def _cmd_session(args: argparse.Namespace, cfg: AppConfig) -> int:
    t_start: int | None = None
    t_end: int | None = None
    if args.turns:
        if "-" in args.turns:
            a, b = args.turns.split("-", 1)
            t_start = int(a) if a.strip() else None
            t_end = int(b) if b.strip() else None
        else:
            t_start = t_end = int(args.turns)
    reader = ProjectReader(cfg)
    data = reader.get_session_turns(
        args.project, args.session_uid, t_start, t_end
    )
    if data is None:
        print(f"Session not found: {args.session_uid}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    sess = data["session"]
    print(
        f"# {sess['title'] or sess['session_uid']} "
        f"({sess['harness']} | {sess['git_branch'] or '-'})\n"
    )
    for t in data["turns"]:
        print(
            f"### Turn {t['turn_index']} — {t['role']} ({t['timestamp'] or ''})"
        )
        if t["thinking"]:
            print(f"<thinking>\n{t['thinking'][:1000]}\n</thinking>")
        for tc in t["tool_calls"]:
            print(
                f"  - tool `{tc['tool_name']}`: "
                f"{tc.get('target') or ''} -> {tc.get('status') or ''}"
            )
        if t["text"]:
            print(t["text"])
        print()
    return 0


def _cmd_projects(args: argparse.Namespace, cfg: AppConfig) -> int:
    with RegistryStore(cfg.store_dir) as registry:
        projects = registry.list_projects()
    if args.json:
        print(json.dumps(projects, indent=2))
        return 0
    if not projects:
        print(
            f"No projects indexed yet in {cfg.store_dir}. "
            "Run `session-rag sync` first."
        )
        return 0
    for p in projects:
        hs = ",".join(p["harnesses"]) or "-"
        print(
            f"{p['project_slug']:<28}  harnesses=[{hs:<26}]  "
            f"sessions={p['session_count']:<4}  "
            f"artifacts={p['artifact_count']:<3}  "
            f"chunks={p['chunk_count']:<5}  root={p['project_root']}"
        )
    return 0


def _cmd_stats(args: argparse.Namespace, cfg: AppConfig) -> int:
    if args.project:
        reader = ProjectReader(cfg)
        info = reader.resolve_project(args.project, include_stats=True)
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            st = info["stats"]
            if not st:
                print(f"No catalog found for {info['project_slug']}")
                return 1
            print(f"Project: {info['project_slug']} ({info['project_root']})")
            print(f"  Harnesses: {', '.join(st['harnesses'])}")
            print(
                f"  Sessions: {st['session_count']} "
                f"| Turns: {st['turn_count']} "
                f"| Artifacts: {st['artifact_count']}"
            )
            print(
                f"  Chunks: {st['chunk_count']} "
                f"| Total tokens: {st['total_tokens']} "
                f"(avg={st['avg_chunk_tokens']}, max={st['max_chunk_tokens']})"
            )
            print(
                f"  Redactions: {st['total_redactions']} "
                f"| Changelog seq: {st['latest_changelog_seq']}"
            )
            print(f"  Graph edges: {st['graph_edge_count']}")
            print(
                f"  Claims: {st['claim_count']} "
                f"({st['claim_relation_count']} relations)"
            )
            print(
                f"  Entities: {st['entity_count']} "
                f"({st['entity_relation_count']} relations)"
            )
            print(f"  Chunks by harness: {st['chunks_by_harness']}")
            print(f"  Chunks by kind: {st['chunks_by_kind']}")
        return 0

    with RegistryStore(cfg.store_dir) as registry:
        projects = registry.list_projects()
    summary = {
        "store_dir": str(cfg.store_dir),
        "project_count": len(projects),
        "total_sessions": sum(p["session_count"] for p in projects),
        "total_artifacts": sum(p["artifact_count"] for p in projects),
        "total_chunks": sum(p["chunk_count"] for p in projects),
        "multi_harness_projects": [
            p["project_slug"] for p in projects if len(p["harnesses"]) >= 2
        ],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Store: {summary['store_dir']}")
        print(
            f"Projects: {summary['project_count']} "
            f"| Sessions: {summary['total_sessions']} | "
            f"Artifacts: {summary['total_artifacts']} "
            f"| Chunks: {summary['total_chunks']}"
        )
        if summary["multi_harness_projects"]:
            print(
                "Multi-harness projects:",
                ", ".join(summary["multi_harness_projects"]),
            )
    return 0


def _cmd_validate_config(args: argparse.Namespace, cfg: AppConfig) -> int:
    llama_bin = cfg.embeddings.llama_cpp.binary
    info = {
        "config_path": str(cfg.config_path) if cfg.config_path else None,
        "store_dir": str(cfg.store_dir),
        "chunker_fingerprint": cfg.chunker_fingerprint(),
        "agf_enabled": cfg.agf.enabled,
        "agf_binary": cfg.agf.binary,
        "agf_executable": bool(
            cfg.agf.binary and Path(cfg.agf.binary).is_file()
        ),
        "harnesses": {
            "codex": {
                k: {"path": str(v), "exists": v.is_dir()}
                for k, v in cfg.harnesses.codex_roots.items()
            },
            "antigravity": {
                k: {"path": str(v), "exists": v.is_dir()}
                for k, v in cfg.harnesses.antigravity_roots.items()
            },
            "muse": {
                k: {"path": str(v), "exists": v.is_dir()}
                for k, v in cfg.harnesses.muse_roots.items()
            },
            "claude": {
                k: {"path": str(v), "exists": v.is_dir()}
                for k, v in cfg.harnesses.claude_roots.items()
            },
        },
        "embeddings": {
            "enabled": cfg.embeddings.enabled,
            "provider": cfg.embeddings.provider,
            "auto_embed_on_sync": cfg.embeddings.auto_embed_on_sync,
            "model": cfg.embeddings.model,
            "dimensions": cfg.embeddings.dimensions,
            "base_url": cfg.embeddings.effective_base_url(),
            "api_key_env": cfg.embeddings.api_key_env,
            "api_key_present": bool(cfg.embeddings.resolve_api_key()),
            "profile_fingerprint": cfg.embeddings.profile_fingerprint(),
            "llama_cpp": {
                "binary": llama_bin,
                "binary_executable": bool(
                    llama_bin and Path(llama_bin).is_file()
                ),
                "model_path": str(cfg.embeddings.llama_cpp.model_path)
                if cfg.embeddings.llama_cpp.model_path
                else None,
                "model_path_exists": bool(
                    cfg.embeddings.llama_cpp.model_path
                    and cfg.embeddings.llama_cpp.model_path.is_file()
                ),
                "hf_repo": cfg.embeddings.llama_cpp.hf_repo,
                "host": cfg.embeddings.llama_cpp.host,
                "port": cfg.embeddings.llama_cpp.port,
                "auto_start": cfg.embeddings.llama_cpp.auto_start,
                "keep_alive": cfg.embeddings.llama_cpp.keep_alive,
            },
        },
        "qdrant": {
            "url": cfg.qdrant.url,
            "grpc_port": cfg.qdrant.grpc_port,
            "collection_name": cfg.qdrant_collection_name(),
            "container_name": cfg.qdrant.container_name,
            "image": cfg.qdrant.image,
            "storage_dir": str(cfg.qdrant_storage_dir()),
            "api_key_present": bool(cfg.qdrant.resolve_api_key()),
        },
        "retriever": {
            "mode": cfg.retriever.mode,
            "rrf_k": cfg.retriever.rrf_k,
            "fts_weight": cfg.retriever.fts_weight,
            "vector_weight": cfg.retriever.vector_weight,
            "vector_score_threshold": cfg.retriever.vector_score_threshold,
            "external_command": cfg.retriever.external_command,
            "deduplicate": cfg.retriever.deduplicate,
            "mmr_lambda": cfg.retriever.mmr_lambda,
            "graph_expansion": cfg.retriever.graph_expansion,
            "graph_max_hops": cfg.retriever.graph_max_hops,
            "graph_weight": cfg.retriever.graph_weight,
        },
        "rerank": {
            "enabled": cfg.rerank.enabled,
            "provider": cfg.rerank.provider,
            "model": cfg.rerank.model,
            "base_url": cfg.rerank.effective_base_url(),
            "api_key_present": bool(cfg.rerank.resolve_api_key()),
            "max_candidates": cfg.rerank.max_candidates,
        },
        "enrichment": {
            "enabled": cfg.enrichment.enabled,
            "model": cfg.enrichment.model,
            "base_url": cfg.enrichment.effective_base_url(),
            "api_key_present": bool(cfg.enrichment.resolve_api_key()),
            "max_context_tokens": cfg.enrichment.max_context_tokens,
        },
        "claims": {
            "enabled": cfg.claims.enabled,
            "model": cfg.claims.model,
            "base_url": cfg.claims.effective_base_url(),
            "api_key_present": bool(cfg.claims.resolve_api_key()),
            "max_claims_per_chunk": cfg.claims.max_claims_per_chunk,
        },
        "entities": {
            "enabled": cfg.entities.enabled,
            "model": cfg.entities.model,
            "base_url": cfg.entities.effective_base_url(),
            "api_key_present": bool(cfg.entities.resolve_api_key()),
            "max_entities_per_chunk": cfg.entities.max_entities_per_chunk,
        },
        "explicit_projects": [p.slug for p in cfg.projects],
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_embed(args: argparse.Namespace, cfg: AppConfig) -> int:
    if args.provider:
        cfg.embeddings.provider = args.provider
    if args.model:
        cfg.embeddings.model = args.model
    was_enabled = cfg.embeddings.enabled
    cfg.embeddings.enabled = True

    syncer = EmbeddingSyncer(cfg)
    try:
        report = syncer.embed_all(
            target_project=args.project,
            rebuild=args.rebuild,
            dry_run=args.dry_run,
        )
    except (EmbeddingError, VectorStoreError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        prefix = "[dry-run] " if args.dry_run else ""
        print(
            f"{prefix}Embedded {len(report.projects)} "
            f"project(s) into {report.collection_name} "
            f"({report.provider}/{report.model}): "
            f"upserted={report.total_upserted}, "
            f"deleted={report.total_deleted}"
        )
        for p in report.projects:
            if p.chunks_upserted or p.chunks_deleted or p.mode != "noop":
                print(
                    f"  {p.project_slug:<28}  mode={p.mode:<11}  "
                    f"upserted={p.chunks_upserted:<4}  "
                    f"deleted={p.chunks_deleted:<3}  "
                    f"seq={p.previous_seq}->{p.new_seq}"
                )
        if not was_enabled and report.total_upserted > 0:
            print(f"NOTE: {embed_enabled_hint(cfg)}", file=sys.stderr)
    return 0


def _cmd_embed_status(args: argparse.Namespace, cfg: AppConfig) -> int:
    status = EmbeddingSyncer(cfg).status(target_project=args.project)
    if args.json:
        print(json.dumps(status, indent=2))
        return 0

    print(
        f"Embeddings: enabled={status['enabled']} "
        f"provider={status['provider']} "
        f"model={status['model']} profile={status['profile_fingerprint']}"
    )
    qd = status["qdrant"]
    print(
        f"Qdrant: ok={qd.get('ok')} url={qd.get('url')} "
        f"collection={status['collection_name']} "
        f"exists={qd.get('collection_exists')} points={qd.get('points_count')}"
    )
    lc = status.get("llama_cpp")
    if lc is not None:
        print(
            f"llama-server: ready={lc.get('ready')} status={lc.get('status')} "
            f"url={lc.get('base_url')} pid={lc.get('managed_pid')}"
        )
    if status["projects"]:
        print("Projects:")
        for p in status["projects"]:
            print(
                f"  {p['project_slug']:<28}  synced_seq={p['synced_seq']:<5}  "
                f"latest_seq={p['latest_changelog_seq']:<5}  "
                f"pending={p['pending_deltas']}"
            )
    return 0


def _cmd_qdrant(args: argparse.Namespace, cfg: AppConfig) -> int:
    try:
        if args.action == "up":
            res = qdrant_up(cfg)
        elif args.action == "down":
            res = qdrant_down(cfg)
        elif args.action == "status":
            res = qdrant_status(cfg)
        elif args.action == "logs":
            logs = qdrant_logs(cfg, tail=args.tail)
            if args.json:
                print(
                    json.dumps(
                        {
                            "container_name": cfg.qdrant.container_name,
                            "logs": logs,
                        },
                        indent=2,
                    )
                )
            else:
                print(logs)
            return 0
        else:
            return 1
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(json.dumps(res, indent=2))
    return 0


def _cmd_embed_server(args: argparse.Namespace, cfg: AppConfig) -> int:
    mgr = LlamaCppServerManager(cfg.embeddings.llama_cpp, cfg.runtime_dir())
    try:
        if args.action == "start":
            res = mgr.start(wait=True)
        elif args.action == "stop":
            res = mgr.stop()
        elif args.action == "status":
            res = mgr.status()
        else:
            return 1
    except EmbeddingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(res, indent=2))
    return 0


def _cmd_init_integration(args: argparse.Namespace, _cfg: AppConfig) -> int:
    repo_dir = Path(args.repo_dir).expanduser() if args.repo_dir else Path.cwd()
    print(
        render_integration_snippets(
            repo_dir, target=args.target, command_style=args.mode
        )
    )
    return 0


def _cmd_eval(args: argparse.Namespace, _cfg: AppConfig) -> int:
    eval_set = load_eval_set(args.eval_set)
    try:
        k_values = tuple(
            int(v.strip()) for v in str(args.k).split(",") if v.strip()
        )
    except ValueError:
        print(
            "error: --k must be a comma-separated list of integers",
            file=sys.stderr,
        )
        return 2
    if not k_values or any(k <= 0 for k in k_values):
        print("error: --k values must be positive integers", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="session-rag-eval-") as tmp:
        eval_cfg = load_config(config_path=args.config, store_dir=tmp)
        build_eval_catalog(
            eval_set, eval_cfg, include_context=not args.strip_context
        )
        retriever = HybridRetriever(eval_cfg)

        eval_level = args.level or eval_set.level

        def retrieve(
            query: str, filters: SearchFilters, limit: int, mode: str | None
        ) -> list[str]:
            hits = retriever.search(
                eval_set.project_slug,
                query,
                filters,
                limit=limit,
                mode=mode,
                level=eval_level,
            )
            return [
                h.summary_id if isinstance(h, SummaryHit) else h.chunk_id
                for h in hits
            ]

        report = run_eval(
            retrieve,
            eval_set,
            k_values=k_values,
            limit=args.limit,
            default_mode=args.mode,
        )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    print(
        f"# Eval: {report.eval_set} v{report.eval_version} "
        f"(mode={report.mode}, level={args.level or eval_set.level}, "
        f"limit={report.limit})"
    )
    print(
        f"Judged queries: {report.judged_queries}/{len(report.results)}  "
        f"mean MRR: {report.mean_mrr:.4f}  "
        f"mean latency: {report.mean_latency_ms:.2f}ms"
    )
    for k in report.k_values:
        print(
            f"  k={k}: recall={report.mean_recall.get(k, 0.0):.4f}  "
            f"nDCG={report.mean_ndcg.get(k, 0.0):.4f}  "
            f"evidence-set={report.mean_evidence_set.get(k, 0.0):.4f}"
        )
    print("\nPer-query:")
    for r in report.results:
        if not r.has_relevant:
            print(
                f"  {r.query_id}: unjudged probe "
                f"(retrieved {len(r.ranked_ids)})"
            )
            continue
        details = "  ".join(
            f"k={k}: R={r.recall.get(k, 0.0):.3f}/N={r.ndcg.get(k, 0.0):.3f}"
            for k in report.k_values
        )
        print(f"  {r.query_id}: MRR={r.mrr:.3f}  {details}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the session-rag argument parser."""
    parser = argparse.ArgumentParser(
        prog="session-rag",
        description=(
            "Project-first AI agent memory & session history store, "
            "MCP server, and RAG exporter."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"session-rag {__version__}",
    )
    parser.add_argument("--config", default=None, help="Path to config.toml")
    parser.add_argument(
        "--store-dir",
        default=None,
        help="Override store root (default: ~/.local/share/session-rag)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging to stderr",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser(
        "sync",
        help=(
            "Incrementally sync harness sessions/artifacts "
            "into per-project stores"
        ),
    )
    p_sync.add_argument(
        "--project", default=None, help="Scope sync to one project path or slug"
    )
    p_sync.add_argument(
        "--harness",
        default=None,
        help="Comma-separated harness filter (codex,antigravity,muse,claude)",
    )
    p_sync.add_argument(
        "--include-project",
        action="append",
        default=[],
        help="Include project glob/prefix/slug",
    )
    p_sync.add_argument(
        "--exclude-project",
        action="append",
        default=[],
        help="Exclude project glob/prefix/slug",
    )
    p_sync.add_argument(
        "--no-agf",
        action="store_true",
        help="Disable agf metadata enrichment",
    )
    p_sync.add_argument(
        "--full",
        action="store_true",
        help="Force full re-parse ignoring mtime/hash watermarks",
    )
    p_sync.add_argument(
        "--rechunk",
        action="store_true",
        help="Regenerate chunks from stored normalized records",
    )
    p_sync.add_argument(
        "--export",
        default="jsonl,parquet",
        help="Comma-separated export formats (jsonl,parquet or empty)",
    )
    g_sync_emb = p_sync.add_mutually_exclusive_group()
    g_sync_emb.add_argument(
        "--embed",
        action="store_true",
        help="Embed changed chunks into Qdrant after syncing",
    )
    g_sync_emb.add_argument(
        "--no-embed",
        action="store_true",
        help="Skip automatic embedding even if enabled",
    )
    p_sync.add_argument("--json", action="store_true", help="Emit JSON summary")

    p_hook = sub.add_parser(
        "ingest-hook",
        help="One-shot harness lifecycle hook entrypoint (reads stdin JSON)",
    )
    p_hook.add_argument(
        "--harness",
        default="auto",
        choices=["auto", "codex", "antigravity", "muse", "claude"],
    )
    p_hook.add_argument(
        "--cwd", default=None, help="Override project working directory"
    )
    p_hook.add_argument(
        "--transcript", default=None, help="Override transcript file path"
    )
    p_hook.add_argument(
        "--foreground",
        action="store_true",
        help="Run inline instead of detached one-shot child",
    )
    p_hook.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON summary (with --foreground)",
    )

    p_exp = sub.add_parser(
        "export", help="Export per-project chunks to JSONL and/or Parquet"
    )
    p_exp.add_argument(
        "--project",
        default=None,
        help="Single project path or slug (default: all projects)",
    )
    p_exp.add_argument(
        "--format",
        default="jsonl,parquet",
        help="Comma-separated formats: jsonl,parquet",
    )
    p_exp.add_argument(
        "--output-dir", default=None, help="Custom output base directory"
    )
    p_exp.add_argument(
        "--harness", default=None, help="Comma-separated harness filter"
    )
    p_exp.add_argument(
        "--record-kind", default=None, help="Comma-separated record_kind filter"
    )
    p_exp.add_argument(
        "--since", default=None, help="Filter chunks with timestamp >= ISO date"
    )
    p_exp.add_argument("--json", action="store_true")

    p_fs = sub.add_parser(
        "project-fs",
        help="Materialize a read-only filesystem projection of a project",
    )
    p_fs.add_argument("--project", required=True, help="Project path or slug")
    p_fs.add_argument(
        "--output-dir", required=True, help="Base directory for the <slug> tree"
    )
    p_fs.add_argument(
        "--sections",
        default=None,
        help=(
            "Comma-separated subset of: "
            "sessions,artifacts,topics,entities,claims"
        ),
    )
    p_fs.add_argument(
        "--turns-per-file",
        type=int,
        default=50,
        help="Max turns per turn-range file",
    )
    p_fs.add_argument("--json", action="store_true")

    p_chg = sub.add_parser(
        "changes",
        help=(
            "Emit incremental per-project chunk deltas (JSONL) "
            "for embedding pipelines"
        ),
    )
    p_chg.add_argument("--project", required=True, help="Project path or slug")
    p_chg.add_argument(
        "--since-seq",
        type=int,
        default=0,
        help="Return changelog entries with seq > N",
    )

    p_mcp = sub.add_parser(
        "mcp",
        help="Run read-only local stdio MCP server (official mcp library)",
    )
    p_mcp.add_argument(
        "--default-project",
        default=None,
        help="Default project path when tool omits project_path",
    )
    p_mcp.add_argument(
        "--no-auto-refresh",
        action="store_true",
        help="Disable on-read staleness refresh",
    )

    p_q = sub.add_parser(
        "query", help="Search a project's unified multi-harness history"
    )
    p_q.add_argument("query", help="Search query")
    p_q.add_argument(
        "--project",
        default=".",
        help="Project path or slug (default: current directory)",
    )
    p_q.add_argument(
        "--harness", default=None, help="Comma-separated harness filter"
    )
    p_q.add_argument(
        "--record-kind", default=None, help="Comma-separated record_kind filter"
    )
    p_q.add_argument(
        "--branch", default=None, help="Comma-separated git branch filter"
    )
    p_q.add_argument(
        "--model", default=None, help="Comma-separated model filter"
    )
    p_q.add_argument(
        "--profile", default=None, help="Comma-separated harness profile filter"
    )
    p_q.add_argument(
        "--agent-role", default=None, help="Comma-separated agent role filter"
    )
    p_q.add_argument(
        "--role", default=None, help="Comma-separated turn speaker-role filter"
    )
    p_q.add_argument(
        "--tool", default=None, help="Comma-separated tool-name filter"
    )
    p_q.add_argument(
        "--has-tools", action="store_true", help="Only chunks with tool calls"
    )
    p_q.add_argument(
        "--no-tools", action="store_true", help="Only discussion-only chunks"
    )
    p_q.add_argument(
        "--exclude-session",
        default=None,
        help="Comma-separated session_uid/session_id exclusion list",
    )
    p_q.add_argument(
        "--graph-expansion",
        action="store_true",
        default=None,
        help="Expand seed hits via bounded activity-graph traversal",
    )
    p_q.add_argument(
        "--no-graph-expansion",
        action="store_true",
        help="Disable activity-graph expansion (overrides config)",
    )
    p_q.add_argument(
        "--since", default=None, help="ISO timestamp lower bound (inclusive)"
    )
    p_q.add_argument(
        "--until", default=None, help="ISO timestamp upper bound (inclusive)"
    )
    p_q.add_argument(
        "--order",
        default="relevance",
        choices=["relevance", "newest", "oldest"],
        help="Result ordering (default: relevance)",
    )
    p_q.add_argument("--limit", type=int, default=5)
    p_q.add_argument("--include-global", action="store_true")
    p_q.add_argument(
        "--include-subagents",
        action="store_true",
        help="Include subagent_transcript chunks (excluded by default)",
    )
    p_q.add_argument("--full-text", action="store_true")
    p_q.add_argument(
        "--presentation",
        default="snippet",
        choices=["compact", "snippet", "full"],
        help="Hit presentation (default: snippet; --full-text forces full)",
    )
    p_q.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=(
            "Response-wide token budget estimate; later hits become "
            "URI stubs or are omitted"
        ),
    )
    p_q.add_argument(
        "--mode",
        default=None,
        choices=["hybrid", "fts5", "vector"],
        help="Override retrieval strategy (default: config retriever.mode)",
    )
    p_q.add_argument(
        "--level",
        default="chunk",
        choices=VALID_SEARCH_LEVELS,
        help=(
            "Search evidence chunks, session/artifact summaries, "
            "focused passages, or workstream topics"
        ),
    )
    p_q.add_argument(
        "--format", default="markdown", choices=["markdown", "json"]
    )

    p_tl = sub.add_parser(
        "timeline",
        help="Show chronological multi-harness sessions for a project",
    )
    p_tl.add_argument("--project", default=".", help="Project path or slug")
    p_tl.add_argument("--harness", default=None)
    p_tl.add_argument(
        "--branch", default=None, help="Comma-separated git branch filter"
    )
    p_tl.add_argument("--include-subagents", action="store_true")
    p_tl.add_argument(
        "--include-summaries",
        action="store_true",
        help="Include full agf_summaries arrays in JSON output",
    )
    p_tl.add_argument("--limit", type=int, default=20)
    p_tl.add_argument("--offset", type=int, default=0)
    p_tl.add_argument("--json", action="store_true")

    p_art = sub.add_parser(
        "artifacts", help="List plans, walkthroughs, and memories for a project"
    )
    p_art.add_argument("--project", default=".", help="Project path or slug")
    p_art.add_argument(
        "--kind", default=None, help="Comma-separated kinds: artifact,memory"
    )
    p_art.add_argument(
        "--full-summary",
        action="store_true",
        help="Return untruncated artifact summaries in JSON output",
    )
    p_art.add_argument("--json", action="store_true")

    p_sess = sub.add_parser(
        "session", help="Inspect turns of a specific session within a project"
    )
    p_sess.add_argument("session_uid", help="Session UID or session_id")
    p_sess.add_argument("--project", default=".", help="Project path or slug")
    p_sess.add_argument(
        "--turns",
        default=None,
        help="Turn range e.g. 0-10 or single turn index",
    )
    p_sess.add_argument("--json", action="store_true")

    p_pr = sub.add_parser(
        "projects", help="List all unified projects in the store"
    )
    p_pr.add_argument("--json", action="store_true")

    p_st = sub.add_parser("stats", help="Show store or per-project statistics")
    p_st.add_argument("--project", default=None, help="Project path or slug")
    p_st.add_argument("--json", action="store_true")

    p_purge = sub.add_parser(
        "purge",
        help=(
            "Permanently delete per-project stores, registry rows, "
            "and optionally vectors for a clean rebuild"
        ),
    )
    g_purge = p_purge.add_mutually_exclusive_group(required=True)
    g_purge.add_argument(
        "--project", default=None, help="Project path or slug to purge"
    )
    g_purge.add_argument(
        "--all",
        action="store_true",
        help="Purge every registered project",
    )
    p_purge.add_argument(
        "--include-vectors",
        action="store_true",
        help="Also delete the project's points from Qdrant",
    )
    p_purge.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip the confirmation prompt",
    )
    p_purge.add_argument("--json", action="store_true")

    sub.add_parser(
        "validate-config",
        help="Validate config, XDG store paths, harnesses, and agf",
    )

    p_init = sub.add_parser(
        "init-integration",
        help="Print MCP, lifecycle hook, and AGENTS.md setup snippets",
    )
    p_init.add_argument(
        "--target",
        default="all",
        choices=["all", "claude", "codex", "antigravity", "muse", "agents-md"],
    )
    p_init.add_argument(
        "--repo-dir",
        default=None,
        help="Path to session-rag repository (default: cwd)",
    )
    p_init.add_argument(
        "--mode",
        default="uv",
        choices=["uv", "installed"],
        help=(
            "Snippet command style: 'uv' pins commands to a checkout via "
            "'uv --directory <repo> run', 'installed' uses bare "
            "'session-rag' commands from PATH"
        ),
    )

    p_emb = sub.add_parser(
        "embed",
        help=(
            "Incrementally embed project chunks into Qdrant "
            "via API or llama.cpp"
        ),
    )
    p_emb.add_argument(
        "--project",
        default=None,
        help="Single project path or slug (default: all)",
    )
    p_emb.add_argument(
        "--rebuild",
        action="store_true",
        help="Wipe and re-embed all live chunks for target projects",
    )
    p_emb.add_argument(
        "--dry-run",
        action="store_true",
        help="Show pending chunk counts without embedding or writing",
    )
    p_emb.add_argument(
        "--provider",
        default=None,
        choices=["llama_cpp", "openai_compatible"],
        help="Override embeddings.provider",
    )
    p_emb.add_argument(
        "--model", default=None, help="Override embeddings.model"
    )
    p_emb.add_argument("--json", action="store_true", help="Emit JSON report")

    p_est = sub.add_parser(
        "embed-status",
        help=(
            "Inspect Qdrant health, llama-server status, "
            "and per-project embed lag"
        ),
    )
    p_est.add_argument(
        "--project", default=None, help="Single project path or slug"
    )
    p_est.add_argument("--json", action="store_true", help="Emit JSON report")

    p_qd = sub.add_parser(
        "qdrant", help="Manage the dedicated local Qdrant Docker container"
    )
    p_qd.add_argument("action", choices=["up", "down", "status", "logs"])
    p_qd.add_argument(
        "--tail", type=int, default=100, help="Lines to show for `qdrant logs`"
    )
    p_qd.add_argument("--json", action="store_true", help="Emit JSON output")

    p_esrv = sub.add_parser(
        "embed-server",
        help="Manage the local llama.cpp embedding server (`llama-server`)",
    )
    p_esrv.add_argument("action", choices=["start", "stop", "status"])
    p_esrv.add_argument("--json", action="store_true", help="Emit JSON output")

    p_eval = sub.add_parser(
        "eval",
        help=(
            "Run a frozen retrieval eval set and report "
            "recall/MRR/nDCG baselines"
        ),
    )
    p_eval.add_argument(
        "--eval-set",
        default="history_retrieval_v1",
        help="Bundled eval set name or path to an eval-set JSON file",
    )
    p_eval.add_argument(
        "--mode",
        default=None,
        choices=["fts5", "hybrid", "vector"],
        help="Retrieval mode under test (default: config retriever.mode)",
    )
    p_eval.add_argument(
        "--k",
        default="5,10",
        help="Comma-separated cutoff values for recall/nDCG (default: 5,10)",
    )
    p_eval.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Retrieval limit per eval query (default: 10)",
    )
    p_eval.add_argument(
        "--strip-context",
        action="store_true",
        help="Drop passage context keys to measure the unenriched baseline",
    )
    p_eval.add_argument(
        "--level",
        default=None,
        choices=VALID_SEARCH_LEVELS,
        help="Search level under test (default: the eval set's declared level)",
    )
    p_eval.add_argument("--json", action="store_true", help="Emit JSON report")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the chosen subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    cfg = load_config(config_path=args.config, store_dir=args.store_dir)
    handlers = {
        "sync": _cmd_sync,
        "ingest-hook": _cmd_ingest_hook,
        "export": _cmd_export,
        "project-fs": _cmd_project_fs,
        "changes": _cmd_changes,
        "mcp": _cmd_mcp,
        "query": _cmd_query,
        "timeline": _cmd_timeline,
        "artifacts": _cmd_artifacts,
        "session": _cmd_session,
        "projects": _cmd_projects,
        "stats": _cmd_stats,
        "purge": _cmd_purge,
        "validate-config": _cmd_validate_config,
        "init-integration": _cmd_init_integration,
        "embed": _cmd_embed,
        "embed-status": _cmd_embed_status,
        "qdrant": _cmd_qdrant,
        "embed-server": _cmd_embed_server,
        "eval": _cmd_eval,
    }
    return handlers[args.command](args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
