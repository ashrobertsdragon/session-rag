"""CLI entry point for session-rag."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from session_rag import __version__
from session_rag.config import AppConfig, load_config
from session_rag.exporters import export_project, serialize_changelog_entries
from session_rag.hooks import render_integration_snippets, run_ingest_hook
from session_rag.mcp_server import run_mcp_stdio
from session_rag.pipeline import SyncPipeline
from session_rag.project_resolver import ProjectResolver
from session_rag.retriever import ProjectReader
from session_rag.store import ProjectCatalog, RegistryStore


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
    pipeline = SyncPipeline(cfg)
    report = pipeline.sync(
        target_project=args.project,
        harnesses=harnesses,
        use_agf=False if args.no_agf else None,
        force_full=args.full,
        rechunk=args.rechunk,
        export_formats=export_formats,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"Synced {len(set(report.projects_touched))} project(s) "
            f"(scanned={report.files_scanned}, unchanged={report.files_skipped_unchanged}, "
            f"sessions={report.sessions_upserted}, artifacts={report.artifacts_upserted}, "
            f"chunks_changed={report.chunks_changed}, redactions={report.redactions_applied})"
        )
        if report.projects_touched:
            print("Projects updated:", ", ".join(sorted(set(report.projects_touched))))
        for w in report.warnings:
            print(f"WARNING: {w}", file=sys.stderr)
        for e in report.errors:
            print(f"ERROR: {e}", file=sys.stderr)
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
        out_dir = Path(args.output_dir).expanduser() / slug if args.output_dir else None
        with ProjectCatalog(proj_dir, slug) as cat:
            manifests[slug] = export_project(
                cat,
                formats=formats,
                output_dir=out_dir,
                harnesses=harnesses,
                record_kinds=record_kinds,
                since=args.since,
                chunker_fingerprint=cfg.chunker_fingerprint(),
            )
    if args.json:
        print(json.dumps(manifests, indent=2))
    else:
        for slug, m in manifests.items():
            print(
                f"{slug}: {m['chunk_count']} chunks ({m['total_tokens']} tokens) -> {list(m['files'].keys())}"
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
    with ProjectCatalog(proj_dir, slug) as cat:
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


def _cmd_query(args: argparse.Namespace, cfg: AppConfig) -> int:
    reader = ProjectReader(cfg)
    resolved, hits = reader.search_history(
        project_target=args.project,
        query=args.query,
        harnesses=_parse_csv(args.harness),
        record_kinds=_parse_csv(args.record_kind),
        since=args.since,
        limit=args.limit,
        include_global=args.include_global,
    )
    if args.format == "json":
        print(
            json.dumps(
                {
                    "project_slug": resolved["project_slug"],
                    "project_root": resolved["project_root"],
                    "hits": [h.to_dict(include_full_text=args.full_text) for h in hits],
                },
                indent=2,
            )
        )
        return 0

    print(f"# Project: {resolved['project_slug']} ({resolved['project_root']})\n")
    if not hits:
        print("No matching history chunks found.")
        return 0
    for idx, h in enumerate(hits, start=1):
        label = h.title or h.artifact_name or h.session_id or h.chunk_id
        turns = f" turns {h.turn_start}-{h.turn_end}" if h.turn_start is not None else ""
        print(f"## {idx}. [{h.harness}/{h.record_kind}] {label}{turns} (score={h.score:.4f})")
        print(
            f"- session_uid: `{h.session_uid}` | chunk_id: `{h.chunk_id}` | time: `{h.timestamp_start}`"
        )
        print(f"\n{h.text if args.full_text else h.snippet}\n")
    return 0


def _cmd_timeline(args: argparse.Namespace, cfg: AppConfig) -> int:
    reader = ProjectReader(cfg)
    resolved, sessions = reader.list_sessions(
        project_target=args.project,
        harnesses=_parse_csv(args.harness),
        include_subagents=args.include_subagents,
        limit=args.limit,
        offset=args.offset,
    )
    if args.json:
        print(json.dumps({"project": resolved, "sessions": sessions}, indent=2))
        return 0
    print(f"Timeline for {resolved['project_slug']} ({len(sessions)} sessions):")
    for s in sessions:
        ts = (s["ended_at"] or s["started_at"] or "-")[:19]
        branch = s["git_branch"] or "-"
        title = (s["title"] or "(untitled)")[:70]
        print(
            f"  {ts}  [{s['harness']:<11}]  {s['turn_count']:>3}t  {branch:<24}  {title}  ({s['session_uid']})"
        )
    return 0


def _cmd_artifacts(args: argparse.Namespace, cfg: AppConfig) -> int:
    reader = ProjectReader(cfg)
    resolved, artifacts = reader.list_artifacts(
        project_target=args.project,
        kinds=_parse_csv(args.kind),
    )
    if args.json:
        print(json.dumps({"project": resolved, "artifacts": artifacts}, indent=2))
        return 0
    print(f"Artifacts/memories for {resolved['project_slug']} ({len(artifacts)}):")
    for a in artifacts:
        ts = (a["updated_at"] or "-")[:19]
        print(
            f"  {ts}  [{a['harness']:<11}/{a['record_kind']:<8}]  {a['artifact_name']}  ({a['artifact_uid']})"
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
    data = reader.get_session_turns(args.project, args.session_uid, t_start, t_end)
    if data is None:
        print(f"Session not found: {args.session_uid}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    sess = data["session"]
    print(
        f"# {sess['title'] or sess['session_uid']} ({sess['harness']} | {sess['git_branch'] or '-'})\n"
    )
    for t in data["turns"]:
        print(f"### Turn {t['turn_index']} — {t['role']} ({t['timestamp'] or ''})")
        if t["thinking"]:
            print(f"<thinking>\n{t['thinking'][:1000]}\n</thinking>")
        for tc in t["tool_calls"]:
            print(
                f"  - tool `{tc['tool_name']}`: {tc.get('target') or ''} -> {tc.get('status') or ''}"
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
        print(f"No projects indexed yet in {cfg.store_dir}. Run `session-rag sync` first.")
        return 0
    for p in projects:
        hs = ",".join(p["harnesses"]) or "-"
        print(
            f"{p['project_slug']:<28}  harnesses=[{hs:<26}]  "
            f"sessions={p['session_count']:<4}  artifacts={p['artifact_count']:<3}  "
            f"chunks={p['chunk_count']:<5}  root={p['project_root']}"
        )
    return 0


def _cmd_stats(args: argparse.Namespace, cfg: AppConfig) -> int:
    if args.project:
        reader = ProjectReader(cfg)
        info = reader.resolve_project(args.project)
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
                f"  Sessions: {st['session_count']} | Turns: {st['turn_count']} | Artifacts: {st['artifact_count']}"
            )
            print(
                f"  Chunks: {st['chunk_count']} | Total tokens: {st['total_tokens']} "
                f"(avg={st['avg_chunk_tokens']}, max={st['max_chunk_tokens']})"
            )
            print(
                f"  Redactions: {st['total_redactions']} | Changelog seq: {st['latest_changelog_seq']}"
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
        "multi_harness_projects": [p["project_slug"] for p in projects if len(p["harnesses"]) >= 2],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Store: {summary['store_dir']}")
        print(
            f"Projects: {summary['project_count']} | Sessions: {summary['total_sessions']} | "
            f"Artifacts: {summary['total_artifacts']} | Chunks: {summary['total_chunks']}"
        )
        if summary["multi_harness_projects"]:
            print("Multi-harness projects:", ", ".join(summary["multi_harness_projects"]))
    return 0


def _cmd_validate_config(args: argparse.Namespace, cfg: AppConfig) -> int:
    info = {
        "config_path": str(cfg.config_path) if cfg.config_path else None,
        "store_dir": str(cfg.store_dir),
        "chunker_fingerprint": cfg.chunker_fingerprint(),
        "agf_enabled": cfg.agf.enabled,
        "agf_binary": cfg.agf.binary,
        "agf_executable": bool(cfg.agf.binary and Path(cfg.agf.binary).is_file()),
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
        "explicit_projects": [p.slug for p in cfg.projects],
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_init_integration(args: argparse.Namespace, _cfg: AppConfig) -> int:
    repo_dir = Path(args.repo_dir).expanduser() if args.repo_dir else Path.cwd()
    print(render_integration_snippets(repo_dir, target=args.target))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="session-rag",
        description="Project-first AI agent memory & session history store, MCP server, and RAG exporter.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"session-rag {__version__}")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    parser.add_argument(
        "--store-dir",
        default=None,
        help="Override store root (default: ~/.local/share/session-rag)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging to stderr"
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # sync
    p_sync = sub.add_parser(
        "sync", help="Incrementally sync harness sessions/artifacts into per-project stores"
    )
    p_sync.add_argument("--project", default=None, help="Scope sync to one project path or slug")
    p_sync.add_argument(
        "--harness",
        default=None,
        help="Comma-separated harness filter (codex,antigravity,muse,claude)",
    )
    p_sync.add_argument(
        "--include-project", action="append", default=[], help="Include project glob/prefix/slug"
    )
    p_sync.add_argument(
        "--exclude-project", action="append", default=[], help="Exclude project glob/prefix/slug"
    )
    p_sync.add_argument("--no-agf", action="store_true", help="Disable ./agf metadata enrichment")
    p_sync.add_argument(
        "--full", action="store_true", help="Force full re-parse ignoring mtime/hash watermarks"
    )
    p_sync.add_argument(
        "--rechunk", action="store_true", help="Regenerate chunks from stored normalized records"
    )
    p_sync.add_argument(
        "--export",
        default="jsonl,parquet",
        help="Comma-separated export formats (jsonl,parquet or empty)",
    )
    p_sync.add_argument("--json", action="store_true", help="Emit JSON summary")

    # ingest-hook
    p_hook = sub.add_parser(
        "ingest-hook", help="One-shot harness lifecycle hook entrypoint (reads stdin JSON)"
    )
    p_hook.add_argument(
        "--harness", default="auto", choices=["auto", "codex", "antigravity", "muse", "claude"]
    )
    p_hook.add_argument("--cwd", default=None, help="Override project working directory")
    p_hook.add_argument("--transcript", default=None, help="Override transcript file path")
    p_hook.add_argument(
        "--foreground", action="store_true", help="Run inline instead of detached one-shot child"
    )
    p_hook.add_argument("--json", action="store_true", help="Emit JSON summary (with --foreground)")

    # export
    p_exp = sub.add_parser("export", help="Export per-project chunks to JSONL and/or Parquet")
    p_exp.add_argument(
        "--project", default=None, help="Single project path or slug (default: all projects)"
    )
    p_exp.add_argument(
        "--format", default="jsonl,parquet", help="Comma-separated formats: jsonl,parquet"
    )
    p_exp.add_argument("--output-dir", default=None, help="Custom output base directory")
    p_exp.add_argument("--harness", default=None, help="Comma-separated harness filter")
    p_exp.add_argument("--record-kind", default=None, help="Comma-separated record_kind filter")
    p_exp.add_argument("--since", default=None, help="Filter chunks with timestamp >= ISO date")
    p_exp.add_argument("--json", action="store_true")

    # changes
    p_chg = sub.add_parser(
        "changes", help="Emit incremental per-project chunk deltas (JSONL) for embedding pipelines"
    )
    p_chg.add_argument("--project", required=True, help="Project path or slug")
    p_chg.add_argument(
        "--since-seq", type=int, default=0, help="Return changelog entries with seq > N"
    )

    # mcp
    p_mcp = sub.add_parser(
        "mcp", help="Run read-only local stdio MCP server (official mcp library)"
    )
    p_mcp.add_argument(
        "--default-project", default=None, help="Default project path when tool omits project_path"
    )
    p_mcp.add_argument(
        "--no-auto-refresh", action="store_true", help="Disable on-read staleness refresh"
    )

    # query
    p_q = sub.add_parser("query", help="Search a project's unified multi-harness history")
    p_q.add_argument("query", help="Search query")
    p_q.add_argument(
        "--project", default=".", help="Project path or slug (default: current directory)"
    )
    p_q.add_argument("--harness", default=None, help="Comma-separated harness filter")
    p_q.add_argument("--record-kind", default=None, help="Comma-separated record_kind filter")
    p_q.add_argument("--since", default=None, help="ISO timestamp filter")
    p_q.add_argument("--limit", type=int, default=5)
    p_q.add_argument("--include-global", action="store_true")
    p_q.add_argument("--full-text", action="store_true")
    p_q.add_argument("--format", default="markdown", choices=["markdown", "json"])

    # timeline
    p_tl = sub.add_parser(
        "timeline", help="Show chronological multi-harness sessions for a project"
    )
    p_tl.add_argument("--project", default=".", help="Project path or slug")
    p_tl.add_argument("--harness", default=None)
    p_tl.add_argument("--include-subagents", action="store_true")
    p_tl.add_argument("--limit", type=int, default=20)
    p_tl.add_argument("--offset", type=int, default=0)
    p_tl.add_argument("--json", action="store_true")

    # artifacts
    p_art = sub.add_parser("artifacts", help="List plans, walkthroughs, and memories for a project")
    p_art.add_argument("--project", default=".", help="Project path or slug")
    p_art.add_argument("--kind", default=None, help="Comma-separated kinds: artifact,memory")
    p_art.add_argument("--json", action="store_true")

    # session
    p_sess = sub.add_parser("session", help="Inspect turns of a specific session within a project")
    p_sess.add_argument("session_uid", help="Session UID or session_id")
    p_sess.add_argument("--project", default=".", help="Project path or slug")
    p_sess.add_argument("--turns", default=None, help="Turn range e.g. 0-10 or single turn index")
    p_sess.add_argument("--json", action="store_true")

    # projects
    p_pr = sub.add_parser("projects", help="List all unified projects in the store")
    p_pr.add_argument("--json", action="store_true")

    # stats
    p_st = sub.add_parser("stats", help="Show store or per-project statistics")
    p_st.add_argument("--project", default=None, help="Project path or slug")
    p_st.add_argument("--json", action="store_true")

    # validate-config
    sub.add_parser("validate-config", help="Validate config, XDG store paths, harnesses, and ./agf")

    # init-integration
    p_init = sub.add_parser(
        "init-integration", help="Print MCP, lifecycle hook, and AGENTS.md setup snippets"
    )
    p_init.add_argument(
        "--target",
        default="all",
        choices=["all", "claude", "codex", "antigravity", "muse", "agents-md"],
    )
    p_init.add_argument(
        "--repo-dir", default=None, help="Path to session-rag repository (default: cwd)"
    )

    return parser


def main(argv: list[str] | None = None) -> int:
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
        "changes": _cmd_changes,
        "mcp": _cmd_mcp,
        "query": _cmd_query,
        "timeline": _cmd_timeline,
        "artifacts": _cmd_artifacts,
        "session": _cmd_session,
        "projects": _cmd_projects,
        "stats": _cmd_stats,
        "validate-config": _cmd_validate_config,
        "init-integration": _cmd_init_integration,
    }
    return handlers[args.command](args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
