"""End-to-end tests: project-first unification, SQLite/FTS5, exports, MCP server, hooks, CLI."""

from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path

import pyarrow.parquet as pq

from session_rag.cli import main as cli_main
from session_rag.hooks import render_integration_snippets, run_ingest_hook
from session_rag.mcp_server import create_mcp_server
from session_rag.models import CONTENT_TRUST_NOTICE
from session_rag.pipeline import SyncPipeline
from session_rag.retriever import HybridRetriever, ProjectReader, SearchFilters
from session_rag.store import ProjectCatalog, RegistryStore


def test_e2e_multi_harness_project_unification_and_exports(
    synthetic_env,
) -> None:
    pipeline = SyncPipeline(synthetic_env.cfg)
    report = pipeline.sync(export_formats=("jsonl", "parquet"))

    assert not report.errors
    assert "acme-alpha-app" in report.projects_touched
    assert "beta-service" in report.projects_touched
    assert "_global" in report.projects_touched
    # Redacted the leaked Anthropic key inside Codex prompt
    assert report.redactions_applied >= 1

    # Verify per-project directory isolation and multi-harness unification inside acme-alpha-app
    alpha_dir = synthetic_env.store_dir / "projects" / "acme-alpha-app"
    assert (alpha_dir / "project.json").is_file()
    assert (alpha_dir / "catalog.sqlite").is_file()
    assert (alpha_dir / "exports" / "chunks.jsonl").is_file()
    assert (alpha_dir / "exports" / "chunks.parquet").is_file()
    assert (alpha_dir / "exports" / "manifest.json").is_file()

    with ProjectCatalog(alpha_dir, "acme-alpha-app") as cat:
        st = cat.stats()
        # ALL FOUR HARNESSES unified inside ONE project!
        assert set(st["harnesses"]) == {
            "antigravity",
            "claude",
            "codex",
            "muse",
        }
        # Codex (main + .zst subagent) + Antigravity (main + FTS fallback) + Muse (main + subagent) + Claude (main + subagent) = 8 sessions
        assert st["session_count"] == 8
        # Antigravity implementation_plan.md + Claude memory/MEMORY.md = 2 artifacts/memories
        assert st["artifact_count"] == 2
        assert st["chunk_count"] >= 10
        assert st["latest_changelog_seq"] >= st["chunk_count"]

        # Ensure leaked secret is NOT in catalog or exports
        for chunk in cat.iter_chunks():
            assert "sk-ant-api03-secretvalue" not in chunk.text
        assert any(
            "[REDACTED:ANTHROPIC_KEY]" in c.text for c in cat.iter_chunks()
        )

        # Verify agf enrichment populated git_branch on Codex session
        codex_row = cat.con.execute(
            "SELECT git_branch, agf_summaries_json FROM sessions WHERE harness='codex' AND is_subagent=0"
        ).fetchone()
        assert codex_row["git_branch"] == "fix/pyrefly-cache"
        assert "pyrefly" in codex_row["agf_summaries_json"]

    # Verify JSONL and Parquet export parity & schema
    jsonl_rows = [
        json.loads(line)
        for line in (alpha_dir / "exports" / "chunks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    pq_table = pq.read_table(alpha_dir / "exports" / "chunks.parquet")
    assert len(jsonl_rows) == pq_table.num_rows
    assert set(pq_table.column("harness").to_pylist()) == {
        "antigravity",
        "claude",
        "codex",
        "muse",
    }
    assert all(
        slug == "acme-alpha-app"
        for slug in pq_table.column("project_slug").to_pylist()
    )

    # Beta service only has its own isolated Antigravity session (no alpha-app leakage)
    beta_dir = synthetic_env.store_dir / "projects" / "beta-service"
    with ProjectCatalog(beta_dir, "beta-service") as bcat:
        bst = bcat.stats()
        assert bst["session_count"] == 1
        assert bst["harnesses"] == ["antigravity"]

    # Incremental second sync skips all unchanged files and creates ZERO new changelog entries
    with ProjectCatalog(alpha_dir, "acme-alpha-app") as cat:
        seq_before = cat.latest_changelog_seq()
    report2 = pipeline.sync(export_formats=("jsonl", "parquet"))
    assert report2.sessions_upserted == 0
    assert report2.artifacts_upserted == 0
    assert report2.chunks_changed == 0
    assert report2.files_skipped_unchanged >= 10
    with ProjectCatalog(alpha_dir, "acme-alpha-app") as cat:
        assert cat.latest_changelog_seq() == seq_before


def test_fts5_hybrid_retrieval_and_official_mcp_server(synthetic_env) -> None:
    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(export_formats=("jsonl", "parquet"))

    # Query from inside the Git worktree -> resolves to acme-alpha-app and retrieves across ALL 4 harnesses
    reader = ProjectReader(synthetic_env.cfg)
    resolved, hits_pyrefly = reader.search_history(
        str(synthetic_env.alpha_worktree), "pyrefly"
    )
    assert resolved["project_slug"] == "acme-alpha-app"
    assert any(h.harness == "codex" for h in hits_pyrefly)

    _, hits_redis = reader.search_history(
        str(synthetic_env.alpha_repo), "Redis burst capacity"
    )
    assert any(h.harness == "muse" for h in hits_redis)

    _, hits_alembic = reader.search_history(
        str(synthetic_env.alpha_subdir), "CONCURRENTLY"
    )
    assert any(h.harness == "claude" for h in hits_alembic)

    _, hits_jwks = reader.search_history(
        str(synthetic_env.alpha_repo), "JWKS rotation"
    )
    assert any(h.harness == "antigravity" for h in hits_jwks)

    # Test pluggable ExternalRetrieverAdapter + RRF fusion
    target_chunk_id = hits_redis[0].chunk_id
    fake_vec = synthetic_env.tmp_path / "fake_vec.py"
    fake_vec.write_text(
        f"""#!/usr/bin/env python3
import json, sys
_ = json.loads(sys.stdin.read())
print(json.dumps([{{"chunk_id": "{target_chunk_id}", "score": 0.99}}]))
""",
        encoding="utf-8",
    )
    fake_vec.chmod(fake_vec.stat().st_mode | stat.S_IEXEC)
    synthetic_env.cfg.retriever.external_command = str(fake_vec)
    hybrid = HybridRetriever(synthetic_env.cfg)
    fused_hits = hybrid.search(
        "acme-alpha-app", "pyrefly", SearchFilters(), limit=5
    )
    assert any(h.chunk_id == target_chunk_id for h in fused_hits)

    # Test official `mcp` library MCPServer tools
    server = create_mcp_server(synthetic_env.cfg, auto_refresh=False)
    tools = asyncio.run(server.list_tools())
    tool_names = {t.name for t in tools}
    assert {
        "resolve_project",
        "search_project_history",
        "list_project_sessions",
        "get_session_turns",
        "list_project_artifacts",
        "get_artifact",
        "get_project_export_status",
    }.issubset(tool_names)

    def _call(name: str, args: dict) -> dict:
        res = asyncio.run(server.call_tool(name, args))
        # mcp 2.x returns CallToolResult with structuredContent or TextContent list
        if hasattr(res, "structuredContent") and res.structuredContent:
            return dict(res.structuredContent)
        content = res.content if hasattr(res, "content") else res
        if isinstance(content, list) and content:
            return json.loads(content[0].text)
        raise AssertionError(f"Unexpected MCP result shape: {res!r}")

    rp = _call("resolve_project", {"path": str(synthetic_env.alpha_worktree)})
    assert rp["content_trust"] == CONTENT_TRUST_NOTICE
    assert rp["data"]["project_slug"] == "acme-alpha-app"

    sh = _call(
        "search_project_history",
        {
            "project_path": str(synthetic_env.alpha_worktree),
            "query": "CONCURRENTLY",
        },
    )
    assert sh["content_trust"] == CONTENT_TRUST_NOTICE
    assert sh["data"]["hit_count"] >= 1
    assert any(h["harness"] == "claude" for h in sh["data"]["hits"])

    ls = _call(
        "list_project_sessions",
        {
            "project_path": str(synthetic_env.alpha_repo),
            "include_subagents": True,
        },
    )
    assert ls["data"]["session_count"] == 8

    first_uid = ls["data"]["sessions"][0]["session_uid"]
    turns_res = _call(
        "get_session_turns",
        {
            "project_path": str(synthetic_env.alpha_repo),
            "session_uid": first_uid,
            "turn_start": 0,
            "turn_end": 1,
        },
    )
    assert turns_res["data"]["found"] is True
    assert len(turns_res["data"]["turns"]) >= 1

    arts = _call(
        "list_project_artifacts",
        {"project_path": str(synthetic_env.alpha_repo)},
    )
    assert arts["data"]["artifact_count"] == 2
    art_uid = arts["data"]["artifacts"][0]["artifact_uid"]
    art_doc = _call(
        "get_artifact",
        {
            "project_path": str(synthetic_env.alpha_repo),
            "artifact_uid": art_uid,
        },
    )
    assert art_doc["data"]["found"] is True
    assert len(art_doc["data"]["content"]) > 10

    exp_st = _call(
        "get_project_export_status",
        {"project_path": str(synthetic_env.alpha_repo)},
    )
    assert exp_st["data"]["manifest"]["chunk_count"] >= 10


def test_ingest_hook_changelog_deltas_and_cli(synthetic_env, capsys) -> None:
    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(export_formats=("jsonl", "parquet"))

    alpha_dir = synthetic_env.store_dir / "projects" / "acme-alpha-app"
    with ProjectCatalog(alpha_dir, "acme-alpha-app") as cat:
        seq_after_initial = cat.latest_changelog_seq()

    # Simulate a brand-new Claude session arriving via SessionEnd hook stdin payload
    enc_dir = synthetic_env.claude_profile_root / "projects" / "-acme-alpha-app"
    new_tr = enc_dir / "cc-live-hook-001.jsonl"
    new_tr.write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": "cc-live-hook-001",
                "cwd": str(synthetic_env.alpha_worktree),
                "timestamp": "2026-11-29T16:00:00Z",
                "message": {
                    "role": "user",
                    "content": "Investigate webhook retry backoff jitter.",
                },
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "assistant",
                "sessionId": "cc-live-hook-001",
                "cwd": str(synthetic_env.alpha_worktree),
                "timestamp": "2026-11-29T16:00:05Z",
                "message": {
                    "model": "claude-opus-4-6",
                    "content": [
                        {
                            "type": "text",
                            "text": "Added exponential backoff with full jitter.",
                        }
                    ],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    hook_payload = json.dumps(
        {
            "cwd": str(synthetic_env.alpha_worktree),
            "session_id": "cc-live-hook-001",
            "transcript_path": str(new_tr),
        }
    )
    hook_report = run_ingest_hook(
        cfg=synthetic_env.cfg,
        harness="claude",
        raw_stdin=hook_payload,
        foreground=True,
    )
    assert hook_report is not None
    assert hook_report.projects_touched == ["acme-alpha-app"]
    assert hook_report.chunks_changed >= 1

    # Downstream embedding pipeline consumes ONLY the new delta since seq_after_initial
    with ProjectCatalog(alpha_dir, "acme-alpha-app") as cat:
        deltas = cat.get_changes(since_seq=seq_after_initial)
        assert len(deltas) >= 1
        assert all(d.op == "upsert" and d.chunk is not None for d in deltas)
        assert any("jitter" in d.chunk["text"] for d in deltas if d.chunk)

    # Verify integration snippet rendering
    snippets = render_integration_snippets(
        Path("/home/ashlynn/projects/rag"), target="all"
    )
    assert "session-rag" in snippets
    assert "ingest-hook --harness claude" in snippets
    assert "ingest-hook --harness codex" in snippets
    assert "ingest-hook --harness muse" in snippets

    # Smoke-test CLI commands against the isolated synthetic store
    rc = cli_main(
        ["--store-dir", str(synthetic_env.store_dir), "projects", "--json"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert any(p["project_slug"] == "acme-alpha-app" for p in out)

    rc = cli_main(
        [
            "--store-dir",
            str(synthetic_env.store_dir),
            "changes",
            "--project",
            str(synthetic_env.alpha_worktree),
            "--since-seq",
            str(seq_after_initial),
        ]
    )
    assert rc == 0
    delta_lines = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]
    assert len(delta_lines) >= 1

    # Verify registry records all expected projects
    with RegistryStore(synthetic_env.store_dir) as reg:
        slugs = {p["project_slug"] for p in reg.list_projects()}
        assert {"acme-alpha-app", "beta-service", "_global"}.issubset(slugs)
