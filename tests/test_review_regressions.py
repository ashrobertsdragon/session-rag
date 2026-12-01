"""Regression tests for all code review findings (critical, high, medium, low)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from session_rag.config import AppConfig, CollectionConfig, ContentConfig
from session_rag.hooks import run_ingest_hook
from session_rag.models import ArtifactRecord, ChunkRecord
from session_rag.parsers.codex import parse_codex_session
from session_rag.pipeline import SyncPipeline
from session_rag.redaction import Redactor
from session_rag.retriever import ProjectReader
from session_rag.store import ProjectCatalog, RegistryStore


def test_codex_embedded_parent_session_meta_and_forked_filename_do_not_collide(
    tmp_path: Path,
) -> None:
    parent_id = "01a1c13f-5429-7bd2-b36c-332d79410f16"
    child_id = "01a1c1b1-9358-70a2-8a97-c99e93866ca8"
    fork_id = "01a1dda8-0b33-7313-8aeb-fe4d6372e374"

    # Child rollout containing its own session_meta followed by embedded parent session_meta
    child_file = tmp_path / f"rollout-2026-11-09T12-03-22-{child_id}.jsonl"
    child_file.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "type": "session_meta",
                    "timestamp": "2026-11-09T12:03:22Z",
                    "payload": {
                        "id": child_id,
                        "session_id": parent_id,
                        "parent_thread_id": parent_id,
                        "agent_role": "auditor",
                        "cwd": "/projects/blog",
                        "timestamp": "2026-11-09T12:03:22Z",
                    },
                },
                {
                    "type": "session_meta",
                    "timestamp": "2026-11-09T09:58:35Z",
                    "payload": {
                        "id": parent_id,
                        "session_id": parent_id,
                        "parent_thread_id": None,
                        "agent_role": None,
                        "cwd": "/projects/blog",
                        "timestamp": "2026-11-09T09:58:35Z",
                    },
                },
                {
                    "type": "response_item",
                    "timestamp": "2026-11-09T12:03:30Z",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Audit draft."}],
                    },
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Forked rollout filename: rollout-...-<parent>_<fork>.jsonl with session_meta.id == parent_id
    fork_file = tmp_path / f"rollout-2026-11-14T22-22-20-{parent_id}_{fork_id}.jsonl"
    fork_file.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "type": "session_meta",
                    "timestamp": "2026-11-14T22:22:20Z",
                    "payload": {"id": parent_id, "cwd": "/projects/blog"},
                },
                {
                    "type": "response_item",
                    "timestamp": "2026-11-14T22:22:25Z",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Forked branch work."}],
                    },
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    child_sess = parse_codex_session(child_file, "default", ContentConfig(), CollectionConfig())
    fork_sess = parse_codex_session(fork_file, "default", ContentConfig(), CollectionConfig())
    assert child_sess is not None and fork_sess is not None
    assert child_sess.session_id == child_id
    assert child_sess.parent_session_id == parent_id
    assert child_sess.is_subagent is True
    assert child_sess.agent_role == "auditor"
    assert fork_sess.session_id == f"{parent_id}_{fork_id}"
    assert child_sess.session_uid != fork_sess.session_uid


def test_env_secret_does_not_overwrite_provider_redaction_tags() -> None:
    redactor = Redactor(enabled=True)
    text = "ANTHROPIC_API_KEY=sk-ant-api03-abcdefghijklmnopqrstuvwxyz1234"
    out, stats = redactor.redact_text(text)
    assert out == "ANTHROPIC_API_KEY=[REDACTED:ANTHROPIC_KEY]"
    assert stats.total_hits == 1
    assert stats.hits_by_rule == {"ANTHROPIC_KEY": 1}


def test_sync_single_transcript_infers_profile_and_antigravity_meta(synthetic_env) -> None:
    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(export_formats=("jsonl", "parquet"))

    alpha_dir = synthetic_env.store_dir / "projects" / "acme-alpha-app"
    with ProjectCatalog(alpha_dir, "acme-alpha-app") as cat:
        count_before = cat.stats()["session_count"]

    # Fire Claude hook on an EXISTING meredith-profile session -> must NOT duplicate under default
    enc_dir = synthetic_env.claude_profile_root / "projects" / "-acme-alpha-app"
    existing_tr = enc_dir / "cc-sess-999.jsonl"
    run_ingest_hook(
        cfg=synthetic_env.cfg,
        harness="claude",
        raw_stdin=json.dumps(
            {"cwd": str(synthetic_env.alpha_repo), "transcript_path": str(existing_tr)}
        ),
        foreground=True,
    )
    with ProjectCatalog(alpha_dir, "acme-alpha-app") as cat:
        assert cat.stats()["session_count"] == count_before
        uids = [
            r[0]
            for r in cat.con.execute(
                "SELECT session_uid FROM sessions WHERE harness='claude'"
            ).fetchall()
        ]
        assert "claude:meredith:cc-sess-999" in uids
        assert "claude:default:cc-sess-999" not in uids

    # Fire Antigravity hook WITHOUT cwd -> should recover workspace_uri & title from conversation_summaries.db
    ag_tr = (
        synthetic_env.ag_root
        / "brain"
        / "ag-conv-1111"
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    ag_rep = pipeline.sync_single_transcript("antigravity", ag_tr, cwd=None)
    assert ag_rep.projects_touched == ["acme-alpha-app"]
    with ProjectCatalog(alpha_dir, "acme-alpha-app") as cat:
        row = cat.con.execute(
            "SELECT title FROM sessions WHERE session_uid = 'antigravity:default:ag-conv-1111'"
        ).fetchone()
        assert row["title"] == "Auth middleware refactor"


def test_refresh_project_if_stale_respects_cooldown_on_noop_sync(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.harnesses.codex = cfg.harnesses.antigravity = cfg.harnesses.muse = cfg.harnesses.claude = (
        False
    )
    cfg.mcp.refresh_cooldown_seconds = 60

    pdir = cfg.project_dir("demo")
    with ProjectCatalog(pdir, "demo") as cat:
        cat.set_meta("last_refreshed_at", "2020-01-01T00:00:00Z")

    pipeline = SyncPipeline(cfg)
    rep1 = pipeline.refresh_project_if_stale("demo")
    assert rep1 is not None
    with ProjectCatalog(pdir, "demo") as cat:
        assert cat.get_meta("last_refreshed_at") != "2020-01-01T00:00:00Z"

    # Immediate second call must be suppressed by cooldown
    rep2 = pipeline.refresh_project_if_stale("demo")
    assert rep2 is None

    # Unregistered project without catalog.sqlite also honors in-memory cooldown
    rep3 = pipeline.refresh_project_if_stale("never-synced")
    assert rep3 is not None
    assert pipeline.refresh_project_if_stale("never-synced") is None


def test_private_permissions_on_store_and_exports(synthetic_env) -> None:
    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(export_formats=("jsonl", "parquet"))

    assert stat.S_IMODE(synthetic_env.store_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((synthetic_env.store_dir / "registry.sqlite").stat().st_mode) == 0o600

    alpha_dir = synthetic_env.store_dir / "projects" / "acme-alpha-app"
    assert stat.S_IMODE(alpha_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((alpha_dir / "catalog.sqlite").stat().st_mode) == 0o600
    assert stat.S_IMODE((alpha_dir / "project.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((alpha_dir / "exports").stat().st_mode) == 0o700
    assert stat.S_IMODE((alpha_dir / "exports" / "chunks.jsonl").stat().st_mode) == 0o600
    assert stat.S_IMODE((alpha_dir / "exports" / "chunks.parquet").stat().st_mode) == 0o600
    assert stat.S_IMODE((alpha_dir / "exports" / "manifest.json").stat().st_mode) == 0o600


def test_changelog_compaction_never_emits_null_upsert_and_fts_deletes_cleanly(
    tmp_path: Path,
) -> None:
    pdir = tmp_path / "demo"
    with ProjectCatalog(pdir, "demo") as cat:
        art = ArtifactRecord(
            "a1",
            "codex",
            "default",
            "memory",
            "/tmp/m.md",
            "m.md",
            "demo",
            "/tmp",
            "demo",
            content="v1",
        )
        c1 = ChunkRecord(
            "cid_v1",
            None,
            "a1",
            "demo",
            "/tmp",
            "demo",
            None,
            None,
            "alpha_unique_token_v1",
            "h1",
            5,
            21,
            0,
            1,
            "memory",
            "codex",
            "default",
            None,
            None,
            False,
            None,
            "m",
            None,
            None,
            "/tmp/m.md",
            "m.md",
            None,
            None,
            None,
            None,
            False,
            False,
            [],
            0,
            "2026-01-01T00:00:00Z",
        )
        cat.upsert_artifact(art, [c1])
        c2 = ChunkRecord(
            "cid_v2",
            None,
            "a1",
            "demo",
            "/tmp",
            "demo",
            None,
            None,
            "beta_unique_token_v2",
            "h2",
            5,
            20,
            0,
            1,
            "memory",
            "codex",
            "default",
            None,
            None,
            False,
            None,
            "m",
            None,
            None,
            "/tmp/m.md",
            "m.md",
            None,
            None,
            None,
            None,
            False,
            False,
            [],
            0,
            "2026-01-01T00:00:01Z",
        )
        cat.upsert_artifact(art, [c2])

        # Replaying from seq=0 must compact cid_v1 to its delete op and never emit upsert+None
        changes = cat.get_changes(0)
        assert [(c.chunk_id, c.op, c.chunk is not None) for c in changes] == [
            ("cid_v1", "delete", False),
            ("cid_v2", "upsert", True),
        ]
        # Verify old FTS5 row was cleanly deleted via rowid alignment
        old_hits = cat.con.execute(
            "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'alpha_unique_token_v1'"
        ).fetchall()
        new_hits = cat.con.execute(
            "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'beta_unique_token_v2'"
        ).fetchall()
        assert old_hits == []
        assert [r[0] for r in new_hits] == ["cid_v2"]


def test_bounded_get_session_turns_and_list_artifacts(synthetic_env) -> None:
    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(export_formats=())
    reader = ProjectReader(synthetic_env.cfg)

    res = reader.get_session_turns(
        str(synthetic_env.alpha_repo),
        "codex:default:01a17f00-1d96-7792-9c93-32ba197240fd",
        max_turns=1,
    )
    assert res is not None
    assert res["truncated"] is True
    assert res["returned_turns"] == 1

    res_chars = reader.get_session_turns(
        str(synthetic_env.alpha_repo),
        "codex:default:01a17f00-1d96-7792-9c93-32ba197240fd",
        max_turns=10,
        max_chars=25,
    )
    assert res_chars is not None
    assert res_chars["truncated"] is True

    _, arts_page1 = reader.list_artifacts(str(synthetic_env.alpha_repo), limit=1, offset=0)
    _, arts_page2 = reader.list_artifacts(str(synthetic_env.alpha_repo), limit=1, offset=1)
    assert len(arts_page1) == 1 and len(arts_page2) == 1
    assert arts_page1[0]["artifact_uid"] != arts_page2[0]["artifact_uid"]


def test_post_sync_command_preserves_spaces_in_store_dir(synthetic_env) -> None:
    spaced_store = synthetic_env.tmp_path / "My Store Dir" / "session rag"
    synthetic_env.cfg.store_dir = spaced_store
    marker = synthetic_env.tmp_path / "argv_capture.json"
    capture_script = synthetic_env.tmp_path / "capture_args.py"
    capture_script.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
pathlib.Path({str(marker)!r}).write_text(json.dumps(sys.argv[1:]))
""",
        encoding="utf-8",
    )
    capture_script.chmod(capture_script.stat().st_mode | stat.S_IEXEC)
    synthetic_env.cfg.hooks.post_sync_command = (
        f"{capture_script} --dir {{export_dir}} --slug {{project_slug}}"
    )

    pipeline = SyncPipeline(synthetic_env.cfg)
    report = pipeline.sync(target_project=str(synthetic_env.alpha_repo), export_formats=("jsonl",))
    assert not report.warnings
    captured = json.loads(marker.read_text(encoding="utf-8"))
    assert captured[0] == "--dir"
    assert captured[1] == str(spaced_store / "projects" / "acme-alpha-app" / "exports")
    assert captured[2:] == ["--slug", "acme-alpha-app"]


def test_mtime_bump_with_same_hash_updates_watermark_and_avoids_rehash(synthetic_env) -> None:
    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(export_formats=())

    # Touch Muse & Claude files (bump mtime without changing contents)
    muse_file = (
        synthetic_env.muse_root
        / "sessions"
        / "2026"
        / "11"
        / "22"
        / "muse-sess-001"
        / "session.jsonl"
    )
    claude_file = (
        synthetic_env.claude_profile_root / "projects" / "-acme-alpha-app" / "cc-sess-999.jsonl"
    )
    for f in (muse_file, claude_file):
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

    rep = pipeline.sync(export_formats=())
    assert rep.sessions_upserted == 0
    with RegistryStore(synthetic_env.store_dir) as reg:
        for f in (muse_file, claude_file):
            row = reg.get_source_state(str(f))
            assert row is not None
            assert int(row["mtime_ns"]) == f.stat().st_mtime_ns


def test_detached_ingest_hook_places_root_flags_before_subcommand(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import subprocess

    from session_rag.cli import build_parser

    spawned: list[list[str]] = []

    def fake_popen(cmd, **kwargs):
        spawned.append(list(cmd))

        class _DummyProc:
            pid = 12345

        return _DummyProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    cfg = AppConfig(store_dir=tmp_path / "store", config_path=tmp_path / "from_cfg.toml")
    res = run_ingest_hook(
        cfg=cfg,
        harness="codex",
        raw_stdin=json.dumps({"cwd": str(tmp_path / "repo")}),
        foreground=False,
        config_path="/tmp/c.toml",
    )
    assert res is None
    assert len(spawned) == 1
    cmd = spawned[0]
    sub_idx = cmd.index("ingest-hook")
    assert cmd.index("--store-dir") < sub_idx
    assert cmd.index("--config") < sub_idx
    assert cmd[cmd.index("--config") + 1] == "/tmp/c.toml"

    parsed = build_parser().parse_args(cmd[3:])
    assert parsed.command == "ingest-hook"
    assert parsed.harness == "codex"
    assert parsed.foreground is True
    assert parsed.config == "/tmp/c.toml"
    assert parsed.store_dir == str(tmp_path / "store")

