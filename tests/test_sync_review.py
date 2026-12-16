"""Regressions for source safety, concurrent sync, and export recovery."""

from __future__ import annotations

import json
import os
import re
import shlex
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Barrier, Event

import pytest

from session_rag.cli import main as cli_main
from session_rag.config import AgfConfig, AppConfig, HarnessConfig
from session_rag.exporters import export_project
from session_rag.filters import source_file_allowed
from session_rag.hooks import render_integration_snippets, run_ingest_hook
from session_rag.models import ChunkRecord, ProjectInfo
from session_rag.pipeline import SyncPipeline
from session_rag.redaction import Redactor
from session_rag.retriever import ProjectReader
from session_rag.store import (
    SCHEMA_VERSION,
    ProjectCatalog,
    RegistryStore,
    project_lock,
)

ALPHA = "acme-alpha-app"


def _claude_transcript(
    root: Path, workspace: Path, name: str, text: str
) -> Path:
    transcript = root / "projects" / "-fixture" / f"{name}.jsonl"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": name,
                "cwd": str(workspace),
                "gitBranch": "fixture-branch",
                "timestamp": "2026-11-29T16:00:00Z",
                "message": {"role": "user", "content": text},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return transcript


def test_agf_defaults_to_installed_binary(tmp_path, monkeypatch) -> None:
    checkout = tmp_path / "repo"
    (checkout / ".git").mkdir(parents=True)
    subdir = checkout / "subdir"
    subdir.mkdir()
    installed = tmp_path / "bin" / "agf"
    local = subdir / "agf"
    repo_tool = checkout / "bin" / "agf"
    for path in (installed, local, repo_tool):
        path.parent.mkdir(exist_ok=True)
        path.touch(mode=0o700)
    monkeypatch.chdir(subdir)
    monkeypatch.setenv("PATH", os.pathsep.join((".", str(repo_tool.parent))))
    assert AgfConfig().binary is None
    monkeypatch.setenv(
        "PATH", os.environ["PATH"] + os.pathsep + str(installed.parent)
    )
    assert AgfConfig().binary == str(installed)


def test_concurrent_first_syncs_reserve_distinct_slugs(
    tmp_path, monkeypatch
) -> None:
    gate = Barrier(2)
    original_reserve = RegistryStore.reserve_project

    def reserve(registry: RegistryStore, project: ProjectInfo) -> str:
        assert project.project_slug == "widget"
        gate.wait(timeout=10)
        return original_reserve(registry, project)

    monkeypatch.setattr(RegistryStore, "reserve_project", reserve)

    def sync_workspace(number: int) -> Path:
        workspace = tmp_path / f"team-{number}" / "repos" / "widget"
        workspace.mkdir(parents=True)
        root = tmp_path / f"claude-{number}"
        _claude_transcript(
            root, workspace, f"session-{number}", f"Owner {number}"
        )
        cfg = AppConfig(
            store_dir=tmp_path / "store",
            agf=AgfConfig(enabled=False),
            harnesses=HarnessConfig(
                codex=False,
                antigravity=False,
                muse=False,
                claude_roots={"default": root},
            ),
        )
        report = SyncPipeline(cfg).sync(str(workspace), export_formats=())
        assert report.sessions_upserted == 1
        return workspace

    with ThreadPoolExecutor(max_workers=2) as pool:
        workspaces = list(pool.map(sync_workspace, (1, 2)))
    with RegistryStore(tmp_path / "store", read_only=True) as registry:
        roots = registry.existing_slugs_by_root()
    assert len(set(roots.values())) == 2
    for number, workspace in enumerate(workspaces, start=1):
        slug = roots[str(workspace)]
        with ProjectCatalog(
            tmp_path / "store" / "projects" / slug, slug, read_only=True
        ) as cat:
            assert [s.session_id for s in cat.iter_sessions()] == [
                f"session-{number}"
            ]


def test_discovery_and_hook_reject_unsafe_source_paths(
    synthetic_env, monkeypatch
) -> None:
    env = synthetic_env
    pipeline = SyncPipeline(env.cfg)
    outside = _claude_transcript(
        env.tmp_path / "outside", env.alpha_repo, "outside", "Fixture text"
    )
    root = env.claude_profile_root
    sources = root / "projects" / "-fixture"
    sources.mkdir()
    external_link = sources / "outside.jsonl"
    external_link.symlink_to(outside)
    sensitive = sources / "credentials.json"
    sensitive.touch()
    sensitive_link = sources / "alias.jsonl"
    sensitive_link.symlink_to(sensitive)
    linked_dir = root / "projects" / "-elsewhere"
    linked_dir.symlink_to(outside.parent, target_is_directory=True)
    _claude_transcript(root, env.alpha_repo, "valid", "Local fixture text")

    from session_rag.parsers.claude import peek_claude_workspace

    def check_peek(path: Path) -> str | None:
        assert source_file_allowed(path, root)
        return peek_claude_workspace(path)

    monkeypatch.setattr(
        "session_rag.parsers.claude.peek_claude_workspace", check_peek
    )

    for path in (
        outside,
        external_link,
        sensitive_link,
        linked_dir / outside.name,
    ):
        assert not source_file_allowed(path, root)
        assert (
            pipeline.sync_single_transcript("claude", path).projects_touched
            == []
        )

    report = pipeline.sync(
        harnesses={"claude"}, export_formats=(), use_agf=False
    )
    assert report.sessions_upserted > 0
    with ProjectCatalog(
        env.cfg.project_dir(ALPHA), ALPHA, read_only=True
    ) as catalog:
        assert all(
            session.session_id != "outside"
            for session in catalog.iter_sessions()
        )


def test_serialized_json_secrets_keep_valid_json() -> None:
    redactor = Redactor()
    original = {
        "password": 'short"secret',
        "accessToken": "opaque-value",
        "token": 123456,
        "client_secret": "a value with spaces",
        "endpoint": "localhost",
    }
    safe, stats = redactor.redact_text(json.dumps(original))
    assert safe is not None
    assert json.loads(safe) == {
        **dict.fromkeys(
            ("password", "accessToken", "token", "client_secret"),
            "[REDACTED:JSON_SECRET]",
        ),
        "endpoint": "localhost",
    }
    assert stats.total_hits == 4
    repeated, repeated_stats = redactor.redact_text(safe)
    assert repeated == safe
    assert repeated_stats.total_hits == 0


@pytest.mark.parametrize(
    "field",
    [
        "user_token",
        "session_token",
        "csrf_token",
        "sessionToken",
        "CSRF-TOKEN",
        "secret",
        "passwd",
        "pwd",
    ],
)
def test_serialized_json_redacts_credential_aliases(field: str) -> None:
    original = json.dumps({field: "fixture-value", "token_count": 12})
    safe, stats = Redactor().redact_text(original)

    assert safe is not None
    assert json.loads(safe) == {
        field: "[REDACTED:JSON_SECRET]",
        "token_count": 12,
    }
    assert stats.hits_by_rule == {"JSON_SECRET": 1}


def test_disabled_harness_ignores_transcript_even_with_hook(
    synthetic_env,
) -> None:
    env = synthetic_env
    transcript = _claude_transcript(
        env.claude_profile_root, env.alpha_repo, "disabled", "Fixture text"
    )
    env.cfg.harnesses.claude = False
    report = run_ingest_hook(
        env.cfg, "claude", transcript_override=str(transcript), foreground=True
    )
    assert report is not None
    assert report.sessions_upserted == 0
    assert not env.cfg.registry_db_path.exists()


def test_antigravity_fallback_tracks_wal_text_and_metadata(
    synthetic_env,
) -> None:
    env = synthetic_env
    pipeline = SyncPipeline(env.cfg)

    def sync() -> int:
        return pipeline.sync(
            target_project=env.alpha_repo.as_uri(),
            harnesses={"antigravity"},
            use_agf=False,
            export_formats=(),
        ).sessions_upserted

    db_path = env.ag_root / "conversation_summaries.db"
    cid = "ag-conv-2222"
    with closing(sqlite3.connect(db_path)) as live:
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("PRAGMA wal_autocheckpoint=0")
        assert sync() > 0
        main = db_path.stat()

        live.execute(
            "UPDATE conversations_fts SET user_body = ? WHERE conversation_id = ?",
            ("Newly committed fallback body", cid),
        )
        live.commit()
        assert sync() == 1

        live.execute(
            "UPDATE conversation_summaries SET title = ? WHERE conversation_id = ?",
            ("Updated fallback title", cid),
        )
        live.commit()
        assert sync() == 1
        assert sync() == 0
        stat = db_path.stat()
        assert (stat.st_mtime_ns, stat.st_size) == (
            main.st_mtime_ns,
            main.st_size,
        )

    with ProjectCatalog(
        env.cfg.project_dir(ALPHA), ALPHA, read_only=True
    ) as cat:
        session = next(s for s in cat.iter_sessions() if s.session_id == cid)
    assert session.title == "Updated fallback title"
    assert session.turns[0].text == "Newly committed fallback body"


def test_hooks_rebuild_topics_without_advancing_project_recipe(
    synthetic_env,
) -> None:
    env = synthetic_env
    pipeline = SyncPipeline(env.cfg)
    owner_ids = ("hook-first", "hook-second")
    sources = [
        _claude_transcript(
            env.claude_profile_root,
            env.alpha_repo,
            uid,
            "Fixture words about configuring the new authentication service",
        )
        for uid in owner_ids
    ]
    pipeline.sync(use_agf=False, export_formats=())
    old_fingerprint = env.cfg.chunker_fingerprint()
    env.cfg.chunking.passage_tokens = 8
    third = _claude_transcript(
        env.claude_profile_root,
        env.alpha_repo,
        "hook-third",
        "Fixture words about setting up another authentication service",
    )
    assert (
        pipeline.sync_single_transcript(
            "claude", third, export_formats=()
        ).sessions_upserted
        == 1
    )
    with ProjectCatalog(
        env.cfg.project_dir(ALPHA), ALPHA, read_only=True
    ) as cat:
        assert cat.get_meta("chunker_fingerprint") == old_fingerprint
        assert (
            cat.con.execute(
                "SELECT member_count FROM topics WHERE branch = 'fixture-branch'"
            ).fetchone()[0]
            == len(sources) + 1
        )
    report = pipeline.sync(use_agf=False, export_formats=())
    assert report.sessions_upserted == 0
    with ProjectCatalog(
        env.cfg.project_dir(ALPHA), ALPHA, read_only=True
    ) as cat:
        assert (
            cat.get_meta("chunker_fingerprint") == env.cfg.chunker_fingerprint()
        )
        recipes = cat.con.execute(
            "SELECT DISTINCT passage_recipe FROM chunks"
        ).fetchall()
        assert len(recipes) == 1
        assert recipes[0][0].endswith(":8")


def test_unchanged_sync_repairs_missing_stale_and_filtered_exports(
    synthetic_env, capsys, monkeypatch
) -> None:
    env = synthetic_env
    pipeline = SyncPipeline(env.cfg)
    target = str(env.alpha_repo)
    pipeline.sync(target, use_agf=False, export_formats=())

    def publish(formats: tuple[str, ...] = ("jsonl", "parquet")) -> dict:
        report = pipeline.sync(target, use_agf=False, export_formats=formats)
        assert report.sessions_upserted == report.chunks_changed == 0
        return report.exports

    assert publish(("jsonl",))[ALPHA]["complete"]
    assert set(publish()[ALPHA]["files"]) == {"jsonl", "parquet"}
    assert publish() == {}

    exports = env.cfg.project_dir(ALPHA) / "exports"
    (exports / "chunks.jsonl").unlink()
    assert publish()[ALPHA]["complete"]

    def failed_write(_rows: list[dict], _dest: Path) -> None:
        raise OSError("Fixture write failure")

    (exports / "chunks.parquet").unlink()
    with monkeypatch.context() as recovering:
        recovering.setattr(
            "session_rag.exporters._write_parquet_atomic", failed_write
        )
        with pytest.raises(OSError, match="Fixture write failure"):
            publish()
        assert not (exports / "manifest.json").exists()
    assert publish()[ALPHA]["complete"]

    monkeypatch.setattr("session_rag.cli.load_config", lambda **kwargs: env.cfg)
    assert (
        cli_main(
            [
                "export",
                "--project",
                target,
                "--harness",
                "claude",
                "--format",
                "jsonl",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)[ALPHA]["complete"] is False
    assert publish()[ALPHA]["complete"]

    transcript = _claude_transcript(
        env.claude_profile_root,
        env.alpha_repo,
        "after-export",
        "New fixture text",
    )
    pipeline.sync_single_transcript("claude", transcript, export_formats=())
    existing_seq = json.loads((exports / "manifest.json").read_text())[
        "latest_changelog_seq"
    ]
    assert publish()[ALPHA]["latest_changelog_seq"] > existing_seq


def test_export_uses_one_catalog_snapshot(synthetic_env, monkeypatch) -> None:
    env = synthetic_env
    SyncPipeline(env.cfg).sync(use_agf=False, export_formats=())
    project_dir = env.cfg.project_dir(ALPHA)
    read_chunks = ProjectCatalog.iter_chunks

    def read_then_commit(
        catalog: ProjectCatalog,
        *,
        harnesses: list[str] | None = None,
        record_kinds: list[str] | None = None,
        since: str | None = None,
    ) -> list[ChunkRecord]:
        chunks = read_chunks(
            catalog, harnesses=harnesses, record_kinds=record_kinds, since=since
        )
        with ProjectCatalog(project_dir, ALPHA) as writer:
            writer.con.execute(
                "INSERT INTO chunk_changelog (chunk_id, op, recorded_at)"
                " VALUES ('fixture', 'delete', '2026-12-01T00:00:00Z')"
            )
        return chunks

    monkeypatch.setattr(ProjectCatalog, "iter_chunks", read_then_commit)
    with ProjectCatalog(project_dir, ALPHA, read_only=True) as catalog:
        before = catalog.latest_changelog_seq()
        manifest = export_project(catalog, formats=("jsonl",))
        assert manifest["latest_changelog_seq"] == before
        assert catalog.latest_changelog_seq() == before + 1


def test_cli_export_waits_for_the_ingestion_lock(
    synthetic_env, monkeypatch
) -> None:
    cfg = synthetic_env.cfg
    SyncPipeline(cfg).sync(ALPHA, use_agf=False, export_formats=())
    project_dir = cfg.project_dir(ALPHA)
    attempting_lock = Event()

    @contextmanager
    def watched_lock(directory: Path) -> Iterator[None]:
        assert directory == project_dir
        attempting_lock.set()
        with project_lock(directory):
            yield

    monkeypatch.setattr("session_rag.cli.project_lock", watched_lock)
    monkeypatch.setattr("session_rag.cli.load_config", lambda **kwargs: cfg)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with project_lock(project_dir):
            export = pool.submit(
                cli_main, ["export", "--project", ALPHA, "--format", "jsonl"]
            )
            assert attempting_lock.wait(timeout=5)
            assert not (project_dir / "exports" / "manifest.json").exists()
        assert export.result(timeout=5) == 0
    assert (project_dir / "exports" / "manifest.json").is_file()


def test_normal_search_and_changes_skip_statistics(
    synthetic_env, monkeypatch, capsys
) -> None:
    env = synthetic_env
    SyncPipeline(env.cfg).sync(use_agf=False, export_formats=())

    def unexpected_stats(_catalog: ProjectCatalog) -> None:
        pytest.fail("Ordinary retrieval scanned catalog statistics")

    open_catalog = ProjectCatalog.__init__

    def require_read_only(
        catalog: ProjectCatalog,
        directory: Path,
        slug: str,
        *,
        read_only: bool = False,
    ) -> None:
        assert read_only
        open_catalog(catalog, directory, slug, read_only=read_only)

    monkeypatch.setattr(ProjectCatalog, "stats", unexpected_stats)
    monkeypatch.setattr(ProjectCatalog, "__init__", require_read_only)
    reader = ProjectReader(env.cfg)
    resolved, hits = reader.search_history(
        env.alpha_repo.as_uri(), "pyrefly", mode="fts5"
    )
    assert resolved["project_slug"] == ALPHA and hits
    monkeypatch.setattr("session_rag.cli.load_config", lambda **kwargs: env.cfg)
    assert cli_main(["changes", "--project", ALPHA]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])["seq"] >= 1


def test_generated_hook_commands_round_trip_shell_and_json(tmp_path) -> None:
    checkout = tmp_path / 'path with spaces and "quotes"'
    for harness in ("codex", "claude", "muse", "antigravity"):
        snippets = render_integration_snippets(checkout, target=harness)
        if harness == "muse":
            commands = re.findall(r"```bash\n(.*?)\n```", snippets)
        elif harness == "antigravity":
            hooks_json = re.findall(r"```json\n(.*?)\n```", snippets, re.S)[-1]
            stop_entries = json.loads(hooks_json)["session-rag"]["Stop"]
            assert isinstance(stop_entries, list) and len(stop_entries) == 1
            assert "hooks" not in stop_entries[0]
            assert "command" in stop_entries[0]
            commands = [stop_entries[0]["command"]]
        else:
            hooks_json = re.findall(r"```json\n(.*?)\n```", snippets, re.S)[-1]
            hooks = json.loads(hooks_json)["hooks"]
            event = hooks["Stop"][0]
            commands = [
                (event if harness == "codex" else event["hooks"][0])["command"]
            ]
        assert [shlex.split(command) for command in commands] == [
            [
                "uv",
                "--directory",
                str(checkout),
                "run",
                "session-rag",
                "ingest-hook",
                "--harness",
                harness,
            ]
        ]


def test_installed_snippets_use_bare_session_rag_commands(tmp_path) -> None:
    checkout = tmp_path / "repo"
    for harness in ("codex", "claude", "muse", "antigravity"):
        snippets = render_integration_snippets(
            checkout, target=harness, command_style="installed"
        )
        assert "uv --directory" not in snippets
        assert str(checkout) not in snippets
        if harness == "muse":
            hook_commands = re.findall(r"```bash\n(.*?)\n```", snippets)
        elif harness == "antigravity":
            hooks_json = re.findall(r"```json\n(.*?)\n```", snippets, re.S)[-1]
            hook_commands = [
                json.loads(hooks_json)["session-rag"]["Stop"][0]["command"]
            ]
        else:
            hooks_json = re.findall(r"```json\n(.*?)\n```", snippets, re.S)[-1]
            event = json.loads(hooks_json)["hooks"]["Stop"][0]
            hook_commands = [
                (event if harness == "codex" else event["hooks"][0])["command"]
            ]
        assert [shlex.split(cmd) for cmd in hook_commands] == [
            ["session-rag", "ingest-hook", "--harness", harness]
        ]
        if harness == "codex":
            toml_block = re.findall(r"```toml\n(.*?)\n```", snippets, re.S)[0]
            assert 'command = "session-rag"' in toml_block
            assert 'args = ["mcp"]' in toml_block
        else:
            mcp_json = re.findall(r"```json\n(.*?)\n```", snippets, re.S)[0]
            server = json.loads(mcp_json)["mcpServers"]["session-rag"]
            assert server == {"command": "session-rag", "args": ["mcp"]}


def test_unknown_snippet_command_style_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unknown command style"):
        render_integration_snippets(tmp_path, command_style="homebrew")


def test_antigravity_camel_case_hook_payload_ingests_single_transcript(
    synthetic_env,
) -> None:
    env = synthetic_env
    cid = "ag-camel-hook-001"
    transcript = (
        env.ag_root
        / "brain"
        / cid
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "USER_INPUT",
                        "created_at": "2026-12-14T10:00:00Z",
                        "content": "Investigate antigravity hook camelCase payload",
                    }
                ),
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-14T10:00:05Z",
                        "model": "gemini-4",
                        "content": "Fixed transcriptPath and workspacePaths extraction.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    payload = json.dumps(
        {
            "conversationId": cid,
            "workspacePaths": [str(env.alpha_repo)],
            "transcriptPath": str(transcript),
        }
    )
    report = run_ingest_hook(
        cfg=env.cfg,
        harness="antigravity",
        raw_stdin=payload,
        foreground=True,
    )
    assert report is not None
    assert report.files_scanned == 1
    assert report.sessions_upserted == 1
    assert report.projects_touched == [ALPHA]

    with ProjectCatalog(
        env.cfg.project_dir(ALPHA), ALPHA, read_only=True
    ) as cat:
        sessions = {s.session_id: s for s in cat.iter_sessions()}
    assert cid in sessions
    assert sessions[cid].project_slug == ALPHA


def test_reranker_setup_failure_preserves_fts_results(
    synthetic_env, monkeypatch
) -> None:
    cfg = synthetic_env.cfg
    for i in (1, 2):
        _claude_transcript(
            synthetic_env.claude_profile_root,
            synthetic_env.alpha_repo,
            f"rerank-{i}",
            f"Rerankfixture evidence from session {i}",
        )
    SyncPipeline(cfg).sync(ALPHA, use_agf=False, export_formats=())
    reader = ProjectReader(cfg)
    _, baseline = reader.search_history(ALPHA, "rerankfixture", mode="fts5")
    assert len(baseline) >= 2

    cfg.rerank.enabled = True
    cfg.rerank.provider = "cohere_compatible"
    cfg.rerank.model = "rerank-fixture"
    cfg.rerank.api_key_env = None
    _, hits = reader.search_history(ALPHA, "rerankfixture", mode="fts5")
    assert hits == baseline

    def unexpected_init(_cfg: AppConfig) -> None:
        pytest.fail("Initialized a reranker for an empty shortlist")

    monkeypatch.setattr(
        "session_rag.retriever.create_reranker", unexpected_init
    )
    _, empty = reader.search_history(ALPHA, "noresultfixture", mode="fts5")
    assert empty == []


def test_catalog_migration_and_upsert_recover_from_orphaned_passages_fts(
    synthetic_env,
) -> None:
    env = synthetic_env
    SyncPipeline(env.cfg).sync(ALPHA, use_agf=False, export_formats=())
    db_path = env.cfg.project_dir(ALPHA) / "catalog.sqlite"

    with closing(sqlite3.connect(db_path)) as con:
        max_rowid = con.execute(
            "SELECT COALESCE(MAX(rowid), 0) FROM passages"
        ).fetchone()[0]
        next_rowid = int(max_rowid) + 1
        con.execute(
            "INSERT INTO passages_fts (rowid, passage_id, text) VALUES (?, ?, ?)",
            (next_rowid, "orphan-passage-1", "stale orphaned passage text"),
        )
        con.execute(
            "UPDATE catalog_meta SET value = '9' WHERE key = 'schema_version'"
        )
        con.commit()

    with ProjectCatalog(env.cfg.project_dir(ALPHA), ALPHA) as cat:
        assert cat.get_meta("schema_version") == SCHEMA_VERSION
        orphaned = cat.con.execute(
            "SELECT count(*) FROM passages_fts "
            "WHERE rowid NOT IN (SELECT rowid FROM passages)"
        ).fetchone()[0]
        assert orphaned == 0

    with closing(sqlite3.connect(db_path)) as con:
        max_rowid = con.execute(
            "SELECT COALESCE(MAX(rowid), 0) FROM passages"
        ).fetchone()[0]
        next_rowid = int(max_rowid) + 1
        con.execute(
            "INSERT INTO passages_fts (rowid, passage_id, text) VALUES (?, ?, ?)",
            (next_rowid, "orphan-passage-2", "colliding orphaned passage text"),
        )
        con.commit()

    _claude_transcript(
        env.claude_profile_root,
        env.alpha_repo,
        "orphan-recovery",
        "Fresh transcript content after orphaned passages_fts cleanup",
    )
    report = SyncPipeline(env.cfg).sync(ALPHA, use_agf=False, export_formats=())
    assert report.sessions_upserted >= 1

    with ProjectCatalog(
        env.cfg.project_dir(ALPHA), ALPHA, read_only=True
    ) as cat:
        p_cnt = cat.con.execute("SELECT count(*) FROM passages").fetchone()[0]
        fts_cnt = cat.con.execute(
            "SELECT count(*) FROM passages_fts"
        ).fetchone()[0]
        assert p_cnt == fts_cnt


def test_catalog_refuses_newer_schema_version(synthetic_env) -> None:
    env = synthetic_env
    SyncPipeline(env.cfg).sync(ALPHA, use_agf=False, export_formats=())
    with ProjectCatalog(env.cfg.project_dir(ALPHA), ALPHA) as cat:
        cat.set_meta("schema_version", "999")
    with pytest.raises(RuntimeError, match="newer than this"):
        ProjectCatalog(env.cfg.project_dir(ALPHA), ALPHA).close()
    with pytest.raises(RuntimeError, match="newer than this"):
        ProjectCatalog(
            env.cfg.project_dir(ALPHA), ALPHA, read_only=True
        ).close()


def test_interrupted_sync_recovers_on_retry(synthetic_env, monkeypatch) -> None:
    from session_rag.purge import purge_project

    env = synthetic_env
    baseline = SyncPipeline(env.cfg).sync(
        ALPHA, use_agf=False, export_formats=()
    )
    assert baseline.sessions_upserted > 2
    with ProjectCatalog(
        env.cfg.project_dir(ALPHA), ALPHA, read_only=True
    ) as cat:
        stats = cat.stats()
        before = (stats["session_count"], stats["chunk_count"])

    purge_project(env.cfg, ALPHA)

    orig_upsert = ProjectCatalog.upsert_session
    calls = 0

    def flaky_upsert(self, session, chunks, **kwargs) -> int:
        nonlocal calls
        calls += 1
        if calls > 2:
            raise RuntimeError("simulated crash mid-sync")
        return orig_upsert(self, session, chunks, **kwargs)

    monkeypatch.setattr(ProjectCatalog, "upsert_session", flaky_upsert)
    with pytest.raises(RuntimeError, match="simulated crash"):
        SyncPipeline(env.cfg).sync(ALPHA, use_agf=False, export_formats=())
    assert calls == 3
    monkeypatch.undo()

    retry = SyncPipeline(env.cfg).sync(ALPHA, use_agf=False, export_formats=())
    with ProjectCatalog(
        env.cfg.project_dir(ALPHA), ALPHA, read_only=True
    ) as cat:
        stats = cat.stats()
        after = (stats["session_count"], stats["chunk_count"])
    assert after == before
    assert retry.files_skipped_unchanged >= 2
    assert retry.sessions_upserted == baseline.sessions_upserted - 2
