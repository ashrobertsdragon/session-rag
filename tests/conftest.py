"""Synthetic multi-harness fixtures (no real/personal session data) for pytest."""

from __future__ import annotations

import json
import sqlite3
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from session_rag.config import (
    AgfConfig,
    AppConfig,
    ChunkingConfig,
    CollectionConfig,
    ContentConfig,
    HarnessConfig,
)


def _write_zstd_jsonl(path: Path, records: list[dict]) -> None:
    raw = ("\n".join(json.dumps(r) for r in records) + "\n").encode("utf-8")
    try:
        from compression import zstd as std_zstd  # type: ignore[import-not-found]

        with std_zstd.open(path, "wb") as f:
            f.write(raw)
    except ImportError:
        import zstandard

        cctx = zstandard.ZstdCompressor()
        path.write_bytes(cctx.compress(raw))


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("# Alpha App\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


@dataclass
class SyntheticEnv:
    tmp_path: Path
    alpha_repo: Path
    alpha_worktree: Path
    alpha_subdir: Path
    beta_repo: Path
    store_dir: Path
    codex_root: Path
    ag_root: Path
    muse_root: Path
    claude_profile_root: Path
    fake_agf: Path
    cfg: AppConfig


@pytest.fixture
def synthetic_env(tmp_path: Path) -> SyntheticEnv:
    projects_root = tmp_path / "projects"
    alpha_repo = projects_root / "acme" / "alpha-app"
    _init_git_repo(alpha_repo)

    # Real git worktree + subdirectory inside alpha_repo
    alpha_worktree = alpha_repo / ".worktrees" / "feat-auth"
    subprocess.run(
        [
            "git",
            "worktree",
            "add",
            "-q",
            "-b",
            "feat/auth",
            str(alpha_worktree),
        ],
        cwd=alpha_repo,
        check=True,
    )
    alpha_subdir = alpha_repo / "packages" / "core"
    alpha_subdir.mkdir(parents=True, exist_ok=True)

    beta_repo = projects_root / "beta-service"
    _init_git_repo(beta_repo)

    store_dir = tmp_path / "store"

    # --- 1. CODEX ---
    codex_root = tmp_path / "codex_home"
    (codex_root / "sessions" / "2026" / "11" / "20").mkdir(parents=True)
    (codex_root / "archived_sessions").mkdir(parents=True)
    (codex_root / "memories" / "rollout_summaries").mkdir(parents=True)
    # Decoy auth.json that must NEVER be ingested
    (codex_root / "auth.json").write_text(
        '{"token": "sk-ant-shouldneverberead1234567890"}', encoding="utf-8"
    )

    codex_sid = "01a17f00-1d96-7792-9c93-32ba197240fd"
    codex_active = (
        codex_root
        / "sessions"
        / "2026"
        / "11"
        / "20"
        / f"rollout-{codex_sid}.jsonl"
    )
    codex_records = [
        {
            "type": "session_meta",
            "timestamp": "2026-11-20T10:00:00Z",
            "payload": {
                "id": codex_sid,
                "cwd": str(alpha_subdir),
                "model_provider": "openai",
                "timestamp": "2026-11-20T10:00:00Z",
            },
        },
        {
            "type": "turn_context",
            "timestamp": "2026-11-20T10:00:01Z",
            "payload": {"model": "gpt-5.4-codex", "cwd": str(alpha_subdir)},
        },
        {
            "type": "response_item",
            "timestamp": "2026-11-20T10:00:02Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "# AGENTS.md instructions for repo\nboilerplate",
                    }
                ],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-11-20T10:00:05Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Fix the pyrefly type warnings in core/cache.py. Do not leak sk-ant-api03-secretvalue1234567890123456.",
                    }
                ],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-11-20T10:00:10Z",
            "payload": {
                "type": "reasoning",
                "encrypted_content": "OPAQUE_ENCRYPTED",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": "Inspecting cache.py generics to resolve pyrefly warning.",
                    }
                ],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-11-20T10:00:12Z",
            "payload": {
                "type": "function_call",
                "call_id": "call_1",
                "name": "exec_command",
                "arguments": json.dumps(
                    {"cmd": "uv run pyrefly check packages/core/cache.py"}
                ),
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-11-20T10:00:14Z",
            "payload": {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "0 errors found",
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-11-20T10:00:15Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Fixed the pyrefly generic annotations in core/cache.py.",
                    }
                ],
            },
        },
    ]
    codex_active.write_text(
        "\n".join(json.dumps(r) for r in codex_records)
        + "\n{corrupt_trailing_line\n",
        encoding="utf-8",
    )

    # Codex archived .jsonl.zst (subagent linked to codex_sid!)
    codex_sub_sid = "01a17f00-2222-7792-9c93-32ba197240fd"
    codex_arch_path = (
        codex_root / "archived_sessions" / f"rollout-{codex_sub_sid}.jsonl.zst"
    )
    _write_zstd_jsonl(
        codex_arch_path,
        [
            {
                "type": "session_meta",
                "timestamp": "2026-11-20T10:05:00Z",
                "payload": {
                    "id": codex_sub_sid,
                    "parent_thread_id": codex_sid,
                    "agent_role": "reviewer",
                    "cwd": str(alpha_repo),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-11-20T10:05:05Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Review the cache.py typing fix.",
                        }
                    ],
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-11-20T10:05:10Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Approved: cache.py typing is clean and regression-free.",
                        }
                    ],
                },
            },
        ],
    )

    # Codex memory file (global)
    (codex_root / "memories" / "MEMORY.md").write_text(
        "# Global Codex Memory\n\nAlways run `uv run pytest` before pushing.\n",
        encoding="utf-8",
    )

    # --- 2. ANTIGRAVITY CLI ---
    ag_root = tmp_path / "ag_home"
    ag_root.mkdir(parents=True)
    ag_cid_main = "ag-conv-1111"
    ag_cid_fts = "ag-conv-2222"
    ag_cid_beta = "ag-conv-beta"

    # Build conversation_summaries.db in WAL mode
    ag_db = ag_root / "conversation_summaries.db"
    con = sqlite3.connect(str(ag_db))
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(
        """
        CREATE TABLE conversation_summaries (
            conversation_id TEXT PRIMARY KEY,
            title TEXT DEFAULT '',
            preview TEXT DEFAULT '',
            step_count INTEGER DEFAULT 0,
            last_modified_time TEXT NOT NULL,
            workspace_uris TEXT NOT NULL,
            status TEXT DEFAULT '',
            source TEXT DEFAULT '',
            project_id TEXT DEFAULT '',
            agent_name TEXT DEFAULT '',
            parent_conversation_id TEXT DEFAULT '',
            nesting_depth INTEGER DEFAULT 0
        );
        CREATE VIRTUAL TABLE conversations_fts USING fts5(
            conversation_id UNINDEXED,
            chunk_index UNINDEXED,
            last_modified_time UNINDEXED,
            title,
            workspace,
            user_body,
            agent_body
        );
        """
    )
    con.execute(
        "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ag_cid_main,
            "Auth middleware refactor",
            "Refactored JWT validation",
            5,
            "2026-11-21 14:00:00.123456789+00:00",
            json.dumps([f"file://{alpha_worktree}"]),
            "IDLE",
            "cli",
            "p1",
            "architect",
            "",
            0,
        ),
    )
    con.execute(
        "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ag_cid_fts,
            "Legacy FTS-only discussion",
            "Fallback content",
            2,
            "2026-11-18 09:00:00+00:00",
            json.dumps([f"file://{alpha_repo}"]),
            "IDLE",
            "cli",
            "p1",
            "",
            "",
            0,
        ),
    )
    con.execute(
        "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ag_cid_beta,
            "Beta billing job",
            "Stripe webhook handler",
            2,
            "2026-11-19 12:00:00+00:00",
            json.dumps([f"file://{beta_repo}"]),
            "IDLE",
            "cli",
            "p2",
            "",
            "",
            0,
        ),
    )
    con.execute(
        "INSERT INTO conversations_fts (conversation_id, chunk_index, last_modified_time, title, workspace, user_body, agent_body) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            ag_cid_fts,
            "0",
            "2026-11-18T09:00:00Z",
            "Legacy FTS-only discussion",
            str(alpha_repo),
            "Why did we choose sqlite WAL mode for local cache?",
            "Because WAL allows concurrent readers during background hook writes.",
        ),
    )
    con.commit()
    con.close()

    # Antigravity transcript.jsonl + brain artifact
    ag_log_dir = ag_root / "brain" / ag_cid_main / ".system_generated" / "logs"
    ag_log_dir.mkdir(parents=True)
    ag_tr = ag_log_dir / "transcript.jsonl"
    ag_tr.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "type": "USER_INPUT",
                    "created_at": "2026-11-21T13:50:00Z",
                    "content": "Design the JWT auth middleware rotation strategy.",
                },
                {
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-11-21T13:51:00Z",
                    "model": "gemini-4-neon",
                    "thinking": "Need dual-key JWKS window so active tokens stay valid during rotation.",
                    "tool_calls": [
                        {
                            "name": "run_command",
                            "args": {
                                "CommandLine": "uv run pytest tests/test_auth.py"
                            },
                        }
                    ],
                    "content": "Implemented dual-key JWKS rotation in auth/middleware.py.",
                },
                {
                    "type": "RUN_COMMAND",
                    "created_at": "2026-11-21T13:51:05Z",
                    "exit_code": 0,
                    "content": "12 passed in 0.42s",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ag_plan = ag_root / "brain" / ag_cid_main / "implementation_plan.md"
    ag_plan.write_text(
        "# Auth Middleware Plan\n\n## JWKS Rotation\nSupport overlapping signing keys for 24 hours.\n",
        encoding="utf-8",
    )
    Path(f"{ag_plan}.metadata.json").write_text(
        json.dumps(
            {
                "summary": "Dual-key JWKS plan",
                "updatedAt": "2026-11-21T14:00:00Z",
                "userFacing": True,
            }
        ),
        encoding="utf-8",
    )

    # Beta repo Antigravity transcript
    ag_beta_dir = ag_root / "brain" / ag_cid_beta / ".system_generated" / "logs"
    ag_beta_dir.mkdir(parents=True)
    (ag_beta_dir / "transcript.jsonl").write_text(
        json.dumps(
            {
                "type": "USER_INPUT",
                "created_at": "2026-11-19T12:00:00Z",
                "content": "Handle Stripe invoice.paid webhook in beta-service.",
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-11-19T12:01:00Z",
                "content": "Added idempotent webhook handler in beta/billing.py.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # --- 3. MUSE CODE ---
    muse_root = tmp_path / "muse_home"
    muse_sid = "muse-sess-001"
    muse_sub_sid = "muse-sub-002"
    muse_sess_dir = muse_root / "sessions" / "2026" / "11" / "22" / muse_sid
    muse_sub_dir = muse_sess_dir / "subagent" / muse_sub_sid
    muse_sub_dir.mkdir(parents=True)

    (muse_sess_dir / "session.jsonl").write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "record_type": "event",
                    "payload_type": "runtime.session.metadata",
                    "recorded_at": "2026-11-22T08:00:00Z",
                    "payload": {
                        "kind": "metadata",
                        "record": {
                            "workspace_root": str(alpha_worktree),
                            "model_id": "muse-pro",
                        },
                    },
                },
                {
                    "record_type": "event",
                    "payload_type": "session.workspace_branch.observed",
                    "recorded_at": "2026-11-22T08:00:01Z",
                    "payload": {
                        "kind": "branch",
                        "record": {
                            "reference": "feat/auth",
                            "workspace_root": str(alpha_worktree),
                        },
                    },
                },
                {
                    "record_type": "event",
                    "payload_type": "session.name.changed",
                    "recorded_at": "2026-11-22T08:00:02Z",
                    "payload": {"new_name": "Rate limiter tuning"},
                },
                {
                    "record_type": "event",
                    "payload_type": "runtime.user_intent.accepted",
                    "recorded_at": "2026-11-22T08:00:03Z",
                    "payload": {
                        "model_messages": [
                            {
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "Tune the Redis token bucket rate limiter.",
                                    }
                                ]
                            }
                        ]
                    },
                },
                {
                    "record_type": "event",
                    "payload_type": "runtime.session",
                    "recorded_at": "2026-11-22T08:00:05Z",
                    "payload": {
                        "event": {
                            "kind": "reasoning_summary_committed",
                            "text": "Checking burst limit vs sustained RPS in rate_limit.py.",
                        }
                    },
                },
                {
                    "record_type": "event",
                    "payload_type": "runtime.session",
                    "recorded_at": "2026-11-22T08:00:06Z",
                    "payload": {
                        "event": {
                            "kind": "assistant_tool_calls_committed",
                            "tool_calls": [
                                {
                                    "id": "m_tc_1",
                                    "name": "edit_file",
                                    "arguments": {"path": "auth/rate_limit.py"},
                                }
                            ],
                        }
                    },
                },
                {
                    "record_type": "event",
                    "payload_type": "runtime.session",
                    "recorded_at": "2026-11-22T08:00:07Z",
                    "payload": {
                        "event": {
                            "kind": "tool_result_batch_committed",
                            "results": [
                                {
                                    "call_id": "m_tc_1",
                                    "output": "edited auth/rate_limit.py",
                                }
                            ],
                        }
                    },
                },
                {
                    "record_type": "event",
                    "payload_type": "runtime.session",
                    "recorded_at": "2026-11-22T08:00:08Z",
                    "payload": {
                        "event": {
                            "kind": "assistant_message_committed",
                            "text": "Increased Redis burst capacity to 200 tokens in auth/rate_limit.py.",
                        }
                    },
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (muse_sub_dir / "session.jsonl").write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "record_type": "event",
                    "payload_type": "runtime.session",
                    "recorded_at": "2026-11-22T08:01:00Z",
                    "payload": {
                        "event": {
                            "kind": "started",
                            "prompt": "Benchmark rate limiter latency.",
                        }
                    },
                },
                {
                    "record_type": "event",
                    "payload_type": "runtime.session",
                    "recorded_at": "2026-11-22T08:01:10Z",
                    "payload": {
                        "event": {
                            "kind": "assistant_message_committed",
                            "text": "P99 latency under 1.8ms with pipelined Lua script.",
                        }
                    },
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # --- 4. CLAUDE CODE (Profile: meredith) ---
    claude_profile_root = tmp_path / "profiles" / "meredith" / ".claude"
    enc_dir = claude_profile_root / "projects" / "-acme-alpha-app"
    cc_sid = "cc-sess-999"
    (enc_dir / cc_sid / "subagents").mkdir(parents=True)
    (enc_dir / "memory").mkdir(parents=True)

    (enc_dir / f"{cc_sid}.jsonl").write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "type": "ai-title",
                    "sessionId": cc_sid,
                    "aiTitle": "Database migration audit",
                },
                {
                    "type": "user",
                    "sessionId": cc_sid,
                    "cwd": str(alpha_repo),
                    "gitBranch": "main",
                    "timestamp": "2026-11-23T16:00:00Z",
                    "message": {
                        "role": "user",
                        "content": "Audit Alembic migration 0042 for table locks.",
                    },
                },
                {
                    "type": "assistant",
                    "sessionId": cc_sid,
                    "cwd": str(alpha_repo),
                    "gitBranch": "main",
                    "timestamp": "2026-11-23T16:00:10Z",
                    "message": {
                        "model": "claude-opus-4-6",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "CREATE INDEX without CONCURRENTLY takes a write lock.",
                            },
                            {"type": "redacted_thinking", "data": "OPAQUE"},
                            {
                                "type": "tool_use",
                                "id": "tu_1",
                                "name": "Read",
                                "input": {
                                    "file_path": "migrations/0042_add_idx.py"
                                },
                            },
                            {
                                "type": "text",
                                "text": "Migration 0042 must use CREATE INDEX CONCURRENTLY to avoid blocking writes.",
                            },
                        ],
                    },
                },
                {
                    "type": "user",
                    "sessionId": cc_sid,
                    "cwd": str(alpha_repo),
                    "timestamp": "2026-11-23T16:00:12Z",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "tu_1",
                                "content": "op.create_index(...)",
                            }
                        ],
                    },
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (enc_dir / cc_sid / "subagents" / "agent-sqlcheck.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": cc_sid,
                "agentId": "sqlcheck",
                "cwd": str(alpha_repo),
                "timestamp": "2026-11-23T16:02:00Z",
                "message": {
                    "role": "user",
                    "content": "Check rollback script for 0042.",
                },
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "assistant",
                "sessionId": cc_sid,
                "agentId": "sqlcheck",
                "cwd": str(alpha_repo),
                "timestamp": "2026-11-23T16:02:05Z",
                "message": {
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {
                            "type": "text",
                            "text": "Rollback uses DROP INDEX CONCURRENTLY safely.",
                        }
                    ],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    (enc_dir / "memory" / "MEMORY.md").write_text(
        "# Alpha App Memory\n\nAlways use CONCURRENTLY for Postgres index migrations.\n",
        encoding="utf-8",
    )

    # --- 5. FAKE ./agf EXECUTABLE ---
    fake_agf = tmp_path / "fake_agf"
    fake_agf.write_text(
        f"""#!/usr/bin/env python3
import json, os, sys
agent_filter = None
if "--agent" in sys.argv:
    agent_filter = sys.argv[sys.argv.index("--agent") + 1]
claude_dir = os.environ.get("CLAUDE_CONFIG_DIR")
if agent_filter == "claude" and claude_dir:
    sessions = [{{
        "agent": "claude",
        "session_id": "{cc_sid}",
        "project_path": "{alpha_repo}",
        "project_name": "alpha-app",
        "git_branch": "main",
        "interactive": True,
        "summaries": ["Alembic 0042 lock audit"],
        "timestamp_ms": 1795449600000
    }}]
else:
    sessions = [{{
        "agent": "codex",
        "session_id": "{codex_sid}",
        "project_path": "{alpha_subdir}",
        "project_name": "core",
        "git_branch": "fix/pyrefly-cache",
        "interactive": True,
        "summaries": ["Fix pyrefly warnings in core/cache.py"],
        "timestamp_ms": 1795168800000
    }}]
print(json.dumps({{"ok": True, "schema_version": 1, "data": {{"sessions": sessions, "total": len(sessions), "next_offset": len(sessions)}}}}))
""",
        encoding="utf-8",
    )
    fake_agf.chmod(fake_agf.stat().st_mode | stat.S_IEXEC)

    cfg = AppConfig(
        store_dir=store_dir,
        harnesses=HarnessConfig(
            codex_roots={"default": codex_root},
            antigravity_roots={"default": ag_root},
            muse_roots={"default": muse_root},
            claude_roots={"meredith": claude_profile_root},
        ),
        collection=CollectionConfig(),
        agf=AgfConfig(enabled=True, binary=str(fake_agf), timeout_seconds=10),
        content=ContentConfig(),
        chunking=ChunkingConfig(
            target_tokens=1800,
            max_tokens=2000,
            min_tokens=50,
            overlap_tokens=150,
        ),
    )

    return SyntheticEnv(
        tmp_path=tmp_path,
        alpha_repo=alpha_repo,
        alpha_worktree=alpha_worktree,
        alpha_subdir=alpha_subdir,
        beta_repo=beta_repo,
        store_dir=store_dir,
        codex_root=codex_root,
        ag_root=ag_root,
        muse_root=muse_root,
        claude_profile_root=claude_profile_root,
        fake_agf=fake_agf,
        cfg=cfg,
    )
