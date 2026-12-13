"""Tests for Codex, Antigravity CLI, Muse Code, Claude Code parsers and agf enricher."""

from __future__ import annotations

from session_rag.agf_enricher import collect_agf_index
from session_rag.config import AgfConfig
from session_rag.parsers.antigravity import (
    load_antigravity_snapshot,
    parse_antigravity_artifact,
    parse_antigravity_fts_fallback,
    parse_antigravity_transcript,
)
from session_rag.parsers.claude import (
    discover_claude_sources,
    parse_claude_memory,
    parse_claude_session,
    resolve_encoded_dir_workspace,
)
from session_rag.parsers.codex import (
    discover_codex_sources,
    parse_codex_memory,
    parse_codex_session,
)
from session_rag.parsers.muse import discover_muse_sessions, parse_muse_session


def test_codex_parser_active_zst_subagent_and_memory(synthetic_env) -> None:
    sources = discover_codex_sources(
        synthetic_env.cfg.harnesses.codex_roots, synthetic_env.cfg.collection
    )
    # auth.json decoy excluded; 2 sessions (active + .zst) + 1 memory
    paths = [s.path.name for s in sources]
    assert "auth.json" not in paths
    assert any(n.endswith(".jsonl.zst") for n in paths)
    assert "MEMORY.md" in paths

    sessions = [
        parse_codex_session(
            s.path,
            s.profile,
            synthetic_env.cfg.content,
            synthetic_env.cfg.collection,
        )
        for s in sources
        if s.kind == "session"
    ]
    sessions = [s for s in sessions if s is not None]
    assert len(sessions) == 2

    main_s = next(s for s in sessions if not s.is_subagent)
    sub_s = next(s for s in sessions if s.is_subagent)
    # Boilerplate AGENTS.md user message was stripped
    assert len(main_s.turns) == 2
    assert "pyrefly" in main_s.turns[0].text
    assert main_s.turns[1].thinking is not None
    assert "pyrefly" in main_s.turns[1].thinking
    assert main_s.turns[1].tool_calls[0].tool_name == "exec_command"
    assert main_s.turns[1].tool_calls[0].status == "ok"

    assert sub_s.record_kind == "subagent_transcript"
    assert sub_s.parent_session_id == main_s.session_id
    assert sub_s.agent_role == "reviewer"

    mem_src = next(s for s in sources if s.kind == "memory")
    mem = parse_codex_memory(
        mem_src.path, mem_src.profile, synthetic_env.codex_root
    )
    assert mem is not None
    assert mem.record_kind == "memory"
    assert "uv run pytest" in mem.content


def test_antigravity_parser_snapshot_transcript_fts_and_artifact(
    synthetic_env,
) -> None:
    summaries, snap_con = load_antigravity_snapshot(synthetic_env.ag_root)
    assert snap_con is not None
    try:
        assert "ag-conv-1111" in summaries
        tr_path = (
            synthetic_env.ag_root
            / "brain"
            / "ag-conv-1111"
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        sess = parse_antigravity_transcript(
            tr_path,
            "ag-conv-1111",
            "default",
            summaries["ag-conv-1111"],
            synthetic_env.cfg.content,
            synthetic_env.cfg.collection,
        )
        assert sess is not None
        assert sess.title == "Auth middleware refactor"
        assert len(sess.turns) == 2
        assert sess.turns[1].thinking and "JWKS" in sess.turns[1].thinking
        assert sess.turns[1].tool_calls[0].status == "exit:0"

        # FTS fallback for conversation without transcript.jsonl
        fts_sess = parse_antigravity_fts_fallback(
            snap_con,
            synthetic_env.ag_root / "conversation_summaries.db",
            "ag-conv-2222",
            "default",
            summaries["ag-conv-2222"],
            synthetic_env.cfg.collection,
        )
        assert fts_sess is not None
        assert fts_sess.record_kind == "fts_fallback"
        assert any("WAL" in t.text for t in fts_sess.turns)

        # Artifact with .metadata.json
        art_path = (
            synthetic_env.ag_root
            / "brain"
            / "ag-conv-1111"
            / "implementation_plan.md"
        )
        art = parse_antigravity_artifact(
            art_path, "ag-conv-1111", "default", summaries["ag-conv-1111"]
        )
        assert art is not None
        assert art.summary == "Dual-key JWKS plan"
        assert art.title == "Auth Middleware Plan"
    finally:
        snap_con.close()


def test_muse_parser_session_and_subagent(synthetic_env) -> None:
    sources = discover_muse_sessions(
        synthetic_env.cfg.harnesses.muse_roots, synthetic_env.cfg.collection
    )
    assert len(sources) == 2
    main_src = next(s for s in sources if not s.is_subagent)
    sub_src = next(s for s in sources if s.is_subagent)

    main_s = parse_muse_session(
        main_src, synthetic_env.cfg.content, synthetic_env.cfg.collection
    )
    assert main_s is not None
    assert main_s.title == "Rate limiter tuning"
    assert main_s.git_branch == "feat/auth"
    assert main_s.model == "muse-pro"
    assert len(main_s.turns) == 2
    assert (
        main_s.turns[1].thinking and "burst limit" in main_s.turns[1].thinking
    )
    assert main_s.turns[1].tool_calls[0].tool_name == "edit_file"

    sub_s = parse_muse_session(
        sub_src,
        synthetic_env.cfg.content,
        synthetic_env.cfg.collection,
        fallback_workspace=main_s.raw_workspace_path,
    )
    assert sub_s is not None
    assert sub_s.is_subagent is True
    assert sub_s.parent_session_id == main_s.session_id
    assert sub_s.raw_workspace_path == main_s.raw_workspace_path


def test_claude_parser_profile_subagent_and_memory(synthetic_env) -> None:
    sources = discover_claude_sources(
        synthetic_env.cfg.harnesses.claude_roots, synthetic_env.cfg.collection
    )
    kinds = {s.kind for s in sources}
    assert kinds == {"session", "subagent", "memory"}

    main_src = next(s for s in sources if s.kind == "session")
    sub_src = next(s for s in sources if s.kind == "subagent")
    mem_src = next(s for s in sources if s.kind == "memory")

    main_s = parse_claude_session(
        main_src, synthetic_env.cfg.content, synthetic_env.cfg.collection
    )
    assert main_s is not None
    assert main_s.profile == "meredith"
    assert main_s.title == "Database migration audit"
    assert main_s.git_branch == "main"
    assert main_s.turns[1].thinking and "write lock" in main_s.turns[1].thinking
    assert main_s.turns[1].tool_calls[0].tool_name == "Read"
    assert main_s.turns[1].tool_calls[0].status == "ok"

    sub_s = parse_claude_session(
        sub_src, synthetic_env.cfg.content, synthetic_env.cfg.collection
    )
    assert sub_s is not None
    assert sub_s.is_subagent is True
    assert sub_s.parent_session_id == "cc-sess-999"
    assert sub_s.agent_role == "sqlcheck"

    ws = resolve_encoded_dir_workspace(mem_src.encoded_project_dir)
    assert ws == str(synthetic_env.alpha_repo)
    mem = parse_claude_memory(mem_src, ws)
    assert mem is not None
    assert "CONCURRENTLY" in mem.content


def test_agf_enricher_and_graceful_fallback(synthetic_env) -> None:
    idx = collect_agf_index(
        synthetic_env.cfg.agf, synthetic_env.cfg.harnesses.claude_roots
    )
    assert idx.available is True
    assert (
        idx.lookup("codex", "default", "01a17f00-1d96-7792-9c93-32ba197240fd")
        is not None
    )
    assert idx.lookup("claude", "meredith", "cc-sess-999") is not None

    # Graceful fallback when agf binary does not exist
    missing_idx = collect_agf_index(
        AgfConfig(enabled=True, binary="/nonexistent/agf")
    )
    assert missing_idx.available is False
    assert missing_idx.warnings
