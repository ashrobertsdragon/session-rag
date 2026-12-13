"""Tests for turn-aware and Markdown-section-aware chunking (~1500-2000 tokens)."""

from __future__ import annotations

from session_rag.chunking import (
    chunk_artifact,
    chunk_session,
    get_token_counter,
)
from session_rag.config import ChunkingConfig, ContentConfig
from session_rag.models import (
    ArtifactRecord,
    SessionRecord,
    ToolCallSummary,
    TurnRecord,
)


def test_session_chunking_packs_turns_within_budget_and_is_deterministic() -> (
    None
):
    turns: list[TurnRecord] = []
    # Build 12 substantive turns (~350 tokens each -> ~4200 tokens -> 3 chunks around ~1500-2000 tokens)
    filler = " ".join(f"tokenword{i}" for i in range(180))
    for i in range(12):
        turns.append(
            TurnRecord(
                turn_index=i,
                role="user" if i % 2 == 0 else "assistant",
                timestamp=f"2026-11-20T10:{i:02d}:00Z",
                model="gpt-5.4" if i % 2 == 1 else None,
                text=f"Turn {i} content: {filler}",
                thinking="Reasoning about module boundaries."
                if i % 2 == 1
                else None,
                tool_calls=(
                    [
                        ToolCallSummary(
                            tool_name="run_command",
                            target="uv run pytest",
                            status="exit:0",
                        )
                    ]
                    if i % 2 == 1
                    else []
                ),
            )
        )

    session = SessionRecord(
        session_uid="codex:default:sess-1",
        harness="codex",
        profile="default",
        session_id="sess-1",
        record_kind="transcript",
        source_path="/tmp/s.jsonl",
        project_slug="acme-alpha-app",
        project_root="/projects/acme/alpha-app",
        project_name="alpha-app",
        git_branch="main",
        title="Long session test",
        turns=turns,
    )

    chunk_cfg = ChunkingConfig(
        target_tokens=1800, max_tokens=2000, min_tokens=200, overlap_tokens=150
    )
    content_cfg = ContentConfig()

    chunks_a = chunk_session(
        session, chunk_cfg, content_cfg, collected_at="2026-11-29T00:00:00Z"
    )
    chunks_b = chunk_session(
        session, chunk_cfg, content_cfg, collected_at="2026-11-29T00:00:00Z"
    )

    assert len(chunks_a) >= 2
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    for c in chunks_a:
        assert (
            c.token_count <= chunk_cfg.max_tokens + 20
        )  # small tolerance for overlap prefix
        assert c.text.startswith("[Project: acme-alpha-app | Harness: codex")
        assert c.turn_start is not None and c.turn_end is not None
        assert c.has_thinking is True
        assert "run_command" in c.tool_names


def test_oversized_single_turn_splits_cleanly() -> None:
    huge_paras = "\n\n".join(
        f"Paragraph {p}: " + " ".join(f"word{w}" for w in range(120))
        for p in range(30)
    )
    session = SessionRecord(
        session_uid="claude:meredith:big-1",
        harness="claude",
        profile="meredith",
        session_id="big-1",
        record_kind="transcript",
        source_path="/tmp/big.jsonl",
        project_slug="acme-alpha-app",
        project_root="/projects/acme/alpha-app",
        project_name="alpha-app",
        turns=[TurnRecord(turn_index=0, role="assistant", text=huge_paras)],
    )
    cfg = ChunkingConfig(
        target_tokens=1600, max_tokens=1900, overlap_tokens=100
    )
    chunks = chunk_session(
        session, cfg, ContentConfig(), counter=get_token_counter()
    )
    assert len(chunks) >= 2
    assert all(c.turn_start == 0 and c.turn_end == 0 for c in chunks)
    assert all(c.token_count <= 2000 for c in chunks)


def test_artifact_markdown_heading_chunking() -> None:
    body = "# Architecture\n\n" + "\n\n".join(
        f"## Section {i}\n\n" + " ".join(f"detail{i}_{j}" for j in range(250))
        for i in range(8)
    )
    art = ArtifactRecord(
        artifact_uid="antigravity:default:artifact:c1:plan.md",
        harness="antigravity",
        profile="default",
        record_kind="artifact",
        source_path="/tmp/plan.md",
        artifact_name="plan.md",
        project_slug="acme-alpha-app",
        project_root="/projects/acme/alpha-app",
        project_name="alpha-app",
        title="Architecture",
        content=body,
    )
    chunks = chunk_artifact(
        art, ChunkingConfig(target_tokens=1500, max_tokens=1800)
    )
    assert len(chunks) >= 2
    assert all("Project: acme-alpha-app" in c.text for c in chunks)
    assert any("Section:" in c.text for c in chunks)
