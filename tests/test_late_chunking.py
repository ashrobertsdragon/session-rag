"""Tests for late-chunking-style document windowing of chunk embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from session_rag.chunking import get_token_counter
from session_rag.config import AppConfig, load_config
from session_rag.embedding_sync import EmbeddingSyncer
from session_rag.late_chunking import (
    LateChunkItem,
    build_late_window_text,
    late_window_inputs,
)
from session_rag.models import ChunkRecord, SessionRecord
from session_rag.store import ProjectCatalog

SLUG = "eval-late-chunk"


class _RecordingEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(t)), 0.0] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0]

    def health_check(self) -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        pass


class _StubVectorStore:
    def __init__(self) -> None:
        self.upserted: list[str] = []
        self.dim: int | None = None

    def ensure_collection(self, dim: int) -> bool:
        self.dim = dim
        return True

    def upsert_chunks(self, chunks: list[Any], vectors: list[list[float]]) -> int:
        for chunk in chunks:
            cid = chunk["chunk_id"] if isinstance(chunk, dict) else chunk.chunk_id
            self.upserted.append(str(cid))
        return len(chunks)

    def delete_project(self, slug: str) -> int:
        return 0

    def delete_chunk_ids(self, chunk_ids: list[str]) -> int:
        return 0

    def close(self) -> None:
        pass


def _chunk(chunk_id: str, text: str, index: int, uid: str, sid: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        session_uid=uid,
        artifact_uid=None,
        project_slug=SLUG,
        project_root="",
        project_name=SLUG,
        raw_workspace_path=None,
        worktree=None,
        text=text,
        content_hash=f"h-{chunk_id}",
        token_count=len(text.split()),
        char_count=len(text),
        chunk_index=index,
        total_chunks=2,
        record_kind="transcript",
        harness="muse",
        profile="default",
        session_id=sid,
        parent_session_id=None,
        is_subagent=False,
        agent_role=None,
        title="T",
        git_branch=None,
        model=None,
        source_path="eval://late-chunk",
        artifact_name=None,
        turn_start=0,
        turn_end=0,
        timestamp_start=None,
        timestamp_end=None,
        has_thinking=False,
        has_tool_calls=False,
        tool_names=[],
        redaction_count=0,
        collected_at="2026-01-01T00:00:00Z",
    )


def _session(uid: str, sid: str) -> SessionRecord:
    return SessionRecord(
        session_uid=uid,
        harness="muse",
        profile="default",
        session_id=sid,
        record_kind="transcript",
        source_path="eval://late-chunk",
        project_slug=SLUG,
        title="T",
    )


def _seed(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(store_dir=tmp_path / "store")
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(
            _session("muse:default:la", "la"),
            [
                _chunk("la-c0", "quokka widget alpha design", 0, "muse:default:la", "la"),
                _chunk("la-c1", "nebula orbit rollout steps", 1, "muse:default:la", "la"),
            ],
        )
        catalog.upsert_session(
            _session("muse:default:lb", "lb"),
            [_chunk("lb-c0", "solo chunk atlas notes", 0, "muse:default:lb", "lb")],
        )
    return cfg


def test_late_window_format_orders_siblings_and_excludes_target() -> None:
    text = build_late_window_text(
        "target body",
        "generated context",
        ["sibling one", "", "sibling two"],
        512,
        get_token_counter(),
    )
    assert text.startswith("Document context:\nsibling one\n\nsibling two\n\nTarget chunk:\n")
    assert text.endswith("generated context\n\ntarget body")
    assert text.count("target body") == 1


def test_late_window_falls_back_without_siblings_or_budget() -> None:
    assert build_late_window_text("body", "", [], 512, get_token_counter()) == "body"
    assert build_late_window_text("body", "", ["sib"], 0, get_token_counter()) == "body"
    assert build_late_window_text("body", "", ["  "], 512, get_token_counter()) == "body"


def test_late_window_truncates_prefix_to_budget() -> None:
    full = build_late_window_text("body", "", ["alpha beta gamma delta"], 1000, get_token_counter())
    tiny = build_late_window_text("body", "", ["alpha beta gamma delta"], 2, get_token_counter())
    assert "alpha beta gamma delta" in full
    assert "alpha beta gamma delta" not in tiny
    assert tiny.endswith("Target chunk:\nbody")


def test_late_window_inputs_are_deterministic() -> None:
    items = [
        LateChunkItem(("muse:default:la", None), "la-c1", 1, "second"),
        LateChunkItem(("muse:default:la", None), "la-c0", 0, "first"),
    ]
    siblings = {("muse:default:la", None): [("la-c0", 0, "first"), ("la-c1", 1, "second")]}
    first = late_window_inputs(items, siblings, 512, get_token_counter())
    second = late_window_inputs(items, siblings, 512, get_token_counter())
    assert first == second
    assert "first" in first[0] and "second" in first[1]
    assert first[0].count("second") == 1


def test_strategy_changes_fingerprint_but_defaults_are_stable() -> None:
    base = AppConfig(store_dir=Path("/tmp/nowhere"))
    fp_default = base.embeddings.profile_fingerprint()
    base.embeddings.late_context_tokens = 64
    assert base.embeddings.profile_fingerprint() == fp_default
    base.embeddings.chunking_strategy = "late_window"
    fp_window = base.embeddings.profile_fingerprint()
    assert fp_window != fp_default
    base.embeddings.late_context_tokens = 128
    assert base.embeddings.profile_fingerprint() != fp_window


def test_chunking_strategy_config_round_trip_and_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.toml"
    cfg_file.write_text(
        '[embeddings]\nchunking_strategy = "late_window"\nlate_context_tokens = 64\n',
        encoding="utf-8",
    )
    cfg = load_config(config_path=cfg_file, store_dir=tmp_path / "store")
    assert cfg.embeddings.chunking_strategy == "late_window"
    assert cfg.embeddings.late_context_tokens == 64
    for body, match in [
        ('[embeddings]\nchunking_strategy = "jina"\n', "chunking_strategy"),
        ("[embeddings]\nlate_context_tokens = -1\n", "late_context_tokens"),
    ]:
        bad = tmp_path / f"bad-{match}.toml"
        bad.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            load_config(config_path=bad, store_dir=tmp_path / "store")


def test_backfill_embeds_late_windows(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    cfg.embeddings.chunking_strategy = "late_window"
    embedder = _RecordingEmbedder()
    store = _StubVectorStore()
    report = EmbeddingSyncer(cfg, embedder=embedder, vector_store=store).embed_project(
        SLUG, rebuild=True
    )
    assert report.chunks_upserted == 3
    inputs = [text for call in embedder.calls for text in call]
    assert len(inputs) == 3
    by_target = {text.split("Target chunk:\n")[-1]: text for text in inputs}
    assert "quokka widget alpha design" in by_target["nebula orbit rollout steps"]
    assert "nebula orbit rollout steps" in by_target["quokka widget alpha design"]
    assert by_target["solo chunk atlas notes"] == "solo chunk atlas notes"


def test_per_chunk_strategy_embeds_bare_text(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    embedder = _RecordingEmbedder()
    store = _StubVectorStore()
    EmbeddingSyncer(cfg, embedder=embedder, vector_store=store).embed_project(SLUG, rebuild=True)
    inputs = [text for call in embedder.calls for text in call]
    assert "Document context:" not in "\n".join(inputs)
    assert "quokka widget alpha design" in inputs


def test_incremental_path_embeds_late_windows(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    cfg.embeddings.chunking_strategy = "late_window"
    embedder = _RecordingEmbedder()
    store = _StubVectorStore()
    syncer = EmbeddingSyncer(cfg, embedder=embedder, vector_store=store)
    syncer.embed_project(SLUG, rebuild=True)
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(
            _session("muse:default:la", "la"),
            [
                _chunk("la-c0", "quokka widget alpha design", 0, "muse:default:la", "la"),
                _chunk("la-c1", "nebula orbit rollout steps", 1, "muse:default:la", "la"),
                _chunk("la-c2", "atlas followup tasks", 2, "muse:default:la", "la"),
            ],
        )
    embedder.calls.clear()
    report = syncer.embed_project(SLUG)
    assert report.mode == "incremental"
    inputs = [text for call in embedder.calls for text in call]
    assert len(inputs) == 1
    assert inputs[0].endswith("Target chunk:\natlas followup tasks")
    assert "quokka widget alpha design" in inputs[0]
    assert "nebula orbit rollout steps" in inputs[0]
