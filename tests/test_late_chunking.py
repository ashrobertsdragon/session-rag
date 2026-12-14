"""Tests for late-chunking-style document windowing of chunk embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from session_rag.chunking import get_token_counter
from session_rag.config import AppConfig, load_config
from session_rag.embedding_sync import EmbeddingSyncer, watermark_seq_key
from session_rag.embeddings.base import prepare_text_for_embedding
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
        self.deleted: list[str] = []
        self.dim: int | None = None
        self.fail_deletes = False

    def ensure_collection(self, dim: int) -> bool:
        self.dim = dim
        return True

    def upsert_chunks(
        self, chunks: list[Any], vectors: list[list[float]]
    ) -> int:
        for chunk in chunks:
            cid = (
                chunk["chunk_id"] if isinstance(chunk, dict) else chunk.chunk_id
            )
            self.upserted.append(str(cid))
        return len(chunks)

    def delete_project(self, slug: str) -> int:
        return 0

    def delete_chunk_ids(self, chunk_ids: list[str]) -> int:
        if self.fail_deletes:
            raise RuntimeError("vector delete failed")
        self.deleted.extend(chunk_ids)
        return len(chunk_ids)

    def close(self) -> None:
        pass


def _chunk(
    chunk_id: str, text: str, index: int, uid: str, sid: str
) -> ChunkRecord:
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
                _chunk(
                    "la-c0",
                    "quokka widget alpha design",
                    0,
                    "muse:default:la",
                    "la",
                ),
                _chunk(
                    "la-c1",
                    "nebula orbit rollout steps",
                    1,
                    "muse:default:la",
                    "la",
                ),
            ],
        )
        catalog.upsert_session(
            _session("muse:default:lb", "lb"),
            [
                _chunk(
                    "lb-c0",
                    "solo chunk atlas notes",
                    0,
                    "muse:default:lb",
                    "lb",
                )
            ],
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
    assert text.startswith(
        "Document context:\nsibling one\n\nsibling two\n\nTarget chunk:\n"
    )
    assert text.endswith("generated context\n\ntarget body")
    assert text.count("target body") == 1


def test_late_window_falls_back_without_siblings_or_budget() -> None:
    assert (
        build_late_window_text("body", "", [], 512, get_token_counter())
        == "body"
    )
    assert (
        build_late_window_text("body", "", ["sib"], 0, get_token_counter())
        == "body"
    )
    assert (
        build_late_window_text("body", "", ["  "], 512, get_token_counter())
        == "body"
    )


def test_late_window_truncates_prefix_to_budget() -> None:
    full = build_late_window_text(
        "body", "", ["alpha beta gamma delta"], 1000, get_token_counter()
    )
    tiny = build_late_window_text(
        "body", "", ["alpha beta gamma delta"], 2, get_token_counter()
    )
    assert "alpha beta gamma delta" in full
    assert "alpha beta gamma delta" not in tiny
    assert tiny.endswith("Target chunk:\nbody")


def test_late_window_inputs_are_deterministic() -> None:
    items = [
        LateChunkItem(("muse:default:la", None), "la-c1", 1, "second"),
        LateChunkItem(("muse:default:la", None), "la-c0", 0, "first"),
    ]
    siblings = {
        ("muse:default:la", None): [
            ("la-c0", 0, "first"),
            ("la-c1", 1, "second"),
        ]
    }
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
    fp_larger_window = base.embeddings.profile_fingerprint()
    base.embeddings.max_input_tokens = 256
    assert base.embeddings.profile_fingerprint() != fp_larger_window
    base.embeddings.chunking_strategy = "per_chunk"
    assert base.embeddings.profile_fingerprint() == fp_default


def test_chunking_strategy_config_round_trip_and_validation(
    tmp_path: Path,
) -> None:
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
    report = EmbeddingSyncer(
        cfg, embedder=embedder, vector_store=store
    ).embed_project(SLUG, rebuild=True)
    assert report.chunks_upserted == 3
    inputs = [text for call in embedder.calls for text in call]
    assert len(inputs) == 3
    by_target = {text.split("Target chunk:\n")[-1]: text for text in inputs}
    assert (
        "quokka widget alpha design" in by_target["nebula orbit rollout steps"]
    )
    assert (
        "nebula orbit rollout steps" in by_target["quokka widget alpha design"]
    )
    assert by_target["solo chunk atlas notes"] == "solo chunk atlas notes"


def test_backfill_reserves_model_input_tokens_for_target(
    tmp_path: Path,
) -> None:
    cfg = _seed(tmp_path)
    cfg.embeddings.chunking_strategy = "late_window"
    cfg.embeddings.max_input_tokens = 24
    cfg.embeddings.late_context_tokens = 100
    cfg.embeddings.document_prefix = "Embed this document: "
    target = "target token must remain in the input UNTIL HERE"
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(
            _session("muse:default:la", "la"),
            [
                _chunk("la-c0", "sibling " * 100, 0, "muse:default:la", "la"),
                _chunk("la-c1", target, 1, "muse:default:la", "la"),
            ],
        )

    embedder = _RecordingEmbedder()
    EmbeddingSyncer(
        cfg, embedder=embedder, vector_store=_StubVectorStore()
    ).embed_project(SLUG)
    text = next(
        text
        for batch in embedder.calls
        for text in batch
        if text.endswith(target)
    )
    assert text.startswith("Document context:\nsibling")
    assert (
        get_token_counter().count(cfg.embeddings.document_prefix + text) <= 24
    )


@pytest.mark.parametrize("has_siblings", [False, True])
def test_generated_context_cannot_displace_target_in_provider_input(
    tmp_path: Path, has_siblings: bool
) -> None:
    cfg = _seed(tmp_path)
    cfg.embeddings.chunking_strategy = "late_window"
    cfg.embeddings.max_input_tokens = 24
    cfg.embeddings.document_prefix = "Embed this document: "
    uid = "muse:default:la"
    target = _chunk("la-c0", "retain the END OF THE TARGET", 0, uid, "la")
    target.context_text = "generated context " * 100
    target.context_version = "fake-v1"
    chunks = [target]
    if has_siblings:
        chunks.append(_chunk("la-c1", "sibling context " * 100, 1, uid, "la"))
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(_session(uid, "la"), chunks)

    embedder = _RecordingEmbedder()
    EmbeddingSyncer(
        cfg, embedder=embedder, vector_store=_StubVectorStore()
    ).embed_project(SLUG)
    text = next(
        text
        for batch in embedder.calls
        for text in batch
        if text.endswith(target.text)
    )
    prepared, truncated = prepare_text_for_embedding(
        text, cfg.embeddings.document_prefix, cfg.embeddings.max_input_tokens
    )
    assert not truncated
    assert prepared.endswith(target.text)
    assert prepared.startswith(
        cfg.embeddings.document_prefix + "generated context"
    )


def test_per_chunk_strategy_embeds_bare_text(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    embedder = _RecordingEmbedder()
    store = _StubVectorStore()
    EmbeddingSyncer(cfg, embedder=embedder, vector_store=store).embed_project(
        SLUG, rebuild=True
    )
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
                _chunk(
                    "la-c0",
                    "quokka widget alpha design",
                    0,
                    "muse:default:la",
                    "la",
                ),
                _chunk(
                    "la-c1",
                    "nebula orbit rollout steps",
                    1,
                    "muse:default:la",
                    "la",
                ),
                _chunk(
                    "la-c2", "atlas followup tasks", 2, "muse:default:la", "la"
                ),
            ],
        )
    embedder.calls.clear()
    report = syncer.embed_project(SLUG)
    assert report.mode == "incremental"
    inputs = [text for call in embedder.calls for text in call]
    assert len(inputs) == 3
    by_target = {text.split("Target chunk:\n")[-1]: text for text in inputs}
    new = by_target["atlas followup tasks"]
    assert "quokka widget alpha design" in new
    assert "nebula orbit rollout steps" in new
    assert "atlas followup tasks" in by_target["quokka widget alpha design"]
    assert "atlas followup tasks" in by_target["nebula orbit rollout steps"]


@pytest.mark.parametrize("legacy_delete", [False, True])
def test_late_window_delete_reembeds_survivors_and_retries_failed_vector_operations(
    tmp_path: Path, legacy_delete: bool
) -> None:
    cfg = _seed(tmp_path)
    cfg.embeddings.chunking_strategy = "late_window"
    cfg.embeddings.batch_size = 1
    embedder = _RecordingEmbedder()
    store = _StubVectorStore()
    syncer = EmbeddingSyncer(cfg, embedder=embedder, vector_store=store)
    prior = syncer.embed_project(SLUG)
    seq_key = watermark_seq_key(prior.profile_fingerprint, cfg)
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(
            _session("muse:default:la", "la"),
            [
                _chunk(
                    "la-c0",
                    "quokka widget alpha design",
                    0,
                    "muse:default:la",
                    "la",
                )
            ],
        )
        latest = catalog.latest_changelog_seq()
        deletes = [
            entry
            for entry in catalog.get_changes(prior.new_seq)
            if entry.op == "delete"
        ]
        assert [entry.session_uid for entry in deletes] == ["muse:default:la"]
        if legacy_delete:
            catalog.con.execute(
                "UPDATE chunk_changelog SET session_uid = NULL WHERE seq = ?",
                (deletes[0].seq,),
            )
            catalog.con.commit()

    after_delete = ["quokka widget alpha design"]
    if legacy_delete:
        after_delete.append("solo chunk atlas notes")
    dry = syncer.embed_project(SLUG, dry_run=True)
    assert dry.chunks_upserted == len(after_delete)
    assert dry.chunks_deleted == 1
    assert dry.new_seq == latest

    embedder.calls.clear()
    store.fail_deletes = True
    with pytest.raises(RuntimeError, match="vector delete failed"):
        syncer.embed_project(SLUG)
    assert sorted(text for batch in embedder.calls for text in batch) == sorted(
        after_delete
    )
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        assert catalog.get_meta(seq_key) == str(prior.new_seq)

    embedder.calls.clear()
    store.fail_deletes = False
    report = syncer.embed_project(SLUG)
    assert sorted(text for batch in embedder.calls for text in batch) == sorted(
        after_delete
    )
    assert report.chunks_upserted == len(after_delete)
    assert report.chunks_deleted == 1
    assert store.deleted == ["la-c1"]
    assert report.new_seq == latest
    assert syncer.embed_project(SLUG).mode == "noop"
