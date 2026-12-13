"""Tests for dedup and MMR result diversity: shaping, selection math, config."""

from __future__ import annotations

from pathlib import Path

import pytest

from session_rag.config import AppConfig, load_config
from session_rag.models import (
    ChunkRecord,
    SearchFilters,
    SearchHit,
    SessionRecord,
)
from session_rag.retriever import (
    HybridRetriever,
    _deduplicate_hits,
    _mmr_select,
    _normalize_text,
    _word_jaccard,
)
from session_rag.store import ProjectCatalog


def _hit(chunk_id: str, score: float, text: str) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        score=score,
        source="fts",
        project_slug="eval-div",
        harness="muse",
        record_kind="transcript",
        session_uid=None,
        artifact_uid=None,
        session_id=None,
        title=None,
        artifact_name=None,
        git_branch=None,
        model=None,
        turn_start=None,
        turn_end=None,
        timestamp_start=None,
        timestamp_end=None,
        snippet=text,
        text=text,
    )


def test_normalize_text_collapses_case_and_whitespace() -> None:
    assert _normalize_text("  Hello\tWorld\n") == "hello world"


def test_word_jaccard_edge_cases() -> None:
    assert _word_jaccard(frozenset(), frozenset()) == 1.0
    assert _word_jaccard(frozenset({"a"}), frozenset()) == 0.0
    assert _word_jaccard(frozenset({"a", "b"}), frozenset({"a", "b"})) == 1.0
    assert _word_jaccard(
        frozenset({"a", "b"}), frozenset({"b", "c"})
    ) == pytest.approx(1 / 3)


def test_deduplicate_collapses_normalized_copies() -> None:
    hits = [
        _hit("a", 1.0, "Hello   World"),
        _hit("b", 0.9, "hello world"),
        _hit("c", 0.8, "something else entirely"),
    ]
    assert [h.chunk_id for h in _deduplicate_hits(hits)] == ["a", "c"]


def test_mmr_lambda_one_preserves_relevance_order() -> None:
    hits = [
        _hit("mid", 0.5, "alpha beta gamma"),
        _hit("top", 1.0, "alpha beta delta"),
        _hit("low", 0.1, "alpha beta epsilon"),
    ]
    assert [h.chunk_id for h in _mmr_select(hits, 1.0, 3)] == [
        "top",
        "mid",
        "low",
    ]


def test_mmr_preserves_relative_relevance_of_signed_logits() -> None:
    hits = [
        _hit("mid", -6.0, "same words"),
        _hit("top", -1.0, "same words"),
        _hit("low", -9.0, "different ones"),
    ]
    assert [h.chunk_id for h in _mmr_select(hits, 0.9, 3)] == [
        "top",
        "mid",
        "low",
    ]


def test_mmr_promotes_novel_hit_over_near_duplicate() -> None:
    hits = [
        _hit("a", 1.0, "the quokka widget renders tables quickly"),
        _hit("b", 0.9, "the quokka widget renders tables quickly today"),
        _hit("c", 0.8, "zebra xylophone quantum nebula orbit"),
    ]
    assert [h.chunk_id for h in _mmr_select(hits, 0.5, 3)] == ["a", "c", "b"]


def test_mmr_respects_limit_and_trivial_inputs() -> None:
    hits = [_hit("a", 1.0, "one two"), _hit("b", 0.9, "three four")]
    assert _mmr_select(hits, 0.5, 1) == hits[:1]
    assert _mmr_select([], 0.5, 5) == []
    assert [h.chunk_id for h in _mmr_select(hits, 0.0, 5)] == ["a", "b"]


def _seed(
    cfg: AppConfig,
    slug: str,
    items: list[tuple[str, str, str | None, str | None]],
) -> None:
    proj_dir = cfg.project_dir(slug)
    with ProjectCatalog(proj_dir, slug) as catalog:
        for chunk_id, text, ts_start, ts_end in items:
            session = SessionRecord(
                session_uid=f"muse:default:{chunk_id}",
                harness="muse",
                profile="default",
                session_id=chunk_id,
                record_kind="transcript",
                source_path="eval://div",
                project_slug=slug,
            )
            chunk = ChunkRecord(
                chunk_id=chunk_id,
                session_uid=session.session_uid,
                artifact_uid=None,
                project_slug=slug,
                project_root="",
                project_name=slug,
                raw_workspace_path=None,
                worktree=None,
                text=text,
                content_hash=f"h-{chunk_id}",
                token_count=len(text.split()),
                char_count=len(text),
                chunk_index=0,
                total_chunks=1,
                record_kind="transcript",
                harness="muse",
                profile="default",
                session_id=chunk_id,
                parent_session_id=None,
                is_subagent=False,
                agent_role=None,
                title="T",
                git_branch=None,
                model=None,
                source_path="eval://div",
                artifact_name=None,
                turn_start=0,
                turn_end=0,
                timestamp_start=ts_start,
                timestamp_end=ts_end,
                has_thinking=False,
                has_tool_calls=False,
                tool_names=[],
                redaction_count=0,
                collected_at="2026-01-01T00:00:00Z",
            )
            catalog.upsert_session(session, [chunk])


def test_search_deduplicates_identical_chunks_by_default(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    same = "the quokka widget renders tables quickly"
    _seed(
        cfg,
        "eval-div",
        [("dup-a", same, None, None), ("dup-b", same, None, None)],
    )
    hits = HybridRetriever(cfg).search(
        "eval-div", "quokka widget", SearchFilters(), limit=5, mode="fts5"
    )
    assert len(hits) == 1


def test_search_keeps_duplicates_when_disabled(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.retriever.deduplicate = False
    same = "the quokka widget renders tables quickly"
    _seed(
        cfg,
        "eval-div",
        [("dup-a", same, None, None), ("dup-b", same, None, None)],
    )
    hits = HybridRetriever(cfg).search(
        "eval-div", "quokka widget", SearchFilters(), limit=5, mode="fts5"
    )
    assert sorted(h.chunk_id for h in hits) == ["dup-a", "dup-b"]


def test_search_mmr_diversifies_end_to_end(tmp_path: Path) -> None:
    plain = AppConfig(store_dir=tmp_path / "store")
    items = [
        ("mmr-a", "the quokka widget renders tables quickly", None, None),
        ("mmr-b", "the quokka widget renders tables quickly today", None, None),
        (
            "mmr-c",
            "zebra xylophone quantum nebula widget quokka fog harbor lantern meadow pillow river",
            None,
            None,
        ),
    ]
    _seed(plain, "eval-div", items)
    baseline = HybridRetriever(plain).search(
        "eval-div", "quokka widget", SearchFilters(), limit=3, mode="fts5"
    )
    assert [h.chunk_id for h in baseline] == ["mmr-a", "mmr-b", "mmr-c"]
    plain.retriever.mmr_lambda = 0.5
    diversified = HybridRetriever(plain).search(
        "eval-div", "quokka widget", SearchFilters(), limit=3, mode="fts5"
    )
    assert [h.chunk_id for h in diversified] == ["mmr-a", "mmr-c", "mmr-b"]


def test_temporal_order_skips_mmr(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.retriever.mmr_lambda = 0.0
    _seed(
        cfg,
        "eval-div",
        [
            ("t-old", "quokka widget alpha", "2026-01-01T00:00:00Z", None),
            ("t-new", "quokka widget beta", "2026-06-01T00:00:00Z", None),
        ],
    )
    hits = HybridRetriever(cfg).search(
        "eval-div",
        "quokka widget",
        SearchFilters(order="newest"),
        limit=5,
        mode="fts5",
    )
    assert [h.chunk_id for h in hits] == ["t-new", "t-old"]


def test_config_parses_diversity_keys(tmp_path: Path) -> None:
    cfg_file = tmp_path / "div.toml"
    cfg_file.write_text(
        "[retriever]\ndeduplicate = false\nmmr_lambda = 0.3\n", encoding="utf-8"
    )
    cfg = load_config(config_path=cfg_file, store_dir=tmp_path / "store")
    assert cfg.retriever.deduplicate is False
    assert cfg.retriever.mmr_lambda == pytest.approx(0.3)


def test_config_rejects_mmr_lambda_out_of_range(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[retriever]\nmmr_lambda = 1.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mmr_lambda"):
        load_config(config_path=bad, store_dir=tmp_path / "s1")
