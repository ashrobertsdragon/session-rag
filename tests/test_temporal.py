"""Tests for temporal filtering: until bounds, ranges, overlap, and ordering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from session_rag.config import AppConfig
from session_rag.eval import build_eval_catalog, load_eval_set
from session_rag.models import SearchFilters
from session_rag.rerank import RerankHit
from session_rag.retriever import HybridRetriever
from session_rag.vector_store import build_qdrant_filter


def _eval_cfg(tmp_path: Path) -> tuple[AppConfig, str]:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("history_retrieval_v1")
    build_eval_catalog(eval_set, cfg)
    return cfg, eval_set.project_slug


def test_until_excludes_chunks_after_bound(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    hits = HybridRetriever(cfg).search(
        slug,
        "JWKS",
        SearchFilters(until="2026-11-21T13:50:30Z"),
        limit=5,
        mode="fts5",
    )

    assert [h.chunk_id for h in hits] == ["eval-b1"]


def test_bounded_range_selects_window(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    hits = HybridRetriever(cfg).search(
        slug,
        "cache",
        SearchFilters(
            since="2026-11-19T00:00:00Z", until="2026-11-20T10:00:10Z"
        ),
        limit=10,
        mode="fts5",
    )

    assert [h.chunk_id for h in hits] == ["eval-c1"]


def test_since_only_unchanged(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    hits = HybridRetriever(cfg).search(
        slug,
        "cache",
        SearchFilters(since="2026-11-20T00:00:00Z"),
        limit=10,
        mode="fts5",
    )
    assert sorted(h.chunk_id for h in hits) == ["eval-c1", "eval-c2"]


def _write_span_set(tmp_path: Path) -> str:
    payload = {
        "version": 1,
        "project_slug": "eval-span",
        "sessions": [
            {
                "session_uid": "muse:default:eval-span",
                "harness": "muse",
                "session_id": "eval-span",
                "title": "Spanning session",
                "passages": [
                    {
                        "chunk_id": "span-wide",
                        "text": "The zephyr migration ran across the whole week without downtime.",
                        "timestamp_start": "2026-11-19T00:00:00Z",
                        "timestamp_end": "2026-11-22T00:00:00Z",
                    },
                    {
                        "chunk_id": "span-undated",
                        "text": "Undated note about the zephyr migration rollback plan.",
                    },
                ],
            }
        ],
        "artifacts": [],
        "queries": [],
    }
    path = tmp_path / "span.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_spanning_chunk_overlaps_interior_window(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set(_write_span_set(tmp_path))
    build_eval_catalog(eval_set, cfg)
    hits = HybridRetriever(cfg).search(
        eval_set.project_slug,
        "zephyr",
        SearchFilters(
            since="2026-11-20T00:00:00Z", until="2026-11-20T12:00:00Z"
        ),
        limit=5,
        mode="fts5",
    )

    assert [h.chunk_id for h in hits] == ["span-wide"]


def test_newest_and_oldest_ordering(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    retriever = HybridRetriever(cfg)
    newest = retriever.search(
        slug, "JWKS", SearchFilters(order="newest"), limit=5, mode="fts5"
    )
    assert [h.chunk_id for h in newest] == ["eval-d1", "eval-b2", "eval-b1"]
    oldest = retriever.search(
        slug, "JWKS", SearchFilters(order="oldest"), limit=5, mode="fts5"
    )
    assert [h.chunk_id for h in oldest] == ["eval-b1", "eval-b2", "eval-d1"]


def test_temporal_order_applies_in_hybrid_mode(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    hits = HybridRetriever(cfg).search(
        slug, "JWKS", SearchFilters(order="newest"), limit=5, mode="hybrid"
    )
    assert [h.chunk_id for h in hits] == ["eval-d1", "eval-b2", "eval-b1"]


def test_temporal_order_limits_after_ordering(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    hits = HybridRetriever(cfg).search(
        slug, "JWKS", SearchFilters(order="newest"), limit=2, mode="fts5"
    )
    assert [h.chunk_id for h in hits] == ["eval-d1", "eval-b2"]


def test_undated_chunks_sink_last(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set(_write_span_set(tmp_path))
    build_eval_catalog(eval_set, cfg)
    hits = HybridRetriever(cfg).search(
        eval_set.project_slug,
        "zephyr",
        SearchFilters(order="newest"),
        limit=5,
        mode="fts5",
    )
    assert [h.chunk_id for h in hits] == ["span-wide", "span-undated"]
    hits = HybridRetriever(cfg).search(
        eval_set.project_slug,
        "zephyr",
        SearchFilters(order="oldest"),
        limit=5,
        mode="fts5",
    )
    assert [h.chunk_id for h in hits] == ["span-wide", "span-undated"]


def test_invalid_order_raises(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    with pytest.raises(ValueError, match="Invalid temporal order"):
        HybridRetriever(cfg).search(
            slug, "JWKS", SearchFilters(order="sideways"), limit=5
        )


class _ReverseReranker:
    def rerank(self, query: str, documents: list[str]) -> list[RerankHit]:
        return [
            RerankHit(index=i, score=float(i + 1))
            for i in range(len(documents))
        ]

    def close(self) -> None: ...

    def __enter__(self) -> _ReverseReranker:
        return self

    def __exit__(self, *args: Any) -> None: ...


def test_temporal_order_skips_rerank(tmp_path: Path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    hits = HybridRetriever(cfg, reranker=_ReverseReranker()).search(
        slug, "JWKS", SearchFilters(order="newest"), limit=5, mode="fts5"
    )
    assert [h.chunk_id for h in hits] == ["eval-d1", "eval-b2", "eval-b1"]
    assert all("+rerank" not in h.source for h in hits)


def test_qdrant_filter_includes_until_range() -> None:
    filt = build_qdrant_filter(
        "demo",
        SearchFilters(
            since="2026-11-01T00:00:00Z", until="2026-11-30T00:00:00Z"
        ),
    )
    ranges = [c for c in filt["must"] if "should" in c]
    assert {
        "key": "timestamp_start",
        "range": {"lte": "2026-11-30T00:00:00Z"},
    } in ranges[1]["should"]
    assert {
        "key": "timestamp_end",
        "range": {"lte": "2026-11-30T00:00:00Z"},
    } in ranges[1]["should"]


def test_qdrant_datetime_bounds_normalize_offset_and_end_of_day() -> None:
    filt = build_qdrant_filter(
        "demo",
        SearchFilters(since="2026-11-20T01:00:00+01:00", until="2026-11-20"),
    )
    lower, upper = [
        condition["should"]
        for condition in filt["must"]
        if "should" in condition
    ]
    assert all(
        condition["range"] == {"gte": "2026-11-20T00:00:00Z"}
        for condition in lower
    )
    assert all(
        condition["range"] == {"lte": "2026-11-20T23:59:59.999999Z"}
        for condition in upper
    )


@pytest.mark.parametrize("level", ["chunk", "passage"])
def test_search_compares_legacy_timestamps_by_utc_instant(
    tmp_path: Path, level: str
) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    path = Path(_write_span_set(tmp_path))
    data = json.loads(path.read_text())
    passages = data["sessions"][0]["passages"]
    passages[0]["timestamp_end"] = "2026-11-21 01:59:59.999999+02:00"
    passages.extend(
        [
            {
                "chunk_id": "early-end",
                "text": "Inspect zephyr logs for stale workers.",
                "timestamp_start": "2026-11-20T23:00:00Z",
                "timestamp_end": "2026-11-20T23:30:00Z",
            },
            {
                "chunk_id": "next-utc",
                "text": "Check zephyr job status.",
                "timestamp_start": "2026-11-20 20:00:00-05:00",
            },
        ]
    )
    path.write_text(json.dumps(data))
    eval_set = load_eval_set(str(path))
    build_eval_catalog(eval_set, cfg)
    retriever = HybridRetriever(cfg)

    def search(filters: SearchFilters) -> list[str]:
        hits = retriever.search(
            eval_set.project_slug, "zephyr", filters, mode="fts5", level=level
        )
        return [hit.chunk_id for hit in hits]

    assert search(SearchFilters(order="newest")) == [
        "next-utc",
        "span-wide",
        "early-end",
        "span-undated",
    ]
    assert search(SearchFilters(order="oldest")) == [
        "span-wide",
        "early-end",
        "next-utc",
        "span-undated",
    ]
    assert search(
        SearchFilters(
            since="2026-11-20T01:00:00+01:00",
            until="2026-11-20",
            order="newest",
        )
    ) == ["span-wide", "early-end"]
    assert search(
        SearchFilters(since="2026-11-20T23:59:59.999999Z", until="2026-11-20")
    ) == ["span-wide"]


def test_external_payload_includes_until(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    cfg, slug = _eval_cfg(tmp_path)
    cfg.retriever.external_command = "external-search --flag"
    seen: dict[str, Any] = {}

    class _Proc:
        returncode = 0
        stdout = json.dumps([{"chunk_id": "eval-b1", "score": 0.9}])
        stderr = ""

    def fake_run(cmd, **kwargs) -> Any:
        seen["cmd"] = cmd
        seen["payload"] = json.loads(kwargs["input"])
        return _Proc()

    monkeypatch.setattr(subprocess, "run", fake_run)
    retriever = HybridRetriever(cfg)
    pairs = retriever._query_external(
        slug, "JWKS", SearchFilters(until="2026-11-30T00:00:00Z"), limit=8
    )
    assert pairs == [("eval-b1", 0.9)]
    assert seen["cmd"] == ["external-search", "--flag"]
    assert seen["payload"]["filters"]["until"] == "2026-11-30T00:00:00Z"
