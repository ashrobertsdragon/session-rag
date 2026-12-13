"""Tests for frozen retrieval evaluation: metrics, eval-set loading, and fts5 baseline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from session_rag.cli import main as cli_main
from session_rag.config import AppConfig
from session_rag.eval import (
    EvalQuery,
    EvalReport,
    EvalSet,
    build_eval_catalog,
    dcg_at_k,
    evidence_set_recall,
    load_eval_set,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    run_eval,
)
from session_rag.models import SearchFilters
from session_rag.retriever import HybridRetriever
from session_rag.store import ProjectCatalog


def test_recall_at_k_counts_relevant_in_top_k() -> None:
    ranked = ["a", "x", "b"]
    relevant = {"a": 1, "b": 1, "c": 1}
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, relevant, 10) == pytest.approx(2 / 3)


def test_recall_at_k_edge_cases() -> None:
    assert recall_at_k(["a"], {}, 5) == 0.0
    assert recall_at_k(["a"], {"a": 1}, 0) == 0.0
    assert recall_at_k([], {"a": 1}, 5) == 0.0


def test_reciprocal_rank_uses_first_relevant_position() -> None:
    assert reciprocal_rank(["x", "y", "a"], {"a": 1}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b"], {"a": 1, "b": 1}) == pytest.approx(1.0)
    assert reciprocal_rank(["x", "y"], {"a": 1}) == 0.0
    assert reciprocal_rank(["a"], {}) == 0.0


def test_dcg_applies_log2_discount() -> None:

    expected = 3 / math.log2(2) + 1 / math.log2(3)
    assert dcg_at_k(["a", "b"], {"a": 3, "b": 1}, 2) == pytest.approx(expected)
    assert dcg_at_k(["a", "b"], {"a": 3, "b": 1}, 0) == 0.0

    assert dcg_at_k(["zzz"], {"a": 3}, 5) == 0.0


def test_ndcg_is_one_for_ideal_ranking() -> None:
    grades = {"a": 3, "b": 1}
    assert ndcg_at_k(["a", "b"], grades, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "b", "zzz"], grades, 5) == pytest.approx(1.0)


def test_ndcg_penalizes_swapped_grades() -> None:
    grades = {"a": 3, "b": 1}
    dcg = 1 / math.log2(2) + 3 / math.log2(3)
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(["b", "a"], grades, 2) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["b", "a"], grades, 2) < 1.0


def test_ndcg_with_no_relevant_is_zero() -> None:
    assert ndcg_at_k(["a"], {}, 5) == 0.0
    assert ndcg_at_k([], {"a": 1}, 5) == 0.0


def test_evidence_set_recall_requires_all_relevant() -> None:
    relevant = {"a": 1, "b": 1}
    assert evidence_set_recall(["a", "b"], relevant, 2) == 1.0
    assert evidence_set_recall(["a", "x"], relevant, 2) == 0.0
    assert evidence_set_recall(["a"], relevant, 5) == 0.0
    assert evidence_set_recall(["a"], {}, 5) == 0.0


def test_eval_query_from_dict_validates_grades() -> None:
    q = EvalQuery.from_dict(
        {"query_id": "q1", "query": "hi", "relevant": {"c1": 2}}
    )
    assert q.relevant == {"c1": 2}
    assert q.filters is None
    with pytest.raises(ValueError, match="must be a"):
        EvalQuery.from_dict(
            {"query_id": "q1", "query": "hi", "relevant": ["c1"]}
        )
    with pytest.raises(ValueError, match="non-negative"):
        EvalQuery.from_dict(
            {"query_id": "q1", "query": "hi", "relevant": {"c1": -1}}
        )


def test_eval_query_from_dict_parses_filters() -> None:
    expected = {
        "harnesses": ["muse"],
        "record_kinds": ["artifact"],
        "since": "2026-11-20",
        "until": "2026-11-30",
        "order": "oldest",
        "include_global": True,
        "include_subagents": True,
        "branches": ["feature"],
        "models": ["muse-pro"],
        "profiles": ["default"],
        "agent_roles": ["reviewer"],
        "roles": ["assistant"],
        "tools": ["run_command"],
        "has_tools": False,
        "exclude_sessions": ["skipped"],
    }
    q = EvalQuery.from_dict(
        {
            "query_id": "q1",
            "query": "hi",
            "relevant": {"c1": 1},
            "filters": expected,
            "mode": "fts5",
        }
    )
    assert q.filters == SearchFilters(**expected)
    assert q.mode == "fts5"


def test_load_eval_set_bundled_and_missing() -> None:
    eval_set = load_eval_set("history_retrieval_v1")
    assert eval_set.name == "history_retrieval_v1"
    assert len(eval_set.queries) == 11
    assert sum(len(s.get("passages", [])) for s in eval_set.sessions) == 8
    assert sum(len(a.get("passages", [])) for a in eval_set.artifacts) == 2
    with pytest.raises(FileNotFoundError, match="Unknown eval set"):
        load_eval_set("no_such_eval_set")


def test_load_eval_set_from_path(tmp_path) -> None:
    payload = {
        "version": 1,
        "project_slug": "eval-x",
        "sessions": [],
        "artifacts": [],
        "queries": [{"query_id": "q", "query": "q", "relevant": {}}],
    }
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    eval_set = load_eval_set(str(path))
    assert eval_set.name == "custom"
    assert len(eval_set.queries) == 1


def test_cli_topic_eval_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    eval_path = tmp_path / "topic.json"
    eval_path.write_text(
        json.dumps(
            {
                "level": "topic",
                "project_slug": "eval-topic-workstream",
                "sessions": [
                    {
                        "session_uid": f"muse:default:eval-topic-{i}",
                        "title": "Cache tuning",
                        "git_branch": "cache-tuning",
                        "model": "muse-pro",
                        "passages": [
                            {
                                "chunk_id": f"chunk-{i}",
                                "text": "Tune the cache limit.",
                            }
                        ],
                    }
                    for i in range(2)
                ],
                "queries": [
                    {
                        "query_id": "topic",
                        "query": "cache tuning",
                        "relevant": {"topic:cache-tuning": 2},
                        "filters": {
                            "branches": ["cache-tuning"],
                            "models": ["muse-pro"],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "eval",
                "--eval-set",
                str(eval_path),
                "--level",
                "topic",
                "--mode",
                "fts5",
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["queries"][0]["retrieved"] == ["topic:cache-tuning"]
    assert report["mean_mrr"] == 1.0

    cfg = AppConfig(store_dir=tmp_path / "store")
    corpus = load_eval_set(str(eval_path))
    build_eval_catalog(corpus, cfg)
    args = [
        "--store-dir",
        str(cfg.store_dir),
        "query",
        "cache tuning",
        "--project",
        corpus.project_slug,
        "--level",
        "topic",
        "--mode",
        "fts5",
        "--presentation",
        "compact",
    ]
    assert cli_main(args) == 0
    markdown = capsys.readouterr().out
    assert "## 1. Workstream: cache-tuning" in markdown
    assert "[/]" not in markdown
    assert "[Evidence `chunk-0`](session-rag://" in markdown
    assert "Tune the cache limit" not in markdown


def _run_baseline(tmp_path, mode: str = "fts5") -> tuple[EvalSet, EvalReport]:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("history_retrieval_v1")
    build_eval_catalog(eval_set, cfg)
    retriever = HybridRetriever(cfg)

    def retrieve(
        query: str, filters: SearchFilters, limit: int, m: str | None
    ) -> list[str]:
        return [
            h.chunk_id
            for h in retriever.search(
                eval_set.project_slug, query, filters, limit=limit, mode=m
            )
        ]

    return eval_set, run_eval(
        retrieve, eval_set, k_values=(5, 10), limit=10, default_mode=mode
    )


def test_build_eval_catalog_indexes_frozen_chunks(tmp_path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("history_retrieval_v1")
    proj_dir = build_eval_catalog(eval_set, cfg)
    with ProjectCatalog(proj_dir, eval_set.project_slug) as catalog:
        stats = catalog.stats()
    assert stats["chunk_count"] == 10


def test_fts5_baseline_meets_thresholds(tmp_path) -> None:
    _, report = _run_baseline(tmp_path)
    assert report.judged_queries == 10
    assert len(report.results) == 11

    assert report.mean_mrr >= 0.99
    assert report.mean_recall[5] >= 0.90
    assert report.mean_ndcg[5] >= 0.90
    assert report.mean_evidence_set[5] >= 0.85


def test_unanswerable_probe_excluded_from_means(tmp_path) -> None:
    _, report = _run_baseline(tmp_path)
    probe = next(r for r in report.results if r.query_id == "q-unanswerable")
    assert probe.has_relevant is False
    assert probe.ranked_ids == []
    assert probe.recall == {}
    assert report.judged_queries == len(report.results) - 1


def test_eval_is_deterministic(tmp_path) -> None:
    _, first = _run_baseline(tmp_path / "a")
    _, second = _run_baseline(tmp_path / "b")
    for r1, r2 in zip(first.results, second.results, strict=True):
        assert r1.ranked_ids == r2.ranked_ids
        assert r1.recall == r2.recall
        assert r1.ndcg == r2.ndcg
    assert first.mean_recall == second.mean_recall
    assert first.mean_ndcg == second.mean_ndcg
    assert first.mean_mrr == second.mean_mrr


def test_eval_report_serializes(tmp_path) -> None:
    _, report = _run_baseline(tmp_path)
    payload = report.to_dict()
    assert payload["eval_set"] == "history_retrieval_v1"
    assert payload["judged_queries"] == 10
    assert payload["total_queries"] == 11
    assert set(payload["mean_recall"]) == {"5", "10"}

    assert json.loads(json.dumps(payload))["mean_mrr"] == payload["mean_mrr"]
