"""Tests for cross-encoder reranking: wire clients, config, retriever wiring, eval delta."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from session_rag.config import AppConfig, RerankConfig, load_config
from session_rag.eval import build_eval_catalog, load_eval_set, run_eval
from session_rag.models import SearchFilters
from session_rag.rerank import (
    CohereCompatibleReranker,
    LlamaCppReranker,
    RerankConfigError,
    RerankConnectionError,
    RerankError,
    RerankHit,
    create_reranker,
)
from session_rag.retriever import HybridRetriever


def _transport(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def test_llama_cpp_sends_documents_format_and_parses_results() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["payload"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "model": "Qwen3-Reranker-0.6B",
                "object": "list",
                "results": [
                    {"index": 1, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.12},
                ],
            },
        )

    rr = LlamaCppReranker(RerankConfig(), transport=_transport(handler))
    hits = rr.rerank("q", ["doc-a", "doc-b"])
    assert seen["path"] == "/v1/rerank"
    assert seen["payload"]["query"] == "q"
    assert seen["payload"]["documents"] == ["doc-a", "doc-b"]
    assert "model" not in seen["payload"]
    assert [(h.index, h.score) for h in hits] == [(1, 0.91), (0, 0.12)]
    rr.close()


def test_llama_cpp_parses_tei_bare_list_and_sorts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=[{"index": 0, "score": 0.2}, {"index": 2, "score": 0.9}]
        )

    rr = LlamaCppReranker(
        RerankConfig(model="bge-reranker-v2-m3"), transport=_transport(handler)
    )
    hits = rr.rerank("q", ["a", "b", "c"])
    assert [(h.index, h.score) for h in hits] == [(2, 0.9), (0, 0.2)]
    rr.close()


def test_llama_cpp_empty_documents_short_circuits() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no HTTP request expected")

    rr = LlamaCppReranker(RerankConfig(), transport=_transport(handler))
    assert rr.rerank("q", []) == []
    rr.close()


def test_cohere_sends_model_query_documents_with_auth() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("Authorization")
        seen["payload"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={"results": [{"index": 0, "relevance_score": 0.5}], "id": "x"},
        )

    cfg = RerankConfig(
        provider="cohere_compatible", model="rerank-v3.5", api_key="sk-test"
    )
    rr = CohereCompatibleReranker(cfg, transport=_transport(handler))
    hits = rr.rerank("q", ["doc"])
    assert seen["path"] == "/v2/rerank"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["payload"] == {
        "model": "rerank-v3.5",
        "query": "q",
        "documents": ["doc"],
    }
    assert hits == [RerankHit(index=0, score=0.5)]
    rr.close()


def test_cohere_requires_model_and_remote_key() -> None:
    with pytest.raises(RerankConfigError, match="model is required"):
        CohereCompatibleReranker(RerankConfig(provider="cohere_compatible"))
    with pytest.raises(RerankConfigError, match="API key required"):
        CohereCompatibleReranker(
            RerankConfig(
                provider="cohere_compatible",
                model="m",
                api_key_env="NO_SUCH_KEY_XYZ",
            )
        )

    rr = CohereCompatibleReranker(
        RerankConfig(
            provider="cohere_compatible",
            model="m",
            base_url="http://127.0.0.1:8099",
            api_key_env="NO_SUCH_KEY_XYZ",
        ),
        transport=_transport(
            lambda req: httpx.Response(200, json={"results": []})
        ),
    )
    assert rr.rerank("q", ["d"]) == []
    rr.close()


def test_auth_rejection_raises_config_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"message": "bad key"})

    rr = CohereCompatibleReranker(
        RerankConfig(provider="cohere_compatible", model="m", api_key="bad"),
        transport=_transport(handler),
    )
    with pytest.raises(RerankConfigError, match="rejected credentials"):
        rr.rerank("q", ["d"])
    rr.close()


def test_retry_on_503_then_success() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"message": "busy"})
        return httpx.Response(
            200, json={"results": [{"index": 0, "relevance_score": 1.0}]}
        )

    rr = LlamaCppReranker(
        RerankConfig(max_retries=1), transport=_transport(handler)
    )
    assert rr.rerank("q", ["d"]) == [RerankHit(index=0, score=1.0)]
    assert calls["n"] == 2
    rr.close()


def test_connection_and_timeout_retries_share_budget(monkeypatch) -> None:
    monkeypatch.setattr("session_rag.rerank.time.sleep", lambda _delay: None)
    events = iter((httpx.ConnectError("connect"), httpx.ReadTimeout("timeout")))

    def handler(request: httpx.Request) -> httpx.Response:
        failure = next(events, None)
        if failure:
            raise failure
        return httpx.Response(
            200, json={"results": [{"index": 0, "score": -2.0}]}
        )

    with LlamaCppReranker(
        RerankConfig(max_retries=2), transport=_transport(handler)
    ) as rr:
        assert rr.rerank("q", ["d"]) == [RerankHit(index=0, score=-2.0)]


def test_persistent_500_raises_rerank_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    rr = LlamaCppReranker(
        RerankConfig(max_retries=0), transport=_transport(handler)
    )
    with pytest.raises(RerankError, match="HTTP 500"):
        rr.rerank("q", ["d"])
    rr.close()


def test_invalid_json_raises_connection_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json{{{")

    rr = LlamaCppReranker(RerankConfig(), transport=_transport(handler))
    with pytest.raises(RerankConnectionError, match="invalid JSON"):
        rr.rerank("q", ["d"])
    rr.close()


def test_create_reranker_respects_enabled_and_provider() -> None:
    assert create_reranker(AppConfig(store_dir="/tmp/x")) is None
    cfg = AppConfig(store_dir="/tmp/x")
    cfg.rerank.enabled = True
    rr = create_reranker(cfg)
    assert isinstance(rr, LlamaCppReranker)
    assert rr.base_url == "http://127.0.0.1:8080"
    rr.close()
    cfg.rerank.provider = "bogus"
    with pytest.raises(RerankConfigError, match="Unknown rerank provider"):
        create_reranker(cfg)


class _ReverseReranker:
    """Test double that reverses the candidate pool with descending scores."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query: str, documents: list[str]) -> list[RerankHit]:
        self.calls.append((query, documents))
        return [
            RerankHit(index=i, score=float(i + 1))
            for i in range(len(documents))
        ]

    def close(self) -> None: ...

    def __enter__(self) -> _ReverseReranker:
        return self

    def __exit__(self, *args: Any) -> None: ...


class _FailingReranker:
    def rerank(self, query: str, documents: list[str]) -> list[RerankHit]:
        raise RerankError("ranker is down")

    def close(self) -> None: ...

    def __enter__(self) -> _FailingReranker:
        return self

    def __exit__(self, *args: Any) -> None: ...


def _eval_cfg(tmp_path) -> tuple[AppConfig, str]:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("history_retrieval_v1")
    build_eval_catalog(eval_set, cfg)
    return cfg, eval_set.project_slug


def test_retriever_reranks_reorders_and_marks_source(tmp_path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    plain = HybridRetriever(cfg).search(
        slug, "JWKS", SearchFilters(), limit=5, mode="fts5"
    )
    fake = _ReverseReranker()
    reranked = HybridRetriever(cfg, reranker=fake).search(
        slug, "JWKS", SearchFilters(), limit=5, mode="fts5"
    )
    assert [h.chunk_id for h in plain] == ["eval-b1", "eval-d1", "eval-b2"]
    assert [h.chunk_id for h in reranked] == ["eval-b2", "eval-d1", "eval-b1"]
    assert [h.score for h in reranked] == [3.0, 2.0, 1.0]
    assert all(h.source == "fts5+rerank" for h in reranked)
    assert fake.calls and fake.calls[0][0] == "JWKS"
    assert len(fake.calls[0][1]) == 3


def test_retriever_rerank_respects_limit_and_pool(tmp_path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    cfg.rerank.max_candidates = 2
    fake = _ReverseReranker()
    hits = HybridRetriever(cfg, reranker=fake).search(
        slug, "JWKS", SearchFilters(), limit=2, mode="fts5"
    )

    assert [h.chunk_id for h in hits] == ["eval-d1", "eval-b1"]
    assert len(fake.calls[0][1]) == 2


def test_retriever_rerank_failure_falls_back_to_fusion_order(tmp_path) -> None:
    cfg, slug = _eval_cfg(tmp_path)
    plain = HybridRetriever(cfg).search(
        slug, "JWKS", SearchFilters(), limit=5, mode="fts5"
    )
    fallback = HybridRetriever(cfg, reranker=_FailingReranker()).search(
        slug, "JWKS", SearchFilters(), limit=5, mode="fts5"
    )
    assert [h.chunk_id for h in fallback] == [h.chunk_id for h in plain]
    assert all("+rerank" not in h.source for h in fallback)


def test_retriever_rerank_ignores_out_of_range_indexes(tmp_path) -> None:
    cfg, slug = _eval_cfg(tmp_path)

    class _WeirdReranker(_ReverseReranker):
        def rerank(self, query: str, documents: list[str]) -> list[RerankHit]:
            return [
                RerankHit(index=99, score=9.0),
                RerankHit(index=0, score=0.1),
            ]

    hits = HybridRetriever(cfg, reranker=_WeirdReranker()).search(
        slug, "JWKS", SearchFilters(), limit=5, mode="fts5"
    )

    assert [h.chunk_id for h in hits] == ["eval-b1", "eval-d1", "eval-b2"]
    assert hits[0].score == pytest.approx(0.1)
    assert hits[0].source == "fts5+rerank"


def test_rerank_config_parses_from_toml(tmp_path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[rerank]\nenabled = true\nprovider = "cohere_compatible"\nmodel = "rerank-v3.5"\n'
        'base_url = "http://127.0.0.1:8099"\nmax_candidates = 7\nmax_input_tokens = 256\n'
        "timeout_seconds = 3.0\nmax_retries = 0\n",
        encoding="utf-8",
    )
    cfg = load_config(config_path=cfg_file, store_dir=tmp_path / "store")
    assert cfg.rerank.enabled is True
    assert cfg.rerank.provider == "cohere_compatible"
    assert cfg.rerank.model == "rerank-v3.5"
    assert cfg.rerank.effective_base_url() == "http://127.0.0.1:8099"
    assert cfg.rerank.max_candidates == 7
    assert cfg.rerank.max_input_tokens == 256
    assert cfg.rerank.timeout_seconds == 3.0
    assert cfg.rerank.max_retries == 0


def test_rerank_config_validation_rejects_bad_values(tmp_path) -> None:
    bad_provider = tmp_path / "bad1.toml"
    bad_provider.write_text('[rerank]\nprovider = "nope"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="rerank.provider"):
        load_config(config_path=bad_provider, store_dir=tmp_path / "s1")
    bad_pool = tmp_path / "bad2.toml"
    bad_pool.write_text("[rerank]\nmax_candidates = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_candidates"):
        load_config(config_path=bad_pool, store_dir=tmp_path / "s2")


def test_oracle_rerank_improves_eval_ndcg(tmp_path) -> None:
    """An ideal reranker must measurably beat the unranked baseline (plumbing proof)."""
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("history_retrieval_v1")
    build_eval_catalog(eval_set, cfg)
    qrels = {q.query_id: q.relevant for q in eval_set.queries}
    by_text = {q.query: q.query_id for q in eval_set.queries}
    retriever = HybridRetriever(cfg)

    def plain(
        query: str, filters: SearchFilters, limit: int, mode: str | None
    ) -> list[str]:
        hits = retriever.search(
            eval_set.project_slug, query, filters, limit=limit, mode=mode
        )
        return [h.chunk_id for h in hits]

    def oracle(
        query: str, filters: SearchFilters, limit: int, mode: str | None
    ) -> list[str]:
        ranked = plain(query, filters, limit, mode)
        grades = qrels[by_text[query]]
        return sorted(ranked, key=lambda cid: grades.get(cid, 0), reverse=True)

    base = run_eval(
        plain, eval_set, k_values=(5,), limit=10, default_mode="fts5"
    )
    ideal = run_eval(
        oracle, eval_set, k_values=(5,), limit=10, default_mode="fts5"
    )

    for res in ideal.results:
        if res.has_relevant and res.query_id != "q-tool":
            assert res.ndcg[5] == pytest.approx(1.0)
    assert ideal.mean_ndcg[5] > base.mean_ndcg[5]
