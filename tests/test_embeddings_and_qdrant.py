"""Tests for embeddings providers, llama.cpp manager, Qdrant vector store, incremental sync, and hybrid RRF."""

from __future__ import annotations

import asyncio
import json
import math
import os
import signal
import socket
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from session_rag.cli import main as cli_main
from session_rag.config import (
    DEFAULT_QDRANT_IMAGE,
    AppConfig,
    EmbeddingsConfig,
    LlamaCppConfig,
    QdrantConfig,
    load_config,
)
from session_rag.embedding_sync import (
    EmbeddingSyncer,
    read_project_embedding_status,
)
from session_rag.embeddings import (
    EmbeddingConfigError,
    EmbeddingConnectionError,
    LlamaCppEmbedder,
    LlamaCppServerManager,
    OpenAICompatibleEmbedder,
    l2_normalize,
)
from session_rag.mcp_server import create_mcp_server
from session_rag.pipeline import SyncPipeline, SyncReport
from session_rag.qdrant_container import (
    is_loopback_host,
    qdrant_up,
)
from session_rag.retriever import HybridRetriever, SearchFilters
from session_rag.store import ProjectCatalog
from session_rag.vector_store import (
    QdrantVectorStore,
    VectorStoreDimensionError,
    chunk_id_to_point_id,
)


class _DeterministicEmbedder:
    """Fast deterministic keyword-hashed 16-dim embedder for E2E tests (zero network)."""

    _VOCAB = [
        "pyrefly",
        "redis",
        "jwks",
        "alembic",
        "concurrently",
        "webhook",
        "stripe",
        "sqlite",
        "jitter",
        "cache",
        "rate",
        "limiter",
        "jwt",
        "auth",
        "migration",
        "global",
    ]

    def __init__(self, fail_on_query: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.fail_on_query = fail_on_query

    def _encode(self, text: str) -> list[float]:
        low = text.lower()
        vec = [float(low.count(tok)) + 0.01 for tok in self._VOCAB]
        return l2_normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.fail_on_query:
            raise EmbeddingConnectionError("mock embedding backend offline")
        return self._encode(text)

    def health_check(self) -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        return None

    def __enter__(self) -> _DeterministicEmbedder:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class _InMemoryQdrantTransport(httpx.BaseTransport):
    """In-memory Qdrant v1.16 REST transport supporting collections, indexes, upsert, delete, count, query."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.points: dict[str, dict[str, dict[str, Any]]] = {}
        self.indexes: dict[str, list[dict[str, Any]]] = {}

    @staticmethod
    def _match_condition(payload: dict[str, Any], cond: dict[str, Any]) -> bool:
        if "should" in cond:
            return any(
                _InMemoryQdrantTransport._match_condition(payload, sub)
                for sub in cond["should"]
            )
        if "must" in cond:
            return all(
                _InMemoryQdrantTransport._match_condition(payload, sub)
                for sub in cond["must"]
            )
        key = cond["key"]
        val = payload.get(key)
        if "match" in cond:
            m = cond["match"]
            if "value" in m:
                return val == m["value"]
            if "any" in m:
                return val in m["any"]
        if "range" in cond:
            rng = cond["range"]
            if val is None:
                return False
            if "gte" in rng and str(val) < str(rng["gte"]):
                return False
            if "lte" in rng and str(val) > str(rng["lte"]):
                return False
        return True

    def _matches_filter(
        self, payload: dict[str, Any], flt: dict[str, Any] | None
    ) -> bool:
        if not flt:
            return True
        return self._match_condition(payload, flt)

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        body = (
            json.loads(request.content.decode("utf-8"))
            if request.content
            else {}
        )

        if path == "/readyz" and method == "GET":
            return httpx.Response(200, text="all shards are ready")

        parts = [p for p in path.split("/") if p]
        if len(parts) == 2 and parts[0] == "collections":
            col = parts[1]
            if method == "GET":
                if col not in self.collections:
                    return httpx.Response(
                        404, json={"status": {"error": "Not found"}}
                    )
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "status": "green",
                            "points_count": len(self.points.get(col, {})),
                            "config": {
                                "params": {
                                    "vectors": self.collections[col]["vectors"]
                                }
                            },
                        }
                    },
                )
            if method == "PUT":
                self.collections[col] = body
                self.points.setdefault(col, {})
                self.indexes.setdefault(col, [])
                return httpx.Response(200, json={"result": True})

        if (
            len(parts) == 3
            and parts[0] == "collections"
            and parts[2] == "index"
            and method == "PUT"
        ):
            col = parts[1]
            if col not in self.collections:
                return httpx.Response(
                    404, json={"status": {"error": "Not found"}}
                )
            self.indexes[col].append(body)
            return httpx.Response(200, json={"result": {"status": "completed"}})

        if (
            len(parts) == 3
            and parts[0] == "collections"
            and parts[2] == "points"
            and method == "PUT"
        ):
            col = parts[1]
            if col not in self.collections:
                return httpx.Response(
                    404, json={"status": {"error": "Not found"}}
                )
            for pt in body.get("points", []):
                self.points[col][str(pt["id"])] = {
                    "id": str(pt["id"]),
                    "vector": [float(x) for x in pt["vector"]],
                    "payload": dict(pt.get("payload") or {}),
                }
            return httpx.Response(200, json={"result": {"status": "completed"}})

        if (
            len(parts) == 4
            and parts[0] == "collections"
            and parts[2] == "points"
            and parts[3] == "delete"
            and method == "POST"
        ):
            col = parts[1]
            if col not in self.collections:
                return httpx.Response(
                    404, json={"status": {"error": "Not found"}}
                )
            if "points" in body:
                for pid in body["points"]:
                    self.points[col].pop(str(pid), None)
            elif "filter" in body:
                flt = body["filter"]
                to_del = [
                    pid
                    for pid, pt in self.points[col].items()
                    if self._matches_filter(pt["payload"], flt)
                ]
                for pid in to_del:
                    del self.points[col][pid]
            return httpx.Response(200, json={"result": {"status": "completed"}})

        if (
            len(parts) == 4
            and parts[0] == "collections"
            and parts[2] == "points"
            and parts[3] == "count"
            and method == "POST"
        ):
            col = parts[1]
            if col not in self.collections:
                return httpx.Response(
                    404, json={"status": {"error": "Not found"}}
                )
            flt = body.get("filter")
            cnt = sum(
                1
                for pt in self.points[col].values()
                if self._matches_filter(pt["payload"], flt)
            )
            return httpx.Response(200, json={"result": {"count": cnt}})

        if (
            len(parts) == 4
            and parts[0] == "collections"
            and parts[2] == "points"
            and parts[3] == "query"
            and method == "POST"
        ):
            col = parts[1]
            if col not in self.collections:
                return httpx.Response(
                    404, json={"status": {"error": "Not found"}}
                )
            qvec = [float(x) for x in body["query"]]
            flt = body.get("filter")
            limit = int(body.get("limit", 10))
            threshold = body.get("score_threshold")
            scored = []
            for pt in self.points[col].values():
                if not self._matches_filter(pt["payload"], flt):
                    continue
                score = self._cosine(qvec, pt["vector"])
                if threshold is not None and score < float(threshold):
                    continue
                scored.append(
                    {"id": pt["id"], "score": score, "payload": pt["payload"]}
                )
            scored.sort(key=lambda item: item["score"], reverse=True)
            return httpx.Response(
                200, json={"result": {"points": scored[:limit]}}
            )

        return httpx.Response(
            404, json={"status": {"error": f"Unhandled {method} {path}"}}
        )


def test_config_embeddings_qdrant_validation_and_secret_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        """
[embeddings]
enabled = true
provider = "openai_compatible"
auto_embed_on_sync = true
model = "text-embedding-3-small"
dimensions = 512
base_url = "https://api.example.com/v1"
api_key_env = "TEST_SESSION_RAG_EMB_KEY"
batch_size = 16
max_input_tokens = 1024
query_prefix = "q: "
document_prefix = "d: "

[qdrant]
url = "http://127.0.0.1:6335"
grpc_port = 6336
collection_prefix = "custom_rag"
upsert_batch_size = 32

[retriever]
mode = "hybrid"
rrf_k = 50.0
fts_weight = 1.2
vector_weight = 0.8
vector_score_threshold = 0.25
candidate_multiplier = 3
""",
        encoding="utf-8",
    )
    secret_val = "sk-test-super-secret-value-999"
    monkeypatch.setenv("TEST_SESSION_RAG_EMB_KEY", secret_val)

    cfg = load_config(config_path=cfg_file, store_dir=tmp_path / "store")
    assert cfg.embeddings.enabled is True
    assert cfg.embeddings.provider == "openai_compatible"
    assert cfg.embeddings.dimensions == 512
    assert cfg.embeddings.resolve_api_key() == secret_val
    assert cfg.qdrant.collection_prefix == "custom_rag"
    assert cfg.qdrant_collection_name().startswith("custom_rag_")
    assert cfg.retriever.mode == "hybrid"
    assert cfg.retriever.rrf_k == 50.0
    assert cfg.retriever.vector_score_threshold == 0.25

    fp1 = cfg.embeddings.profile_fingerprint()
    cfg.embeddings.model = "text-embedding-3-large"
    fp2 = cfg.embeddings.profile_fingerprint()
    assert fp1 != fp2

    rc = cli_main(
        [
            "--config",
            str(cfg_file),
            "--store-dir",
            str(tmp_path / "store"),
            "validate-config",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert secret_val not in out
    parsed = json.loads(out)
    assert parsed["embeddings"]["api_key_present"] is True
    assert parsed["qdrant"]["url"] == "http://127.0.0.1:6335"
    assert parsed["retriever"]["mode"] == "hybrid"

    bad_prov = tmp_path / "bad_prov.toml"
    bad_prov.write_text(
        '[embeddings]\nprovider = "invalid_backend"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="embeddings.provider"):
        load_config(config_path=bad_prov)

    bad_mode = tmp_path / "bad_mode.toml"
    bad_mode.write_text('[retriever]\nmode = "magic"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="retriever.mode"):
        load_config(config_path=bad_mode)


def test_openai_compatible_embedder_batching_retries_and_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock-key")
    seen_requests: list[dict[str, Any]] = []
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(
                429, headers={"Retry-After": "0.01"}, text="rate limited"
            )
        payload = json.loads(request.content.decode("utf-8"))
        seen_requests.append(payload)
        assert request.headers["Authorization"] == "Bearer sk-mock-key"

        items = [
            {"index": i, "embedding": [float(i + 1), 0.0, 0.0, 0.0]}
            for i in reversed(range(len(payload["input"])))
        ]
        return httpx.Response(200, json={"data": items})

    cfg = EmbeddingsConfig(
        enabled=True,
        provider="openai_compatible",
        base_url="https://api.openai.com/v1",
        model="text-embedding-3-small",
        dimensions=4,
        batch_size=2,
        max_input_tokens=8,
        query_prefix="search_query: ",
        document_prefix="search_document: ",
        normalize=True,
        max_retries=2,
    )
    emb = OpenAICompatibleEmbedder(cfg, transport=httpx.MockTransport(handler))
    try:
        long_doc = "alpha " * 100
        vecs = emb.embed_documents(["doc one", "doc two", long_doc])
        assert len(vecs) == 3
        assert len(seen_requests) == 2
        assert seen_requests[0]["dimensions"] == 4
        assert seen_requests[0]["input"][0].startswith("search_document: ")

        assert len(seen_requests[1]["input"][0]) < len(long_doc)

        assert math.isclose(
            math.sqrt(sum(x * x for x in vecs[0])), 1.0, rel_tol=1e-6
        )

        qvec = emb.embed_query("auth flow")
        assert len(qvec) == 4
        assert seen_requests[-1]["input"] == ["search_query: auth flow"]
        assert emb.health_check()["ok"] is True
    finally:
        emb.close()

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(EmbeddingConfigError):
        OpenAICompatibleEmbedder(cfg)


def test_llama_cpp_server_manager_command_and_lifecycle(tmp_path: Path) -> None:
    model_file = tmp_path / "nomic.gguf"
    model_file.write_bytes(b"GGUF")

    fake_server = tmp_path / "fake-llama-server"
    fake_server.write_text(
        f"""#!{sys.executable}
import http.server, json, sys

port = int(sys.argv[sys.argv.index("--port") + 1])

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{{"status": "ok"}}')
        elif self.path == "/v1/models":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{{"data": []}}')
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        data = [{{"index": i, "embedding": [0.6, 0.8, 0.0]}} for i, _ in enumerate(body["input"])]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({{"data": data}}).encode("utf-8"))

http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
""",
        encoding="utf-8",
    )
    fake_server.chmod(0o755)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = int(s.getsockname()[1])

    cfg = AppConfig(
        store_dir=tmp_path / "store",
        embeddings=EmbeddingsConfig(
            enabled=True,
            provider="llama_cpp",
            llama_cpp=LlamaCppConfig(
                binary=str(fake_server),
                model_path=model_file,
                host="127.0.0.1",
                port=free_port,
                auto_start=True,
                keep_alive=False,
                pooling="mean",
                gpu_layers=32,
                threads=4,
                startup_timeout_seconds=10.0,
            ),
        ),
    )
    mgr = LlamaCppServerManager(cfg.embeddings.llama_cpp, cfg.runtime_dir())
    cmd = mgr.build_command()
    assert "--embeddings" in cmd
    assert "--ubatch-size" in cmd
    assert "-m" in cmd and str(model_file) in cmd
    assert "--pooling" in cmd and "mean" in cmd
    assert "-ngl" in cmd and "32" in cmd

    with LlamaCppEmbedder(cfg) as emb:
        vecs = emb.embed_documents(["hello world"])
        assert len(vecs) == 1 and len(vecs[0]) == 3
        assert mgr.status()["ready"] is True

    assert mgr.status()["running"] is False

    cfg.embeddings.llama_cpp.keep_alive = True
    emb2 = LlamaCppEmbedder(cfg)
    try:
        qvec = emb2.embed_query("warm server")
        assert len(qvec) == 3
    finally:
        emb2.close()
    assert mgr.status()["ready"] is True
    stop_res = mgr.stop()
    assert stop_res["stopped"] is True
    assert mgr.status()["running"] is False


def test_qdrant_vector_store_collection_indexes_and_filters() -> None:
    transport = _InMemoryQdrantTransport()
    qcfg = QdrantConfig(url="http://127.0.0.1:6335", upsert_batch_size=2)
    store = QdrantVectorStore(qcfg, "session_rag_test", transport=transport)
    try:
        assert (
            chunk_id_to_point_id("a" * 32)
            == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        )
        assert chunk_id_to_point_id("non-hex-id") != ""

        created = store.ensure_collection(4)
        assert created is True
        assert store.ensure_collection(4) is False

        col_cfg = transport.collections["session_rag_test"]
        assert col_cfg["vectors"] == {"size": 4, "distance": "Cosine"}
        assert col_cfg["hnsw_config"] == {"payload_m": 16, "m": 0}
        indexed_fields = {
            idx["field_name"]: idx["field_schema"]
            for idx in transport.indexes["session_rag_test"]
        }
        assert indexed_fields["project_slug"] == {
            "type": "keyword",
            "is_tenant": True,
        }
        assert indexed_fields["timestamp_start"] == "datetime"
        assert indexed_fields["timestamp_end"] == "datetime"

        with pytest.raises(VectorStoreDimensionError):
            store.ensure_collection(8)

        chunks = [
            {
                "chunk_id": "1" * 32,
                "project_slug": "proj-a",
                "harness": "claude",
                "profile": "default",
                "record_kind": "transcript",
                "timestamp_start": "2026-11-20T10:00:00Z",
                "timestamp_end": "2026-11-20T10:05:00Z",
            },
            {
                "chunk_id": "2" * 32,
                "project_slug": "_global",
                "harness": "codex",
                "profile": "default",
                "record_kind": "memory",
                "timestamp_start": "2026-11-25T10:00:00Z",
                "timestamp_end": "2026-11-25T10:05:00Z",
            },
        ]
        store.upsert_chunks(
            chunks, [[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]]
        )
        assert store.count_points() == 2
        assert store.count_points("proj-a") == 1

        hits_a = store.search(
            [1.0, 0.0, 0.0, 0.0], "proj-a", SearchFilters(), limit=5
        )
        assert [h[0] for h in hits_a] == ["1" * 32]

        hits_g = store.search(
            [1.0, 0.0, 0.0, 0.0],
            "proj-a",
            SearchFilters(include_global=True),
            limit=5,
        )
        assert {h[0] for h in hits_g} == {"1" * 32, "2" * 32}

        hits_f = store.search(
            [1.0, 0.0, 0.0, 0.0],
            "proj-a",
            SearchFilters(
                include_global=True,
                harnesses=["codex"],
                since="2026-11-24T00:00:00Z",
            ),
            limit=5,
        )
        assert [h[0] for h in hits_f] == ["2" * 32]

        store.delete_project("proj-a")
        assert store.count_points() == 1
    finally:
        store.close()


def test_e2e_incremental_embed_sync_hybrid_rrf_and_fallback(
    synthetic_env, capsys
) -> None:
    synthetic_env.cfg.embeddings.enabled = True
    synthetic_env.cfg.embeddings.provider = "openai_compatible"
    synthetic_env.cfg.embeddings.base_url = "http://127.0.0.1:9999/v1"
    synthetic_env.cfg.embeddings.batch_size = 3

    pipeline = SyncPipeline(synthetic_env.cfg)
    pipeline.sync(export_formats=("jsonl", "parquet"))

    qdrant_transport = _InMemoryQdrantTransport()
    embedder = _DeterministicEmbedder()
    store = QdrantVectorStore(
        synthetic_env.cfg.qdrant,
        synthetic_env.cfg.qdrant_collection_name(),
        transport=qdrant_transport,
    )
    try:
        syncer = EmbeddingSyncer(
            synthetic_env.cfg, embedder=embedder, vector_store=store
        )

        dry = syncer.embed_all(dry_run=True)
        assert dry.total_upserted >= 10
        assert len(embedder.calls) == 0

        rep1 = syncer.embed_all()
        assert rep1.total_upserted >= 10
        assert len(embedder.calls) > 0
        alpha_dir = synthetic_env.store_dir / "projects" / "acme-alpha-app"
        with ProjectCatalog(alpha_dir, "acme-alpha-app") as cat:
            alpha_count = cat.stats()["chunk_count"]
        assert store.count_points("acme-alpha-app") == alpha_count

        calls_before = len(embedder.calls)
        rep2 = syncer.embed_all()
        assert rep2.total_upserted == 0
        assert rep2.total_deleted == 0
        assert len(embedder.calls) == calls_before

        enc_dir = (
            synthetic_env.claude_profile_root / "projects" / "-acme-alpha-app"
        )
        new_tr = enc_dir / "cc-embed-delta-001.jsonl"
        new_tr.write_text(
            json.dumps(
                {
                    "type": "user",
                    "sessionId": "cc-embed-delta-001",
                    "cwd": str(synthetic_env.alpha_worktree),
                    "timestamp": "2026-11-29T18:00:00Z",
                    "message": {
                        "role": "user",
                        "content": "Why did webhook jitter stabilize retry spikes?",
                    },
                }
            )
            + "\n"
            + json.dumps(
                {
                    "type": "assistant",
                    "sessionId": "cc-embed-delta-001",
                    "cwd": str(synthetic_env.alpha_worktree),
                    "timestamp": "2026-11-29T18:00:05Z",
                    "message": {
                        "model": "claude-opus-4-6",
                        "content": [
                            {
                                "type": "text",
                                "text": "Full jitter spread webhook retries evenly across the backoff window.",
                            }
                        ],
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        pipeline.sync_single_transcript(
            "claude", new_tr, cwd=str(synthetic_env.alpha_worktree)
        )
        rep3 = syncer.embed_project("acme-alpha-app")
        assert rep3.mode == "incremental"
        assert rep3.chunks_upserted == 1

        new_tr.write_text(
            new_tr.read_text(encoding="utf-8")
            + json.dumps(
                {
                    "type": "user",
                    "sessionId": "cc-embed-delta-001",
                    "cwd": str(synthetic_env.alpha_worktree),
                    "timestamp": "2026-11-29T18:01:00Z",
                    "message": {
                        "role": "user",
                        "content": "Verify jitter bounds in unit tests.",
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        pipeline.sync_single_transcript(
            "claude", new_tr, cwd=str(synthetic_env.alpha_worktree)
        )
        rep4 = syncer.embed_project("acme-alpha-app")
        assert rep4.mode == "incremental"
        assert rep4.chunks_upserted == 1
        assert rep4.chunks_deleted == 1

        rep5 = syncer.embed_project("acme-alpha-app", rebuild=True)
        assert rep5.mode == "rebuild"
        with ProjectCatalog(alpha_dir, "acme-alpha-app") as cat:
            assert (
                store.count_points("acme-alpha-app")
                == cat.stats()["chunk_count"]
            )

        hybrid = HybridRetriever(
            synthetic_env.cfg, embedder=embedder, vector_store=store
        )
        hyb_hits = hybrid.search(
            "acme-alpha-app", "webhook jitter", SearchFilters(), limit=5
        )
        assert hyb_hits
        assert hyb_hits[0].source in {"hybrid_rrf", "qdrant", "fts5"}
        assert any(h.source == "hybrid_rrf" for h in hyb_hits)

        vec_hits = hybrid.search(
            "acme-alpha-app",
            "jwks auth",
            SearchFilters(),
            limit=3,
            mode="vector",
        )
        assert vec_hits and all(h.source == "qdrant" for h in vec_hits)

        fts_hits = hybrid.search(
            "acme-alpha-app", "pyrefly", SearchFilters(), limit=3, mode="fts5"
        )
        assert fts_hits and all(h.source == "fts5" for h in fts_hits)

        global_hits = hybrid.search(
            "acme-alpha-app",
            "global",
            SearchFilters(include_global=True),
            limit=10,
            mode="vector",
        )
        assert any(h.project_slug == "_global" for h in global_hits)

        broken_emb = _DeterministicEmbedder(fail_on_query=True)
        fallback_ret = HybridRetriever(
            synthetic_env.cfg, embedder=broken_emb, vector_store=store
        )
        fb_hits = fallback_ret.search(
            "acme-alpha-app", "pyrefly", SearchFilters(), limit=3
        )
        assert fb_hits and all(h.source == "fts5" for h in fb_hits)

        synthetic_env.cfg.qdrant.url = "http://127.0.0.1:1"
        synthetic_env.cfg.qdrant.timeout_seconds = 0.5
        (enc_dir / "cc-offline-qdrant.jsonl").write_text(
            json.dumps(
                {
                    "type": "user",
                    "sessionId": "cc-offline-qdrant",
                    "cwd": str(synthetic_env.alpha_repo),
                    "timestamp": "2026-11-29T18:05:00Z",
                    "message": {
                        "role": "user",
                        "content": "Test offline Qdrant degradation.",
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        offline_rep = pipeline.sync(
            target_project=str(synthetic_env.alpha_repo), embed=True
        )
        assert not offline_rep.errors
        assert any("embedding sync failed" in w for w in offline_rep.warnings)

        server = create_mcp_server(synthetic_env.cfg, auto_refresh=False)
        res = asyncio.run(
            server.call_tool(
                "search_project_history",
                {
                    "project_path": str(synthetic_env.alpha_repo),
                    "query": "pyrefly",
                    "mode": "fts5",
                },
            )
        )
        payload = (
            dict(res.structuredContent)
            if hasattr(res, "structuredContent") and res.structuredContent
            else json.loads(res.content[0].text)
        )
        assert payload["data"]["hit_count"] >= 1

        assert (
            cli_main(
                [
                    "--store-dir",
                    str(synthetic_env.store_dir),
                    "embed",
                    "--project",
                    "acme-alpha-app",
                    "--dry-run",
                    "--json",
                ]
            )
            == 0
        )
        dry_cli = json.loads(capsys.readouterr().out)
        assert dry_cli["dry_run"] is True

        assert (
            cli_main(
                [
                    "--store-dir",
                    str(synthetic_env.store_dir),
                    "embed-status",
                    "--project",
                    "acme-alpha-app",
                    "--json",
                ]
            )
            == 0
        )
        st_cli = json.loads(capsys.readouterr().out)
        assert st_cli["projects"][0]["project_slug"] == "acme-alpha-app"

        assert (
            cli_main(
                [
                    "--store-dir",
                    str(synthetic_env.store_dir),
                    "query",
                    "pyrefly",
                    "--project",
                    str(synthetic_env.alpha_repo),
                    "--mode",
                    "fts5",
                    "--format",
                    "json",
                ]
            )
            == 0
        )
        q_cli = json.loads(capsys.readouterr().out)
        assert q_cli["hits"]
    finally:
        store.close()


@pytest.mark.parametrize("changed_setting", ["url", "collection_name"])
def test_embedding_watermarks_follow_qdrant_destination(
    synthetic_env, changed_setting: str
) -> None:
    cfg = synthetic_env.cfg
    cfg.embeddings.enabled = True
    cfg.embeddings.auto_embed_on_sync = False
    slug = "acme-alpha-app"
    SyncPipeline(cfg).sync(slug, use_agf=False, export_formats=())
    embedder = _DeterministicEmbedder()
    addresses = (
        "http://127.0.0.1:6335",
        "http://127.0.0.1:7999",
    )
    cfg.qdrant.url = addresses[0]
    transport = _InMemoryQdrantTransport()

    def embed_destination() -> tuple[int, int]:
        with QdrantVectorStore(
            cfg.qdrant, cfg.qdrant_collection_name(), transport=transport
        ) as store:
            syncer = EmbeddingSyncer(cfg, embedder=embedder, vector_store=store)
            report = syncer.embed_project(slug)
            assert syncer.embed_project(slug).mode == "noop"
            return report.previous_seq, store.count_points(slug)

    assert (initial := embed_destination())[0] == 0
    assert initial[1] > 0
    if changed_setting == "url":
        cfg.qdrant.url = addresses[1]
        transport = _InMemoryQdrantTransport()
    else:
        cfg.qdrant.collection_name = "different_collection"
    with ProjectCatalog(cfg.project_dir(slug), slug, read_only=True) as catalog:
        status = read_project_embedding_status(catalog, cfg)
        assert status["synced_seq"] == 0
        assert status["pending_deltas"] == initial[1]
    assert embed_destination() == initial


def test_llama_manager_discards_stale_process_identity(
    tmp_path: Path, monkeypatch
) -> None:
    manager = LlamaCppServerManager(LlamaCppConfig(), tmp_path / "runtime")
    manager._write_state(
        {"pid": os.getpid(), "process_identity": "obsolete process identity"}
    )

    def unexpected_signal(*args: int) -> None:
        pytest.fail("Attempted to signal a replacement PID")

    monkeypatch.setattr(os, "kill", unexpected_signal)
    monkeypatch.setattr(
        signal, "pidfd_send_signal", unexpected_signal, raising=False
    )
    assert manager.stop()["reason"] == "stale_state"
    assert not manager.state_path.exists()


def test_qdrant_image_default_is_pinned() -> None:
    image = QdrantConfig().image
    assert image == DEFAULT_QDRANT_IMAGE
    assert ":latest" not in image
    repo_root = Path(__file__).resolve().parent.parent
    compose = (repo_root / "docker-compose.yml").read_text()
    assert image in compose


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "127.0.0.2", "localhost", "LOCALHOST.", "::1"],
)
def test_loopback_hosts_recognized(host: str) -> None:
    assert is_loopback_host(host)


@pytest.mark.parametrize(
    "host",
    ["0.0.0.0", "192.168.1.5", "10.0.0.2", "qdrant", "example.com", ""],
)
def test_non_loopback_hosts_fail_closed(host: str) -> None:
    assert not is_loopback_host(host)


@pytest.mark.parametrize(
    "url",
    [
        "http://0.0.0.0:6335",
        "http://192.168.1.5:6335",
        "http://qdrant:6333",
    ],
)
def test_qdrant_up_refuses_unauthenticated_non_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    import session_rag.qdrant_container as qc

    def _no_docker(*args: object, **kwargs: object) -> object:
        pytest.fail("docker must not run for a refused bind")

    monkeypatch.setattr(qc, "_run_docker", _no_docker)
    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.qdrant.url = url
    cfg.qdrant.api_key_env = None
    with pytest.raises(RuntimeError, match="non-loopback"):
        qdrant_up(cfg)
    assert not (tmp_path / "store").exists()


def test_qdrant_up_allows_keyed_remote_and_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    import session_rag.qdrant_container as qc

    calls: list[list[str]] = []

    def _fake_docker(
        args: list[str], *, timeout: float = 30.0
    ) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[:2] == ["inspect", "--format"]:
            return subprocess.CompletedProcess(args, 1, "", "absent")
        return subprocess.CompletedProcess(args, 0, "created-id\n", "")

    monkeypatch.setattr(qc, "_run_docker", _fake_docker)
    monkeypatch.setattr(qc, "_wait_for_readyz", lambda *a, **k: True)

    keyed = AppConfig(store_dir=tmp_path / "keyed")
    keyed.qdrant.url = "http://192.168.1.5:6335"
    keyed.qdrant.api_key_env = "TEST_SESSION_RAG_QDRANT_KEY"
    monkeypatch.setenv("TEST_SESSION_RAG_QDRANT_KEY", "secret")
    res = qdrant_up(keyed)
    assert res["action"] == "created"
    assert "192.168.1.5:6335:6333" in calls[-1]

    loopback = AppConfig(store_dir=tmp_path / "loopback")
    res = qdrant_up(loopback)
    assert res["action"] == "created"
    assert "127.0.0.1:6335:6333" in calls[-1]


def _fake_embed_report(upserted: int) -> Any:
    from types import SimpleNamespace

    project = SimpleNamespace(
        project_slug="acme-alpha-app",
        mode="incremental",
        chunks_upserted=upserted,
        chunks_deleted=0,
        previous_seq=0,
        new_seq=upserted,
    )
    return SimpleNamespace(
        collection_name="session_rag_test",
        provider="llama_cpp",
        model="test-model",
        projects=[project],
        total_upserted=upserted,
        total_deleted=0,
    )


def test_embed_command_hints_at_enabled_flag(
    synthetic_env, monkeypatch, capsys
) -> None:
    env = synthetic_env
    assert not env.cfg.embeddings.enabled
    monkeypatch.setattr("session_rag.cli.load_config", lambda **kwargs: env.cfg)

    class _FakeSyncer:
        def __init__(self, cfg) -> None:
            pass

        def embed_all(self, **kwargs) -> Any:
            return _fake_embed_report(3)

    monkeypatch.setattr("session_rag.cli.EmbeddingSyncer", _FakeSyncer)
    assert cli_main(["embed", "--project", "acme-alpha-app"]) == 0
    assert "enabled=true" in capsys.readouterr().err


def test_embed_command_silent_hint_when_enabled_or_empty(
    synthetic_env, monkeypatch, capsys
) -> None:
    env = synthetic_env
    env.cfg.embeddings.enabled = True
    monkeypatch.setattr("session_rag.cli.load_config", lambda **kwargs: env.cfg)

    class _FakeSyncer:
        def __init__(self, cfg) -> None:
            pass

        def embed_all(self, **kwargs) -> Any:
            return _fake_embed_report(3)

    monkeypatch.setattr("session_rag.cli.EmbeddingSyncer", _FakeSyncer)
    assert cli_main(["embed", "--project", "acme-alpha-app"]) == 0
    assert "enabled=true" not in capsys.readouterr().err


def test_sync_embed_flag_warns_when_disabled(
    synthetic_env, monkeypatch
) -> None:
    from types import SimpleNamespace

    env = synthetic_env
    assert not env.cfg.embeddings.enabled
    monkeypatch.setattr(
        EmbeddingSyncer,
        "embed_project",
        lambda self, slug: SimpleNamespace(chunks_upserted=2, chunks_deleted=0),
    )
    report = SyncReport()
    SyncPipeline(env.cfg)._maybe_embed_project(
        "acme-alpha-app", 5, True, report
    )
    assert report.chunks_embedded == 2
    assert any("enabled=true" in w for w in report.warnings)

    quiet = SyncReport()
    SyncPipeline(env.cfg)._maybe_embed_project("acme-alpha-app", 5, None, quiet)
    assert quiet.chunks_embedded == 0
    assert quiet.warnings == []
