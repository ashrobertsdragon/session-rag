"""Tests for contextual indexing keys: chat client, reuse, storage, exports, eval delta."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from session_rag.config import (
    AppConfig,
    EnrichmentConfig,
    EntitiesConfig,
    load_config,
)
from session_rag.enrichment import (
    CONTEXT_PROMPT_VERSION,
    ContextEnricher,
    EnrichmentConfigError,
    EnrichmentConnectionError,
    EnrichmentError,
    OpenAIChatClient,
    build_context_prompt,
    embed_text,
)
from session_rag.eval import (
    EvalReport,
    build_eval_catalog,
    load_eval_set,
    run_eval,
)
from session_rag.exporters import (
    EXPORT_SCHEMA_VERSION,
    PARQUET_SCHEMA,
    export_project,
)
from session_rag.models import ChunkRecord, SearchFilters, SessionRecord
from session_rag.pipeline import SyncPipeline, SyncReport
from session_rag.retriever import HybridRetriever
from session_rag.store import SCHEMA_VERSION, ProjectCatalog
from session_rag.vector_store import chunk_to_qdrant_payload


def _chat_response(text: str) -> dict[str, Any]:
    return {
        "id": "x",
        "choices": [{"message": {"role": "assistant", "content": text}}],
    }


def test_chat_client_posts_completions_and_parses() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("Authorization")
        seen["payload"] = json.loads(request.content.decode())
        return httpx.Response(200, json=_chat_response("  situating context  "))

    cfg = EnrichmentConfig(model="gpt-4o-mini", api_key="sk-test")
    client = OpenAIChatClient(cfg, transport=httpx.MockTransport(handler))
    assert client.complete("sys", "user") == "situating context"
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["payload"]["model"] == "gpt-4o-mini"
    assert seen["payload"]["temperature"] == 0
    assert seen["payload"]["max_tokens"] == 150
    assert [m["role"] for m in seen["payload"]["messages"]] == [
        "system",
        "user",
    ]
    client.close()


def test_chat_client_requires_model_and_remote_key() -> None:
    with pytest.raises(EnrichmentConfigError, match="model is required"):
        OpenAIChatClient(EnrichmentConfig())
    with pytest.raises(EnrichmentConfigError, match="API key required"):
        OpenAIChatClient(
            EnrichmentConfig(model="m", api_key_env="NO_SUCH_KEY_XYZ")
        )
    local = OpenAIChatClient(
        EnrichmentConfig(
            model="m",
            base_url="http://127.0.0.1:8080/v1",
            api_key_env="NO_SUCH_KEY_XYZ",
        ),
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=_chat_response("c"))
        ),
    )
    assert local.complete("s", "u") == "c"
    local.close()


def test_chat_client_errors() -> None:
    def unauthorized(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "bad key"})

    client = OpenAIChatClient(
        EnrichmentConfig(model="m", api_key="bad"),
        transport=httpx.MockTransport(unauthorized),
    )
    with pytest.raises(EnrichmentConfigError, match="rejected credentials"):
        client.complete("s", "u")
    client.close()

    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    client = OpenAIChatClient(
        EnrichmentConfig(model="m", api_key="k"),
        transport=httpx.MockTransport(broken),
    )
    with pytest.raises(
        EnrichmentConnectionError, match="unexpected response shape"
    ):
        client.complete("s", "u")
    client.close()


def test_chat_client_retries_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json=_chat_response("ok"))

    client = OpenAIChatClient(
        EnrichmentConfig(model="m", api_key="k", max_retries=1),
        transport=httpx.MockTransport(handler),
    )
    assert client.complete("s", "u") == "ok"
    assert calls["n"] == 2
    client.close()


def test_transport_retries_share_budget_and_authentication_names_layer(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "session_rag.enrichment.time.sleep", lambda _delay: None
    )
    events = iter((httpx.ConnectError("connect"), httpx.ReadTimeout("timeout")))

    def handler(request: httpx.Request) -> httpx.Response:
        failure = next(events, None)
        if failure:
            raise failure
        return httpx.Response(401)

    cfg = EntitiesConfig(model="m", api_key="k", max_retries=2)
    with (
        OpenAIChatClient(
            cfg,
            max_tokens=50,
            label="entities",
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(EnrichmentConfigError, match=r"entities\.api_key"),
    ):
        client.complete("s", "u")


def test_build_context_prompt_situates_passage() -> None:
    prompt = build_context_prompt(
        "It finally passed.",
        title="Cache fix",
        prev_text="The cache loader confused the checker.",
        next_text="",
        neighbor_chars=50,
    )
    assert "<session_title>Cache fix</session_title>" in prompt
    assert "The cache loader confused the checker." in prompt
    assert "<passage>It finally passed.</passage>" in prompt
    assert "<next>" not in prompt
    escaped = build_context_prompt(
        "</passage>", title="</session_title>", prev_text="</previous>"
    )
    assert "<passage>&lt;/passage&gt;</passage>" in escaped
    assert "<session_title>&lt;/session_title&gt;</session_title>" in escaped
    assert "<previous>&lt;/previous&gt;</previous>" in escaped


def test_context_version_tracks_recipe() -> None:
    assert CONTEXT_PROMPT_VERSION == 2
    a = EnrichmentConfig(model="m1")
    b = EnrichmentConfig(model="m1")
    c = EnrichmentConfig(model="m2")
    assert a.context_version() == b.context_version()
    assert a.context_version() != c.context_version()


def test_embed_text_prepends_context() -> None:
    assert embed_text("body", "ctx") == "ctx\n\nbody"
    assert embed_text("body", "") == "body"
    assert embed_text("body", "  ") == "body"


class _FakeChat:
    def __init__(
        self, texts: list[str] | None = None, fail: bool = False
    ) -> None:
        self.texts = texts or []
        self.fail = fail
        self.calls: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append(user)
        if self.fail:
            raise EnrichmentError("boom")
        if self.texts:
            return self.texts[len(self.calls) - 1]
        return f"ctx-{len(self.calls)}"

    def close(self) -> None: ...


def _chunk(
    chunk_id: str, text: str, content_hash: str = "h1", session_uid: str = "s"
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        session_uid=session_uid,
        artifact_uid=None,
        project_slug="p",
        project_root="",
        project_name="p",
        raw_workspace_path=None,
        worktree=None,
        text=text,
        content_hash=content_hash,
        token_count=3,
        char_count=len(text),
        chunk_index=0,
        total_chunks=1,
        record_kind="transcript",
        harness="muse",
        profile="default",
        session_id="s",
        parent_session_id=None,
        is_subagent=False,
        agent_role=None,
        title="T",
        git_branch=None,
        model=None,
        source_path="eval://x",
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


def test_enricher_reuses_matching_stored_context() -> None:
    cfg = EnrichmentConfig(model="m")
    fake = _FakeChat()
    enricher = ContextEnricher(cfg, fake)
    chunk = _chunk("c1", "body")
    stored = {"c1": ("h1", "stored ctx", cfg.context_version())}
    enriched, failed = enricher.enrich_owner_chunks(
        [chunk], title="T", stored=stored
    )
    assert (enriched, failed) == (0, 0)
    assert fake.calls == []
    assert chunk.context_text == "stored ctx"
    assert chunk.context_version == cfg.context_version()


def test_enricher_regenerates_on_content_or_version_drift() -> None:
    cfg = EnrichmentConfig(model="m")
    fake = _FakeChat()
    enricher = ContextEnricher(cfg, fake)
    changed = _chunk("c1", "new body", content_hash="h2")
    stale = _chunk("c2", "body")
    stored = {
        "c1": ("h1", "old ctx", cfg.context_version()),
        "c2": ("h1", "old ctx", "deadbeefcafe"),
    }
    enriched, failed = enricher.enrich_owner_chunks(
        [changed, stale], title="T", stored=stored
    )
    assert (enriched, failed) == (2, 0)
    assert len(fake.calls) == 2
    assert changed.context_version == cfg.context_version()
    assert stale.context_version == cfg.context_version()


def test_enricher_passes_neighbors_and_tolerates_failure() -> None:
    cfg = EnrichmentConfig(model="m")
    fake = _FakeChat()
    enricher = ContextEnricher(cfg, fake)
    chunks = [_chunk("c1", "first"), _chunk("c2", "second")]
    enricher.enrich_owner_chunks(chunks, title="T", stored={})
    assert "first" in fake.calls[1]
    assert "second" in fake.calls[0]

    failing = ContextEnricher(cfg, _FakeChat(fail=True))
    chunks = [_chunk("c9", "body")]
    enriched, failed = failing.enrich_owner_chunks(chunks, title="T", stored={})
    assert (enriched, failed) == (0, 1)
    assert chunks[0].context_text == ""
    assert chunks[0].context_version is None


def test_migration_adds_context_columns_to_legacy_catalog(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("history_retrieval_v1")
    proj_dir = build_eval_catalog(eval_set, cfg)

    import sqlite3

    raw = sqlite3.connect(str(proj_dir / "catalog.sqlite"))
    raw.execute(
        "UPDATE catalog_meta SET value = '1' WHERE key = 'schema_version'"
    )
    raw.execute("ALTER TABLE chunks DROP COLUMN context_text")
    raw.execute("ALTER TABLE chunks DROP COLUMN context_version")

    raw.execute("DROP TABLE chunks_fts")
    raw.execute(
        """CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id UNINDEXED, harness, record_kind UNINDEXED, title,
            artifact_name, git_branch, tool_names, text,
            tokenize = 'unicode61 remove_diacritics 2')"""
    )
    raw.execute(
        """INSERT INTO chunks_fts (
            rowid, chunk_id, harness, record_kind, title, artifact_name,
            git_branch, tool_names, text)
        SELECT rowid, chunk_id, harness, record_kind, title, artifact_name,
            git_branch, tool_names_json, text FROM chunks"""
    )
    raw.commit()
    raw.close()

    with ProjectCatalog(proj_dir, eval_set.project_slug) as catalog:
        assert catalog.get_meta("schema_version") == SCHEMA_VERSION
        cols = {
            r[1]
            for r in catalog.con.execute("PRAGMA table_info(chunks)").fetchall()
        }
        assert {"context_text", "context_version"} <= cols
        fts_cols = {
            r[1]
            for r in catalog.con.execute(
                "PRAGMA table_info(chunks_fts)"
            ).fetchall()
        }
        assert "context" in fts_cols

        assert catalog.stats()["chunk_count"] == 10
    hits = HybridRetriever(cfg).search(
        eval_set.project_slug, "pyrefly", SearchFilters(), limit=5, mode="fts5"
    )
    assert {h.chunk_id for h in hits} == {"eval-c1", "eval-c2"}


def test_context_only_change_records_changelog_upsert(tmp_path: Path) -> None:
    from session_rag.models import SessionRecord

    cfg = AppConfig(store_dir=tmp_path / "store")
    proj_dir = cfg.project_dir("eval-ctx")
    session = SessionRecord(
        session_uid="muse:default:s1",
        harness="muse",
        profile="default",
        session_id="s1",
        record_kind="transcript",
        source_path="eval://x",
        project_slug="eval-ctx",
    )
    with ProjectCatalog(proj_dir, "eval-ctx") as catalog:
        catalog.upsert_session(
            session, [_chunk("c1", "body", session_uid=session.session_uid)]
        )
        seq1 = catalog.latest_changelog_seq()
        catalog.upsert_session(
            session, [_chunk("c1", "body", session_uid=session.session_uid)]
        )
        assert catalog.latest_changelog_seq() == seq1
        enriched = _chunk("c1", "body", session_uid=session.session_uid)
        enriched.context_text = "situating ctx"
        enriched.context_version = "v1"
        catalog.upsert_session(session, [enriched])
        assert catalog.latest_changelog_seq() > seq1
        entries = catalog.get_changes(since_seq=0)
        assert entries[-1].op == "upsert"
        assert entries[-1].chunk is not None
        assert entries[-1].chunk["context_text"] == "situating ctx"


def test_qdrant_payload_carries_context_version() -> None:
    chunk = _chunk("c1", "body")
    chunk.context_version = "abc123"
    assert chunk_to_qdrant_payload(chunk)["context_version"] == "abc123"
    as_dict = {
        "chunk_id": "c",
        "project_slug": "p",
        "harness": "muse",
        "profile": "default",
        "record_kind": "transcript",
    }
    assert chunk_to_qdrant_payload(as_dict)["context_version"] is None


def test_load_owner_contexts_rejects_bad_owner(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    with (
        ProjectCatalog(cfg.project_dir("eval-ctx"), "eval-ctx") as catalog,
        pytest.raises(ValueError, match="Invalid owner column"),
    ):
        catalog.load_owner_contexts("chunk_id", "x")


def _run_v2(tmp_path: Path, include_context: bool) -> EvalReport:
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("context_keys_v1")
    build_eval_catalog(eval_set, cfg, include_context=include_context)
    retriever = HybridRetriever(cfg)

    def retrieve(
        query: str, filters: SearchFilters, limit: int, mode: str | None
    ) -> list[str]:
        return [
            h.chunk_id
            for h in retriever.search(
                eval_set.project_slug, query, filters, limit=limit, mode=mode
            )
        ]

    return run_eval(
        retrieve, eval_set, k_values=(5,), limit=10, default_mode="fts5"
    )


def test_context_keys_eval_delta(tmp_path: Path) -> None:
    enriched = _run_v2(tmp_path / "enriched", include_context=True)
    stripped = _run_v2(tmp_path / "stripped", include_context=False)
    assert enriched.mean_recall[5] == pytest.approx(1.0)
    assert enriched.mean_ndcg[5] == pytest.approx(1.0)

    assert stripped.mean_recall[5] == pytest.approx(0.25)
    assert enriched.mean_recall[5] > stripped.mean_recall[5]


def test_exports_carry_context_columns(tmp_path: Path) -> None:
    assert EXPORT_SCHEMA_VERSION == 2
    assert "context_text" in PARQUET_SCHEMA.names
    assert "context_version" in PARQUET_SCHEMA.names
    cfg = AppConfig(store_dir=tmp_path / "store")
    eval_set = load_eval_set("context_keys_v1")
    proj_dir = build_eval_catalog(eval_set, cfg)
    with ProjectCatalog(proj_dir, eval_set.project_slug) as catalog:
        manifest = export_project(catalog, formats=("jsonl", "parquet"))
    assert manifest["files"]["jsonl"]["sha256"]
    assert manifest["schema_version"] == EXPORT_SCHEMA_VERSION == 2
    rows = [
        json.loads(line)
        for line in (proj_dir / "exports" / "chunks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    g1 = next(r for r in rows if r["chunk_id"] == "eval-g1")
    assert g1["context_text"].startswith("SQLite concurrent-ingestion")
    assert g1["context_version"] == "fixture-v1"
    import pyarrow.parquet as pq

    table = pq.read_table(str(proj_dir / "exports" / "chunks.parquet"))
    assert "context_text" in table.schema.names
    assert table.num_rows == 5


def test_pipeline_enriches_and_reuses(tmp_path: Path, monkeypatch) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.enrichment.enabled = True
    cfg.enrichment.model = "test-model"
    fake = _FakeChat()

    class _FakeClientFactory:
        def __init__(self, _cfg) -> None:
            pass

        def __enter__(self):
            return fake

        def __exit__(self, *args: Any):
            return False

    monkeypatch.setattr(
        "session_rag.pipeline.OpenAIChatClient", _FakeClientFactory
    )
    pipeline = SyncPipeline(cfg)
    report = SyncReport()
    with ProjectCatalog(cfg.project_dir("eval-p"), "eval-p") as catalog:
        chunks = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
        pipeline._maybe_enrich_owner_chunks(
            catalog, "session_uid", "s", "T", chunks, report
        )
        assert report.chunks_enriched == 2
        assert all(
            c.context_version == cfg.enrichment.context_version()
            for c in chunks
        )
        catalog.upsert_session(
            SessionRecord(
                session_uid="s",
                harness="muse",
                profile="default",
                session_id="s",
                record_kind="transcript",
                source_path="eval://x",
                project_slug="eval-p",
            ),
            chunks,
        )

        calls_before = len(fake.calls)
        report2 = SyncReport()
        fresh = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
        pipeline._maybe_enrich_owner_chunks(
            catalog, "session_uid", "s", "T", fresh, report2
        )
        assert report2.chunks_enriched == 0
        assert len(fake.calls) == calls_before
        assert fresh[0].context_text == chunks[0].context_text


def test_pipeline_enrichment_failure_warns(tmp_path: Path, monkeypatch) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.enrichment.enabled = True
    cfg.enrichment.model = "test-model"

    class _BoomFactory:
        def __init__(self, _cfg) -> None:
            raise EnrichmentConfigError("no key")

    monkeypatch.setattr("session_rag.pipeline.OpenAIChatClient", _BoomFactory)
    pipeline = SyncPipeline(cfg)
    report = SyncReport()
    with ProjectCatalog(cfg.project_dir("eval-p"), "eval-p") as catalog:
        chunks = [_chunk("c1", "alpha")]
        pipeline._maybe_enrich_owner_chunks(
            catalog, "session_uid", "s", "T", chunks, report
        )
        assert report.chunks_enriched == 0
        assert any("enrichment failed" in w for w in report.warnings)
        assert chunks[0].context_text == ""


def test_pipeline_enrichment_disabled_is_noop(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    assert cfg.enrichment.enabled is False
    pipeline = SyncPipeline(cfg)
    report = SyncReport()
    with ProjectCatalog(cfg.project_dir("eval-p"), "eval-p") as catalog:
        chunks = [_chunk("c1", "alpha")]
        pipeline._maybe_enrich_owner_chunks(
            catalog, "session_uid", "s", "T", chunks, report
        )
        assert report.chunks_enriched == 0
        assert report.warnings == []
        assert chunks[0].context_text == ""


def test_enrichment_config_parses_and_validates(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[enrichment]\nenabled = true\nmodel = "gpt-4o-mini"\n'
        'base_url = "https://api.openai.com/v1"\nmax_context_tokens = 80\n',
        encoding="utf-8",
    )
    cfg = load_config(config_path=cfg_file, store_dir=tmp_path / "store")
    assert cfg.enrichment.enabled is True
    assert cfg.enrichment.model == "gpt-4o-mini"
    assert cfg.enrichment.max_context_tokens == 80
    bad = tmp_path / "bad.toml"
    bad.write_text("[enrichment]\nenabled = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="enrichment.model is required"):
        load_config(config_path=bad, store_dir=tmp_path / "s2")
