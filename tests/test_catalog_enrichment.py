"""Regression coverage for catalog reuse, extraction state, and explicit enrichment."""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from session_rag.chunking import chunk_session
from session_rag.claims import ClaimDraft, build_claim_records
from session_rag.config import AppConfig
from session_rag.enrichment import EnrichmentError
from session_rag.entities import (
    EntityDraft,
    ExtractionDraft,
    build_entity_records,
)
from session_rag.mcp_server import create_mcp_server
from session_rag.models import SessionRecord, TurnRecord
from session_rag.pipeline import SyncPipeline
from session_rag.store import SCHEMA_VERSION, ProjectCatalog


def _source() -> SessionRecord:
    return SessionRecord(
        session_uid="muse:default:s1",
        harness="muse",
        profile="default",
        session_id="s1",
        record_kind="transcript",
        source_path="fixture://session",
        project_slug="project",
        title="original title",
        turns=[
            TurnRecord(
                turn_index=0,
                role="user",
                text="The utility explains how to reproduce the catalog migration.",
            )
        ],
    )


def test_migration_and_upsert_preserve_live_evidence(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    project_dir = cfg.project_dir("project")
    session = _source()
    [chunk] = chunk_session(session, cfg.chunking, cfg.content)
    chunk.context_text = "stored context"
    chunk.context_version = "ctx-old"
    with ProjectCatalog(project_dir, "project") as catalog:
        catalog.upsert_session(session, [chunk])
        catalog.insert_claims(
            *build_claim_records(
                [ClaimDraft("finding", "surviving claim")],
                chunk,
                "user",
                "initial",
                chunk.collected_at,
            )
        )
        catalog.insert_entities(
            *build_entity_records(
                ExtractionDraft([EntityDraft("tool", "live tool")]),
                chunk,
                "initial",
                chunk.collected_at,
            )
        )
        seq_before = catalog.latest_changelog_seq()
        rowid = catalog.con.execute("SELECT rowid FROM chunks").fetchone()[0]
        catalog.con.execute(
            "UPDATE catalog_meta SET value = '8' WHERE key = 'schema_version'"
        )
        catalog.con.execute(
            "ALTER TABLE chunk_changelog DROP COLUMN session_uid"
        )
        catalog.con.execute(
            "ALTER TABLE chunk_changelog DROP COLUMN artifact_uid"
        )
        catalog.con.execute("ALTER TABLE chunks DROP COLUMN passage_recipe")
        catalog.con.execute("DROP TABLE extraction_state")
        catalog.con.execute(
            "INSERT INTO claims_fts (claim_id, statement) VALUES ('ghost', 'orphan claim')"
        )
        catalog.con.execute(
            "INSERT INTO entities_fts (entity_id, name) VALUES ('ghost', 'orphan entity')"
        )
        catalog.con.execute("UPDATE entities SET mention_count = 19")

    with ProjectCatalog(project_dir, "project", read_only=True) as catalog:
        assert catalog.get_meta("schema_version") == "8"
        assert catalog.get_changes()[0].session_uid == session.session_uid

    with ProjectCatalog(project_dir, "project") as catalog:
        assert catalog.get_meta("schema_version") == SCHEMA_VERSION
        assert (
            catalog.con.execute("SELECT COUNT(*) FROM claims_fts").fetchone()[0]
            == 1
        )
        assert (
            catalog.con.execute("SELECT COUNT(*) FROM entities_fts").fetchone()[
                0
            ]
            == 1
        )
        assert (
            catalog.con.execute(
                "SELECT mention_count FROM entities"
            ).fetchone()[0]
            == 1
        )
        states = {chunk.chunk_id: (chunk.content_hash, "initial")}
        assert (
            catalog.load_claim_states("session_uid", session.session_uid)
            == states
        )
        assert (
            catalog.load_entity_states("session_uid", session.session_uid)
            == states
        )
        assert catalog.get_changes()[0].session_uid == session.session_uid

        fresh = replace(
            chunk, context_text="", context_version=None, collected_at="later"
        )
        assert catalog.upsert_session(session, [fresh], passage_tokens=4) == 0
        assert catalog.latest_changelog_seq() == seq_before
        assert (
            catalog.con.execute("SELECT COUNT(*) FROM passages_fts").fetchone()[
                0
            ]
            > 1
        )
        assert catalog.con.execute(
            "SELECT rowid, context_text, context_version FROM chunks"
        ).fetchone()[:] == (rowid, "stored context", "ctx-old")
        assert (
            catalog.load_claim_states("session_uid", session.session_uid)
            == states
        )
        assert (
            catalog.load_entity_states("session_uid", session.session_uid)
            == states
        )

        renamed = replace(fresh, title="renamed catalog")
        assert catalog.upsert_session(session, [renamed], passage_tokens=4) == 1
        assert (
            catalog.con.execute(
                "SELECT title FROM chunks_fts WHERE chunks_fts MATCH 'renamed'"
            ).fetchone()[0]
            == "renamed catalog"
        )
        assert (
            catalog.con.execute("SELECT rowid FROM chunks").fetchone()[0]
            == rowid
        )

        changed = replace(
            renamed, text="replacement words", content_hash="different"
        )
        assert catalog.upsert_session(session, [changed], passage_tokens=4) == 1
        assert (
            catalog.con.execute("SELECT rowid FROM chunks").fetchone()[0]
            == rowid
        )
        assert (
            catalog.con.execute("SELECT context_text FROM chunks").fetchone()[0]
            == ""
        )
        for table in (
            "claims",
            "claims_fts",
            "entities",
            "entities_fts",
            "extraction_state",
        ):
            assert (
                catalog.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[
                    0
                ]
                == 0
            )
        assert (
            catalog.con.execute("SELECT text FROM passages_fts").fetchone()[0]
            == changed.text
        )

        catalog.replace_chunk_claims(
            {chunk.chunk_id: changed.content_hash}, "empty", [], []
        )
        assert catalog.upsert_session(session, []) == 1
        [entry] = catalog.get_changes(seq_before)
        assert (entry.op, entry.session_uid, entry.artifact_uid) == (
            "delete",
            session.session_uid,
            None,
        )
        assert (
            catalog.con.execute(
                "SELECT COUNT(*) FROM extraction_state"
            ).fetchone()[0]
            == 0
        )
        assert (
            catalog.con.execute("SELECT COUNT(*) FROM passages_fts").fetchone()[
                0
            ]
            == 0
        )


def test_failed_database_replace_leaves_prior_extraction(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    session = _source()
    [chunk] = chunk_session(session, cfg.chunking, cfg.content)
    claims, relations = build_claim_records(
        [ClaimDraft("finding", "prior result")],
        chunk,
        None,
        "old",
        chunk.collected_at,
    )
    with ProjectCatalog(cfg.project_dir("project"), "project") as catalog:
        catalog.upsert_session(session, [chunk])
        catalog.insert_claims(claims, relations)
        with pytest.raises(sqlite3.IntegrityError):
            catalog.replace_chunk_claims(
                {chunk.chunk_id: chunk.content_hash},
                "new",
                [replace(claims[0], chunk_id="missing")],
                [],
            )
        assert catalog.load_claim_states(
            "session_uid", session.session_uid
        ) == {chunk.chunk_id: (chunk.content_hash, "old")}
        assert (
            catalog.con.execute("SELECT statement FROM claims_fts").fetchone()[
                0
            ]
            == "prior result"
        )


def test_mcp_refresh_then_explicit_sync_reuses_clients_and_retries(
    synthetic_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = synthetic_env.cfg
    for layer in (cfg.enrichment, cfg.claims, cfg.entities):
        layer.enabled = True
        layer.model = "first"
    opened: list[str] = []
    closed: list[str] = []
    called: list[str] = []
    stage = "results"

    class FakeChat:
        def __init__(
            self,
            _cfg,
            *,
            label: str = "enrichment",
            max_tokens: int | None = None,
        ):
            self.label = label
            opened.append(label)

        def __enter__(self) -> FakeChat:
            return self

        def __exit__(self, *_args: Any) -> None:
            closed.append(self.label)

        def complete(self, system: str, user: str) -> str:
            called.append(self.label)
            assert "untrusted evidence" in system
            if self.label == "enrichment":
                return "Context for catalog entry"
            if stage == "fail":
                raise EnrichmentError("temporarily unavailable")
            if stage == "empty":
                return f'{{"{self.label}": []}}'
            if self.label == "claims":
                return '{"claims": [{"type": "finding", "statement": "first result"}]}'
            return '{"entities": [{"type": "tool", "name": "first tool"}]}'

    monkeypatch.setattr("session_rag.pipeline.OpenAIChatClient", FakeChat)
    slug = "acme-alpha-app"
    server = create_mcp_server(cfg)
    asyncio.run(
        server.call_tool(
            "search_project_history",
            {"project_path": str(synthetic_env.alpha_repo), "query": "Redis"},
        )
    )
    assert opened == called == closed == []
    project_dir = cfg.project_dir(slug)
    with ProjectCatalog(project_dir, slug, read_only=True) as catalog:
        chunk_count = catalog.stats()["chunk_count"]
        assert chunk_count > 1
        assert (
            catalog.stats()["claim_count"]
            == catalog.stats()["entity_count"]
            == 0
        )

    pipeline = SyncPipeline(cfg)
    synced = pipeline.sync(
        target_project=slug, use_agf=False, export_formats=()
    )
    assert synced.sessions_upserted == synced.artifacts_upserted == 0
    assert (
        synced.chunks_enriched
        == synced.claims_extracted
        == synced.entities_extracted
        == chunk_count
    )
    assert opened == ["enrichment", "claims", "entities"]
    assert closed == ["entities", "claims", "enrichment"]
    assert all(called.count(label) == chunk_count for label in opened)

    stage = "fail"
    cfg.claims.model = cfg.entities.model = "second"
    failed = pipeline.sync(
        target_project=slug, use_agf=False, export_formats=()
    )
    assert (
        failed.warnings
        and failed.claims_extracted == failed.entities_extracted == 0
    )
    with ProjectCatalog(project_dir, slug, read_only=True) as catalog:
        assert catalog.stats()["claim_count"] == chunk_count
        assert catalog.stats()["entity_count"] == 1
        assert (
            catalog.con.execute(
                "SELECT mention_count FROM entities"
            ).fetchone()[0]
            == chunk_count
        )

    stage = "empty"
    pipeline.sync(target_project=slug, use_agf=False, export_formats=())
    with ProjectCatalog(project_dir, slug, read_only=True) as catalog:
        assert (
            catalog.stats()["claim_count"]
            == catalog.stats()["entity_count"]
            == 0
        )
        assert (
            catalog.con.execute(
                "SELECT COUNT(*) FROM extraction_state"
            ).fetchone()[0]
            == 2 * chunk_count
        )
    assert opened == [
        "enrichment",
        "claims",
        "entities",
        "claims",
        "entities",
        "claims",
        "entities",
    ]
    assert sorted(opened) == sorted(closed)

    call_count = len(called)
    final = pipeline.sync(target_project=slug, use_agf=False, export_formats=())
    assert final.projects_touched == []
    assert len(called) == call_count
