"""Tests for the historical claims index: parsing, extraction, storage, search."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from session_rag.claims import (
    CLAIM_PROMPT_VERSION,
    ClaimDraft,
    ClaimExtractionError,
    ClaimExtractor,
    build_claim_records,
    build_claims_prompt,
    chunk_speaker_role,
    claim_id_for,
    parse_claims_response,
    relation_id_for,
)
from session_rag.config import AppConfig, ClaimsConfig, load_config
from session_rag.enrichment import EnrichmentError
from session_rag.mcp_server import create_mcp_server
from session_rag.models import ChunkRecord, SessionRecord, TurnRecord
from session_rag.retriever import ProjectReader
from session_rag.store import SCHEMA_VERSION, ProjectCatalog

SLUG = "eval-claims"


class _FakeClient:
    def __init__(self, responses: list[str] | Exception) -> None:
        self.responses = responses
        self.calls = 0
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        self.prompts.append(user)
        if isinstance(self.responses, Exception):
            raise self.responses
        if isinstance(self.responses, list):
            return self.responses[min(self.calls - 1, len(self.responses) - 1)]
        return self.responses

    def close(self) -> None:
        pass


def _chunk(
    chunk_id: str = "c1", text: str = "we decided quokka"
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        session_uid="muse:default:s1",
        artifact_uid=None,
        project_slug=SLUG,
        project_root="",
        project_name=SLUG,
        raw_workspace_path=None,
        worktree=None,
        text=text,
        content_hash="h1",
        token_count=3,
        char_count=len(text),
        chunk_index=0,
        total_chunks=1,
        record_kind="transcript",
        harness="muse",
        profile="default",
        session_id="s1",
        parent_session_id=None,
        is_subagent=False,
        agent_role=None,
        title="T",
        git_branch=None,
        model=None,
        source_path="eval://claims",
        artifact_name=None,
        turn_start=0,
        turn_end=1,
        timestamp_start="2026-11-01T00:00:00Z",
        timestamp_end="2026-11-01T01:00:00Z",
        has_thinking=False,
        has_tool_calls=False,
        tool_names=[],
        redaction_count=0,
        collected_at="2026-01-01T00:00:00Z",
    )


def test_parse_claims_response_validates() -> None:
    raw = json.dumps(
        {
            "claims": [
                {
                    "type": "decision",
                    "statement": "Adopt quokka widget",
                    "event_at": "2026-10-15T00:00:00Z",
                    "confidence": 0.9,
                    "relates_to": [
                        {
                            "relation": "supersedes",
                            "target": 1,
                            "confidence": 0.5,
                        }
                    ],
                },
                {"type": "proposal", "statement": "Try quokka first"},
                {"type": "bogus", "statement": "dropped"},
                {"type": "finding", "statement": "  "},
                {
                    "type": "observation",
                    "statement": "kept",
                    "event_at": "someday",
                },
                {
                    "type": "failure",
                    "statement": "broke",
                    "confidence": 7,
                    "relates_to": [
                        {"relation": "nope", "target": 0},
                        {"relation": "confirms", "target": 99},
                        {"relation": "confirms", "target": 4},
                        {"relation": "supersedes", "target": 2},
                        {"relation": "supersedes", "target": True},
                        {"relation": "supersedes", "target": 5},
                    ],
                },
            ]
        }
    )
    drafts = parse_claims_response(raw, 10)
    assert [d.claim_type for d in drafts] == [
        "decision",
        "proposal",
        "observation",
        "failure",
    ]
    assert drafts[0].event_at == "2026-10-15T00:00:00Z"
    assert drafts[0].relates_to == [("supersedes", 1, 0.5)]
    assert drafts[2].event_at is None
    assert drafts[3].confidence == 1.0
    assert drafts[3].relates_to == [("confirms", 2, None)]
    bare = parse_claims_response('[{"type": "finding", "statement": "x"}]', 5)
    assert len(bare) == 1
    assert parse_claims_response('{"claims": []}', 5) == []
    with pytest.raises(ClaimExtractionError, match="valid JSON"):
        parse_claims_response("not json", 5)
    with pytest.raises(ClaimExtractionError, match="no 'claims' list"):
        parse_claims_response('{"other": 1}', 5)
    capped = parse_claims_response(raw, 2)
    assert len(capped) == 2


def test_ids_are_deterministic() -> None:
    assert claim_id_for("c", 0, "decision", "s") == claim_id_for(
        "c", 0, "decision", "s"
    )
    assert claim_id_for("c", 0, "decision", "s") != claim_id_for(
        "c", 1, "decision", "s"
    )
    assert relation_id_for("a", "confirms", "b") == relation_id_for(
        "a", "confirms", "b"
    )


def test_chunk_speaker_role() -> None:
    chunk = _chunk()
    assert chunk_speaker_role(chunk, {0: "user", 1: "user"}) == "user"
    assert chunk_speaker_role(chunk, {0: "user", 1: "assistant"}) == "mixed"
    assert chunk_speaker_role(chunk, {}) is None
    chunk.turn_start = None
    assert chunk_speaker_role(chunk, {0: "user"}) is None


def test_build_claim_records_copies_provenance() -> None:
    chunk = _chunk()
    drafts = [
        ClaimDraft(
            "proposal",
            "Try quokka",
            None,
            0.8,
            [("confirms", 9, None), ("confirms", 0, None)],
        ),
        ClaimDraft(
            "decision",
            "Adopt quokka",
            "2026-10-15T00:00:00Z",
            0.9,
            [("supersedes", 0, 0.4)],
        ),
    ]
    claims, relations = build_claim_records(
        drafts, chunk, "mixed", "v1", "2026-01-02T00:00:00Z"
    )
    assert [c.claim_type for c in claims] == ["proposal", "decision"]
    assert claims[1].recorded_start == "2026-11-01T00:00:00Z"
    assert claims[1].event_at == "2026-10-15T00:00:00Z"
    assert claims[1].speaker_role == "mixed"
    assert claims[1].turn_start == 0 and claims[1].turn_end == 1
    assert claims[1].extractor_version == "v1"
    assert len(relations) == 1
    assert relations[0].relation == "supersedes"
    assert relations[0].source_claim_id == claims[1].claim_id
    assert relations[0].target_claim_id == claims[0].claim_id
    assert relations[0].chunk_id == "c1"


def test_prompt_names_closed_vocabularies() -> None:
    prompt = build_claims_prompt("T", "passage", 3)
    assert "rejected_alternative" in prompt
    assert "supersedes" in prompt
    assert CLAIM_PROMPT_VERSION == 2


def _claims_cfg() -> ClaimsConfig:
    return ClaimsConfig(enabled=True, model="fake-model")


def test_extractor_reuses_matching_stored_claims() -> None:
    client = _FakeClient('{"claims": []}')
    extractor = ClaimExtractor(_claims_cfg(), client)
    chunk = _chunk()
    stored = {"c1": ("h1", extractor.version)}
    claims, relations, ids, extracted, failed = extractor.extract_owner_claims(
        [chunk],
        title="T",
        speakers={"c1": "user"},
        stored=stored,
        collected_at="2026-01-02T00:00:00Z",
    )
    assert client.calls == 0
    assert (claims, relations, ids, extracted, failed) == ([], [], [], 0, 0)


def test_extractor_failure_does_not_report_success() -> None:
    client = _FakeClient(EnrichmentError("boom"))
    extractor = ClaimExtractor(_claims_cfg(), client)
    claims, relations, ids, extracted, failed = extractor.extract_owner_claims(
        [_chunk()],
        title="T",
        speakers={},
        stored={},
        collected_at="2026-01-02T00:00:00Z",
    )
    assert (claims, relations, ids, extracted, failed) == ([], [], [], 0, 1)


def test_extractor_version_drift_triggers_regen() -> None:
    client = _FakeClient('{"claims": [{"type": "finding", "statement": "x"}]}')
    extractor = ClaimExtractor(_claims_cfg(), client)
    _, _, ids, extracted, _ = extractor.extract_owner_claims(
        [_chunk()],
        title="T",
        speakers={},
        stored={"c1": ("h1", "old-version")},
        collected_at="2026-01-02T00:00:00Z",
    )
    assert client.calls == 1
    assert (ids, extracted) == (["c1"], 1)


def _seed_claims(tmp_path: Path) -> tuple[AppConfig, str]:
    cfg = AppConfig(store_dir=tmp_path / "store")
    session = SessionRecord(
        session_uid="muse:default:s1",
        harness="muse",
        profile="default",
        session_id="s1",
        record_kind="transcript",
        source_path="eval://claims",
        project_slug=SLUG,
        title="quokka history",
        turns=[
            TurnRecord(
                turn_index=0, role="user", text="should we adopt quokka widget"
            ),
            TurnRecord(
                turn_index=1,
                role="assistant",
                text="yes, quokka widget approved",
            ),
        ],
    )
    chunk = _chunk()
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        assert catalog.get_meta("schema_version") == SCHEMA_VERSION
        catalog.upsert_session(session, [chunk])
        drafts = parse_claims_response(
            json.dumps(
                {
                    "claims": [
                        {
                            "type": "proposal",
                            "statement": "propose quokka widget adoption",
                        },
                        {
                            "type": "decision",
                            "statement": "approve quokka widget for production",
                            "event_at": "2026-10-15T00:00:00Z",
                            "confidence": 0.9,
                            "relates_to": [
                                {"relation": "supersedes", "target": 0}
                            ],
                        },
                    ]
                }
            ),
            5,
        )
        claims, relations = build_claim_records(
            drafts, chunk, "mixed", "test-v1", chunk.collected_at
        )
        catalog.insert_claims(claims, relations)
    return cfg, SLUG


def test_search_claims_returns_provenance_and_relations(tmp_path: Path) -> None:
    cfg, slug = _seed_claims(tmp_path)
    resolved, found = ProjectReader(cfg).search_claims(slug, "quokka widget")
    assert resolved["project_slug"] == slug
    assert {c["claim_type"] for c in found} == {"proposal", "decision"}
    decision = next(c for c in found if c["claim_type"] == "decision")
    assert decision["uri"] == f"session-rag://{slug}/chunks/c1"
    assert (
        decision["turns_uri"]
        == f"session-rag://{slug}/sessions/muse:default:s1/turns/0-1"
    )
    assert decision["event_at"] == "2026-10-15T00:00:00Z"
    assert decision["recorded_start"] == "2026-11-01T00:00:00Z"
    assert decision["speaker_role"] == "mixed"
    assert decision["confidence"] == 0.9
    assert decision["extractor_version"] == "test-v1"
    assert decision["relations"] == [
        {
            "direction": "out",
            "relation": "supersedes",
            "claim_id": decision["relations"][0]["claim_id"],
            "confidence": None,
        }
    ]
    proposal = next(c for c in found if c["claim_type"] == "proposal")
    assert [(r["direction"], r["relation"]) for r in proposal["relations"]] == [
        ("in", "supersedes")
    ]
    _, only_decisions = ProjectReader(cfg).search_claims(
        slug, "quokka", claim_types=["decision"]
    )
    assert [c["claim_type"] for c in only_decisions] == ["decision"]
    _, by_session = ProjectReader(cfg).search_claims(
        slug, "quokka", session_uid="muse:default:s1"
    )
    assert len(by_session) == 2
    _, none_session = ProjectReader(cfg).search_claims(
        slug, "quokka", session_uid="ghost"
    )
    assert none_session == []
    _, empty = ProjectReader(cfg).search_claims(slug, "   ")
    assert empty == []


def test_delete_chunk_claims_clears_rows_fts_relations(tmp_path: Path) -> None:
    cfg, slug = _seed_claims(tmp_path)
    with ProjectCatalog(cfg.project_dir(slug), slug) as catalog:
        assert catalog.stats()["claim_count"] == 2
        states = catalog.load_claim_states("session_uid", "muse:default:s1")
        assert states == {"c1": ("h1", "test-v1")}
        catalog.delete_chunk_claims(["c1"])
        assert catalog.stats()["claim_count"] == 0
        assert catalog.stats()["claim_relation_count"] == 0
    _, found = ProjectReader(cfg).search_claims(slug, "quokka")
    assert found == []


def test_mcp_search_claims(tmp_path: Path) -> None:
    cfg, slug = _seed_claims(tmp_path)
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> tuple[dict, Any]:
        ok = await server.call_tool(
            "search_claims", {"query": "quokka widget", "project_path": slug}
        )
        return ok, None

    result, _ = asyncio.run(_run())
    structured = getattr(result, "structured_content", None)
    data = (
        structured["data"]
        if structured
        else json.loads(result.content[0].text)["data"]
    )
    assert data["claim_count"] == 2

    async def _run_bad() -> None:
        import pytest as _pytest

        with _pytest.raises(Exception, match="claim_types"):
            await server.call_tool(
                "search_claims",
                {
                    "query": "quokka",
                    "project_path": slug,
                    "claim_types": ["bogus"],
                },
            )

    asyncio.run(_run_bad())


def test_pipeline_extracts_with_fake_client(
    tmp_path: Path, monkeypatch
) -> None:
    from session_rag import pipeline as pipeline_module
    from session_rag.pipeline import SyncPipeline

    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.claims.enabled = True
    cfg.claims.model = "fake-model"
    session = SessionRecord(
        session_uid="muse:default:p1",
        harness="muse",
        profile="default",
        session_id="p1",
        record_kind="transcript",
        source_path="eval://claims",
        project_slug=SLUG,
        title="T",
        turns=[TurnRecord(turn_index=0, role="user", text="quokka proposal")],
    )
    chunk = _chunk(chunk_id="pc1", text="propose quokka adoption")
    chunk.session_uid = session.session_uid
    chunk.session_id = "p1"
    chunk.turn_start = 0
    chunk.turn_end = 0
    created: dict[str, Any] = {}

    class _FakeChat:
        def __init__(self, cfg_inner, **kwargs):
            created["max_tokens"] = kwargs.get("max_tokens")
            created["label"] = kwargs.get("label")
            self.inner = _FakeClient(
                '{"claims": [{"type": "proposal", "statement": "propose quokka adoption"}]}'
            )

        def complete(self, system: str, user: str) -> str:
            return self.inner.complete(system, user)

        def close(self) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args: Any):
            self.close()

    monkeypatch.setattr(pipeline_module, "OpenAIChatClient", _FakeChat)
    pipe = SyncPipeline(cfg)
    from session_rag.pipeline import SyncReport

    report = SyncReport()
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(session, [chunk])
        pipe._maybe_extract_owner_claims(
            catalog,
            "session_uid",
            session.session_uid,
            {0: "user"},
            session.title,
            [chunk],
            report,
        )
        assert catalog.stats()["claim_count"] == 1
    assert created == {"max_tokens": 600, "label": "claims"}
    assert report.claims_extracted == 1
    assert report.warnings == []


def test_claims_config_parse_and_validate(tmp_path: Path) -> None:
    cfg_file = tmp_path / "claims.toml"
    cfg_file.write_text(
        '[claims]\nenabled = true\nmodel = "m"\nmax_claims_per_chunk = 3\n',
        encoding="utf-8",
    )
    cfg = load_config(config_path=cfg_file, store_dir=tmp_path / "store")
    assert cfg.claims.enabled is True
    assert cfg.claims.max_claims_per_chunk == 3
    assert len(cfg.claims.extractor_version()) == 12
    bad = tmp_path / "bad.toml"
    bad.write_text("[claims]\nenabled = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="claims.model"):
        load_config(config_path=bad, store_dir=tmp_path / "s1")
    bad2 = tmp_path / "bad2.toml"
    bad2.write_text("[claims]\nmax_claims_per_chunk = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_claims_per_chunk"):
        load_config(config_path=bad2, store_dir=tmp_path / "s2")
