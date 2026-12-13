"""Tests for the technical entity graph: parsing, extraction, storage, search."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from session_rag.config import AppConfig, EntitiesConfig, load_config
from session_rag.enrichment import EnrichmentError
from session_rag.entities import (
    ENTITY_PROMPT_VERSION,
    EntityExtractionError,
    EntityExtractor,
    build_entities_prompt,
    build_entity_records,
    entity_id_for,
    normalize_entity_name,
    parse_entities_response,
)
from session_rag.mcp_server import create_mcp_server
from session_rag.models import ChunkRecord, SearchFilters, SessionRecord
from session_rag.retriever import HybridRetriever, ProjectReader
from session_rag.store import SCHEMA_VERSION, ProjectCatalog

SLUG = "eval-entities"


class _FakeClient:
    def __init__(self, responses: list[str] | Exception) -> None:
        self.responses = responses
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        if isinstance(self.responses, Exception):
            raise self.responses
        if isinstance(self.responses, list):
            return self.responses[min(self.calls - 1, len(self.responses) - 1)]
        return self.responses

    def close(self) -> None:
        pass


def _chunk(
    chunk_id: str = "c1",
    text: str = "use Widget in store.py",
    uid: str = "muse:default:s1",
    sid: str = "s1",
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
        token_count=5,
        char_count=len(text),
        chunk_index=0,
        total_chunks=1,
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
        source_path="eval://entities",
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


def test_parse_entities_response_validates() -> None:
    raw = json.dumps(
        {
            "entities": [
                {
                    "type": "symbol",
                    "name": "Widget",
                    "description": "UI widget class",
                },
                {"type": "person", "name": "Ada"},
                {
                    "type": "file",
                    "name": "store.py",
                    "description": "state module",
                },
                {
                    "type": "symbol",
                    "name": "Widget",
                    "description": "dup dropped",
                },
                {"type": "tool", "name": "  "},
            ],
            "relations": [
                {
                    "source": 2,
                    "relation": "defines",
                    "target": 3,
                    "strength": 0.8,
                },
                {"source": 0, "relation": "uses", "target": 3},
                {"source": 0, "relation": "likes", "target": 2},
                {"source": 0, "relation": "uses", "target": 9},
                {"source": 2, "relation": "uses", "target": 1},
                {"source": False, "relation": "uses", "target": 2},
                {
                    "source": 0,
                    "relation": "related_to",
                    "target": 2,
                    "strength": 5,
                },
            ],
        }
    )
    draft = parse_entities_response(raw, 10, 10)
    assert [(e.entity_type, e.name) for e in draft.entities] == [
        ("symbol", "Widget"),
        ("file", "store.py"),
    ]
    assert [(r.source, r.relation, r.target) for r in draft.relations] == [
        (1, "defines", 0),
        (0, "related_to", 1),
    ]
    assert draft.relations[0].strength == 0.8
    assert draft.relations[1].strength == 1.0
    capped = parse_entities_response(raw, 1, 0)
    assert len(capped.entities) == 1
    assert capped.relations == []
    with pytest.raises(EntityExtractionError, match="valid JSON"):
        parse_entities_response("nope", 5, 5)
    with pytest.raises(EntityExtractionError, match="JSON object"):
        parse_entities_response("[]", 5, 5)
    with pytest.raises(EntityExtractionError, match="no 'entities' list"):
        parse_entities_response('{"entities": "x"}', 5, 5)


def test_normalize_and_ids() -> None:
    assert normalize_entity_name("  a   b ") == "a b"
    assert entity_id_for("symbol", "Widget") == entity_id_for(
        "symbol", "Widget"
    )
    assert entity_id_for("symbol", "Widget") != entity_id_for(
        "symbol", "widget"
    )
    assert entity_id_for("symbol", "Widget") != entity_id_for("file", "Widget")


def test_build_entity_records_maps_relations() -> None:
    draft = parse_entities_response(
        json.dumps(
            {
                "entities": [
                    {"type": "tool", "name": "pyrefly"},
                    {"type": "concept", "name": "type checking"},
                ],
                "relations": [{"source": 0, "relation": "uses", "target": 1}],
            }
        ),
        5,
        5,
    )
    entities, mentions, relations = build_entity_records(
        draft, _chunk(), "v1", "2026-01-02T00:00:00Z"
    )
    assert len(entities) == 2 and len(mentions) == 2
    assert all(
        m.chunk_id == "c1" and m.session_uid == "muse:default:s1"
        for m in mentions
    )
    assert len(relations) == 1
    assert relations[0].source_entity_id == entities[0].entity_id
    assert relations[0].target_entity_id == entities[1].entity_id
    assert relations[0].chunk_id == "c1"


def test_prompt_names_closed_vocabularies() -> None:
    prompt = build_entities_prompt("T", "passage", 3, 4)
    assert "symbol" in prompt and "depends_on" in prompt
    assert ENTITY_PROMPT_VERSION == 2


def _entities_cfg() -> EntitiesConfig:
    return EntitiesConfig(enabled=True, model="fake-model")


def test_extractor_reuse_failure_drift() -> None:
    client = _FakeClient(['{"entities": []}'])
    extractor = EntityExtractor(_entities_cfg(), client)
    chunk = _chunk()
    out = extractor.extract_owner_entities(
        [chunk],
        title="T",
        stored={"c1": ("h-c1", extractor.version)},
        collected_at="2026-01-02T00:00:00Z",
    )
    assert client.calls == 0
    assert out[3:] == ([], 0, 0)
    failing = EntityExtractor(
        _entities_cfg(), _FakeClient(EnrichmentError("boom"))
    )
    out = failing.extract_owner_entities(
        [chunk], title="T", stored={}, collected_at="2026-01-02T00:00:00Z"
    )
    assert out == ([], [], [], [], 0, 1)
    regen = EntityExtractor(_entities_cfg(), _FakeClient(['{"entities": []}']))
    out = regen.extract_owner_entities(
        [chunk],
        title="T",
        stored={"c1": ("h-c1", "old")},
        collected_at="2026-01-02T00:00:00Z",
    )
    assert out[3:] == (["c1"], 1, 0)


def _session(uid: str, sid: str) -> SessionRecord:
    return SessionRecord(
        session_uid=uid,
        harness="muse",
        profile="default",
        session_id=sid,
        record_kind="transcript",
        source_path="eval://entities",
        project_slug=SLUG,
        title=f"session {sid}",
    )


def _seed(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(store_dir=tmp_path / "store")
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        assert catalog.get_meta("schema_version") == SCHEMA_VERSION
        catalog.upsert_session(_session("muse:default:s1", "s1"), [_chunk()])
        chunk2 = _chunk(
            "c2", "Widget renders via pyrefly", "muse:default:s2", "s2"
        )
        catalog.upsert_session(_session("muse:default:s2", "s2"), [chunk2])
        draft = parse_entities_response(
            json.dumps(
                {
                    "entities": [
                        {
                            "type": "symbol",
                            "name": "Widget",
                            "description": "short",
                        },
                        {
                            "type": "file",
                            "name": "store.py",
                            "description": "state",
                        },
                    ],
                    "relations": [
                        {"source": 1, "relation": "defines", "target": 0}
                    ],
                }
            ),
            8,
            10,
        )
        built = build_entity_records(
            draft, _chunk(), "test-v1", "2026-01-02T00:00:00Z"
        )
        catalog.insert_entities(*built)
        draft2 = parse_entities_response(
            json.dumps(
                {
                    "entities": [
                        {
                            "type": "symbol",
                            "name": "Widget",
                            "description": "a much longer description of the Widget class",
                        }
                    ],
                    "relations": [],
                }
            ),
            8,
            10,
        )
        catalog.insert_entities(
            *build_entity_records(
                draft2, chunk2, "test-v1", "2026-01-02T00:00:00Z"
            )
        )
    return cfg


def test_search_entities_returns_mentions_and_relations(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    resolved, found = ProjectReader(cfg).search_entities(SLUG, "Widget")
    assert resolved["project_slug"] == SLUG
    assert [e["name"] for e in found] == ["Widget"]
    widget = found[0]
    assert widget["entity_type"] == "symbol"
    assert widget["mention_count"] == 2
    assert (
        widget["description"] == "a much longer description of the Widget class"
    )
    assert widget["mention_uris"] == [
        f"session-rag://{SLUG}/chunks/c1",
        f"session-rag://{SLUG}/chunks/c2",
    ]
    assert [(r["direction"], r["relation"]) for r in widget["relations"]] == [
        ("in", "defines")
    ]
    _, files = ProjectReader(cfg).search_entities(
        SLUG, "store", entity_types=["file"]
    )
    assert [e["name"] for e in files] == ["store.py"]
    _, none_type = ProjectReader(cfg).search_entities(
        SLUG, "Widget", entity_types=["tool"]
    )
    assert none_type == []
    _, empty = ProjectReader(cfg).search_entities(SLUG, "   ")
    assert empty == []


def test_delete_chunk_entities_prunes_orphans(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        assert catalog.stats()["entity_count"] == 2
        states = catalog.load_entity_states("session_uid", "muse:default:s1")
        assert states == {"c1": ("h-c1", "test-v1")}
        catalog.delete_chunk_entities(["c1"])
        assert catalog.stats()["entity_count"] == 1
        assert catalog.stats()["entity_relation_count"] == 0
        row = catalog.con.execute(
            "SELECT mention_count FROM entities"
        ).fetchone()
        assert int(row["mention_count"]) == 1
    _, found = ProjectReader(cfg).search_entities(SLUG, "store")
    assert found == []
    _, widget = ProjectReader(cfg).search_entities(SLUG, "Widget")
    assert widget[0]["mention_count"] == 1


def test_mcp_search_entities(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    server = create_mcp_server(cfg, auto_refresh=False)

    async def _run() -> dict[str, Any]:
        result = await server.call_tool(
            "search_entities", {"query": "Widget", "project_path": SLUG}
        )
        structured = getattr(result, "structured_content", None)
        if isinstance(structured, dict) and structured:
            return structured
        return json.loads(result.content[0].text)

    data = asyncio.run(_run())["data"]
    assert data["entity_count"] == 1
    assert data["entities"][0]["name"] == "Widget"

    async def _run_bad() -> None:
        with pytest.raises(Exception, match="entity_types"):
            await server.call_tool(
                "search_entities",
                {"query": "x", "project_path": SLUG, "entity_types": ["bogus"]},
            )

    asyncio.run(_run_bad())


def test_pipeline_extracts_with_fake_client(
    tmp_path: Path, monkeypatch
) -> None:
    from session_rag import pipeline as pipeline_module
    from session_rag.pipeline import SyncPipeline, SyncReport

    cfg = AppConfig(store_dir=tmp_path / "store")
    cfg.entities.enabled = True
    cfg.entities.model = "fake-model"
    created: dict[str, Any] = {}

    class _FakeChat:
        def __init__(self, cfg_inner, **kwargs):
            created["max_tokens"] = kwargs.get("max_tokens")
            created["label"] = kwargs.get("label")
            self.inner = _FakeClient(
                '{"entities": [{"type": "tool", "name": "pyrefly"}]}'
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
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        chunk = _chunk("pc1", "use Widget here", "muse:default:p1", "p1")
        catalog.upsert_session(_session("muse:default:p1", "p1"), [chunk])
        report = SyncReport()
        SyncPipeline(cfg)._maybe_extract_owner_entities(
            catalog, "session_uid", "muse:default:p1", "T", [chunk], report
        )
        assert catalog.stats()["entity_count"] == 1
    assert created == {"max_tokens": 800, "label": "entities"}
    assert report.entities_extracted == 1
    assert report.warnings == []


def test_entities_config_parse_and_validate(tmp_path: Path) -> None:
    cfg_file = tmp_path / "entities.toml"
    cfg_file.write_text(
        '[entities]\nenabled = true\nmodel = "m"\nmax_entities_per_chunk = 3\n',
        encoding="utf-8",
    )
    cfg = load_config(config_path=cfg_file, store_dir=tmp_path / "store")
    assert cfg.entities.enabled is True
    assert cfg.entities.max_entities_per_chunk == 3
    assert len(cfg.entities.extractor_version()) == 12
    bad = tmp_path / "bad.toml"
    bad.write_text("[entities]\nenabled = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="entities.model"):
        load_config(config_path=bad, store_dir=tmp_path / "s1")
    bad2 = tmp_path / "bad2.toml"
    bad2.write_text(
        "[entities]\nmax_entities_per_chunk = 0\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="max_entities_per_chunk"):
        load_config(config_path=bad2, store_dir=tmp_path / "s2")


def test_expansion_surfaces_entity_linked_chunks(tmp_path: Path) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        chunk_a = _chunk(
            "e1-c0",
            "quokka widget alpha mentions Widget",
            "muse:default:e1",
            "e1",
        )
        chunk_b = _chunk(
            "e2-c0",
            "totally disjoint vocabulary about Widget internals",
            "muse:default:e2",
            "e2",
        )
        catalog.upsert_session(_session("muse:default:e1", "e1"), [chunk_a])
        catalog.upsert_session(_session("muse:default:e2", "e2"), [chunk_b])
        for chunk, desc in (
            (chunk_a, "UI widget"),
            (chunk_b, "UI widget class internals"),
        ):
            draft = parse_entities_response(
                json.dumps(
                    {
                        "entities": [
                            {
                                "type": "symbol",
                                "name": "Widget",
                                "description": desc,
                            }
                        ]
                    }
                ),
                8,
                10,
            )
            catalog.insert_entities(
                *build_entity_records(
                    draft, chunk, "test-v1", chunk.collected_at
                )
            )
    plain = HybridRetriever(cfg).search(
        SLUG, "quokka widget", SearchFilters(), limit=10, mode="fts5"
    )
    assert {h.chunk_id for h in plain} == {"e1-c0"}
    expanded = HybridRetriever(cfg).search(
        SLUG,
        "quokka widget",
        SearchFilters(),
        limit=10,
        mode="fts5",
        expand_graph=True,
    )
    by_id = {h.chunk_id: h for h in expanded}
    assert by_id["e2-c0"].source == "graph"
