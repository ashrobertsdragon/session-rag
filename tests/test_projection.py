"""Tests for the read-only filesystem projection and entity evidence URIs."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from session_rag.claims import build_claim_records, parse_claims_response
from session_rag.cli import main as cli_main
from session_rag.config import AppConfig, ProjectMappingConfig
from session_rag.entities import (
    build_entity_records,
    entity_id_for,
    normalize_entity_name,
    parse_entities_response,
)
from session_rag.mcp_server import create_mcp_server
from session_rag.models import (
    ArtifactRecord,
    ChunkRecord,
    ProjectInfo,
    SessionRecord,
    ToolCallSummary,
    TurnRecord,
)
from session_rag.projection import project_filesystem, safe_filename
from session_rag.retriever import ProjectReader
from session_rag.store import ProjectCatalog, RegistryStore
from session_rag.uris import entities_uri, parse_evidence_uri

SLUG = "eval-projection"


def _chunk(
    chunk_id: str,
    text: str,
    uid: str | None = None,
    aid: str | None = None,
    sid: str | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        session_uid=uid,
        artifact_uid=aid,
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
        record_kind="transcript" if uid else "artifact",
        harness="muse" if uid else "codex",
        profile="default",
        session_id=sid,
        parent_session_id=None,
        is_subagent=False,
        agent_role=None,
        title=None,
        git_branch=None,
        model=None,
        source_path="eval://projection",
        artifact_name=None,
        turn_start=0,
        turn_end=0,
        timestamp_start=None,
        timestamp_end=None,
        has_thinking=False,
        has_tool_calls=False,
        tool_names=[],
        redaction_count=0,
        collected_at="2026-01-02T00:00:00Z",
    )


def _seed(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(store_dir=tmp_path / "store")
    session_a = SessionRecord(
        session_uid="muse:default:s1",
        harness="muse",
        profile="default",
        session_id="s1",
        record_kind="transcript",
        source_path="eval://projection",
        project_slug=SLUG,
        title="widget work",
        git_branch="feat/widget",
        turns=[
            TurnRecord(turn_index=0, role="user", text="add Widget to store"),
            TurnRecord(
                turn_index=1,
                role="assistant",
                text="Widget added",
                thinking="check store.py first",
                tool_calls=[
                    ToolCallSummary(tool_name="Edit", target="store.py")
                ],
            ),
            TurnRecord(turn_index=2, role="user", text="thanks"),
        ],
    )
    session_b = SessionRecord(
        session_uid="codex:default:s2",
        harness="codex",
        profile="default",
        session_id="s2",
        record_kind="transcript",
        source_path="eval://projection",
        project_slug=SLUG,
        title="widget followup",
        git_branch="feat/widget",
        turns=[
            TurnRecord(turn_index=0, role="user", text="polish Widget docs")
        ],
    )
    artifact = ArtifactRecord(
        artifact_uid="muse:default:plan/notes.md",
        harness="muse",
        profile="default",
        record_kind="artifact",
        source_path="eval://projection",
        artifact_name="notes.md",
        project_slug=SLUG,
        title="Widget plan",
        summary="plan summary",
        updated_at="2026-01-03T00:00:00Z",
        content="# Widget plan\n\nShip the Widget.",
    )
    chunk_a = _chunk(
        "pc1", "add Widget to store", uid="muse:default:s1", sid="s1"
    )
    chunk_b = _chunk(
        "pc2", "polish Widget docs", uid="codex:default:s2", sid="s2"
    )
    chunk_art = _chunk(
        "ac1", "Ship the Widget.", aid="muse:default:plan/notes.md"
    )
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as catalog:
        catalog.upsert_session(session_a, [chunk_a])
        catalog.upsert_session(session_b, [chunk_b])
        catalog.upsert_artifact(artifact, [chunk_art])
        assert catalog.rebuild_topics() == 1
        drafts = parse_claims_response(
            json.dumps(
                {"claims": [{"type": "decision", "statement": "ship Widget"}]}
            ),
            5,
        )
        claims, relations = build_claim_records(
            drafts, chunk_a, "mixed", "test-v1", chunk_a.collected_at
        )
        catalog.insert_claims(claims, relations)
        edrafts = parse_entities_response(
            json.dumps(
                {
                    "entities": [
                        {
                            "type": "symbol",
                            "name": "Widget",
                            "description": "UI widget",
                        },
                        {
                            "type": "file",
                            "name": "store.py",
                            "description": "state file",
                        },
                    ],
                    "relations": [
                        {
                            "source": 1,
                            "relation": "uses",
                            "target": 0,
                            "strength": 0.8,
                        }
                    ],
                }
            ),
            12,
            5,
        )
        entities, mentions, erels = build_entity_records(
            edrafts, chunk_a, "test-v1", chunk_a.collected_at
        )
        catalog.insert_entities(entities, mentions, erels)
    return cfg


def _read_resource(server, uri: str) -> dict:
    contents = asyncio.run(server.read_resource(uri))
    return json.loads(contents[0].content)


def test_projection_layout_and_indexes(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    summary = project_filesystem(cfg, SLUG, tmp_path / "fs")
    root = tmp_path / "fs" / SLUG
    assert summary["project_slug"] == SLUG
    assert summary["sections"]["sessions"]["count"] == 2
    assert summary["sections"]["artifacts"]["count"] == 1
    assert summary["sections"]["topics"]["count"] == 1
    assert summary["sections"]["entities"]["count"] == 2
    assert summary["sections"]["claims"]["count"] == 1
    assert (root / "README.md").read_text().startswith("# eval-projection")
    assert "READ-ONLY SNAPSHOT" in (root / "README.md").read_text()
    assert (
        json.loads((root / "index.json").read_text())["total_files"]
        == summary["total_files"]
    )
    assert summary["total_files"] == sum(
        1 for _ in root.rglob("*") if _.is_file()
    )


def test_turn_files_split_and_render(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    project_filesystem(cfg, SLUG, tmp_path / "fs", turns_per_file=2)
    turns_dir = (
        tmp_path / "fs" / SLUG / "sessions" / "muse%3Adefault%3As1" / "turns"
    )
    files = sorted(p.name for p in turns_dir.iterdir())
    assert files == ["0000-0001.md", "0002-0002.md"]
    first = (turns_dir / files[0]).read_text()
    assert first.startswith(
        "> Source: session-rag://eval-projection/sessions/muse:default:s1/turns/0-1"
    )
    assert "## Turn 1 — assistant" in first
    assert "check store.py first" in first
    assert "- Edit store.py" in first
    meta = json.loads(
        (
            tmp_path
            / "fs"
            / SLUG
            / "sessions"
            / "muse%3Adefault%3As1"
            / "meta.json"
        ).read_text()
    )
    assert len(meta["turn_files"]) == 2
    assert (
        meta["uri"] == "session-rag://eval-projection/sessions/muse:default:s1"
    )


def test_sparse_turn_indices_are_preserved_in_filenames_and_links(
    tmp_path: Path,
) -> None:
    cfg = _seed(tmp_path)
    with ProjectCatalog(cfg.project_dir(SLUG), SLUG) as cat:
        cat.con.execute(
            "UPDATE turns SET turn_index = 5 + 3 * turn_index WHERE session_uid = ?",
            ("muse:default:s1",),
        )
        cat.con.commit()

    project_filesystem(
        cfg, SLUG, tmp_path / "fs", sections=["sessions"], turns_per_file=2
    )
    turns = (
        tmp_path / "fs" / SLUG / "sessions" / "muse%3Adefault%3As1" / "turns"
    )
    assert sorted(path.name for path in turns.iterdir()) == [
        "0005-0008.md",
        "0011-0011.md",
    ]
    first = (turns / "0005-0008.md").read_text()
    uri = first.splitlines()[0].removeprefix("> Source: ")
    back = ProjectReader(cfg).read_evidence_uri(uri)
    assert back is not None
    assert [turn["turn_index"] for turn in back["turns"]] == [5, 8]


def test_safe_filenames_and_index_mapping(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    project_filesystem(cfg, SLUG, tmp_path / "fs")
    root = tmp_path / "fs" / SLUG
    index = json.loads((root / "sessions" / "index.json").read_text())
    by_uid = {s["session_uid"]: s for s in index["sessions"]}
    assert by_uid["muse:default:s1"]["path"] == "sessions/muse%3Adefault%3As1"
    ref = parse_evidence_uri(by_uid["muse:default:s1"]["uri"])
    assert (ref.kind, ref.session_uid) == ("session_turns", "muse:default:s1")
    assert (root / by_uid["muse:default:s1"]["path"] / "meta.json").is_file()
    assert (root / "sessions" / "muse%3Adefault%3As1" / "summary.md").is_file()
    artifacts = json.loads((root / "artifacts" / "index.json").read_text())
    assert artifacts["artifacts"][0]["path"].endswith(".md")
    assert "%2F" in artifacts["artifacts"][0]["path"]
    assert (root / artifacts["artifacts"][0]["path"]).is_file()


def test_long_encoded_filenames_keep_stable_distinct_suffixes() -> None:
    prefix = "ü/" * 300
    used: set[str] = set()
    first = safe_filename(prefix + "one", used)
    second = safe_filename(prefix + "two", used)
    repeated = safe_filename(prefix + "one", used)
    assert first == safe_filename(prefix + "one", set())
    assert first != second
    assert repeated == f"{first}~2"
    assert len((repeated + ".md").encode()) <= 255


def test_artifact_and_topic_files(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    project_filesystem(cfg, SLUG, tmp_path / "fs")
    root = tmp_path / "fs" / SLUG
    artifacts = json.loads((root / "artifacts" / "index.json").read_text())
    body = (root / artifacts["artifacts"][0]["path"]).read_text()
    assert body.startswith("# Widget plan")
    assert "Ship the Widget." in body
    assert artifacts["artifacts"][0]["uri"] in body
    topics = json.loads((root / "topics" / "index.json").read_text())
    assert topics["topics"][0]["branch"] == "feat/widget"
    topic_body = (root / topics["topics"][0]["path"]).read_text()
    assert "muse:default:s1" in topic_body and "codex:default:s2" in topic_body
    assert topics["topics"][0]["uri"] in topic_body


def test_entity_and_claim_indexes(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    project_filesystem(cfg, SLUG, tmp_path / "fs")
    root = tmp_path / "fs" / SLUG
    entities = json.loads((root / "entities" / "index.json").read_text())[
        "entities"
    ]
    widget = next(e for e in entities if e["name"] == "Widget")
    assert widget["entity_type"] == "symbol"
    assert widget["mention_count"] == 1
    assert widget["uri"] == entities_uri(SLUG, widget["entity_id"])
    assert parse_evidence_uri(widget["uri"]).kind == "entity"
    assert widget["mention_uris"] == [
        "session-rag://eval-projection/chunks/pc1"
    ]
    assert {(r["direction"], r["relation"]) for r in widget["relations"]} == {
        ("in", "uses")
    }
    claims = json.loads((root / "claims" / "index.json").read_text())["claims"]
    assert claims[0]["statement"] == "ship Widget"
    assert claims[0]["uri"] == "session-rag://eval-projection/chunks/pc1"
    assert claims[0]["turns_uri"].startswith(
        "session-rag://eval-projection/sessions/"
    )


def test_sections_filter_and_rerun_cleans(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    out = tmp_path / "fs"
    project_filesystem(cfg, SLUG, out)
    assert (out / SLUG / "sessions").is_dir()
    summary = project_filesystem(cfg, SLUG, out, sections=["claims"])
    assert list(summary["sections"]) == ["claims"]
    assert not (out / SLUG / "sessions").exists()
    assert (out / SLUG / "claims" / "index.json").is_file()


@pytest.mark.parametrize(
    "marker_kind", ["absent", "wrong_slug", "symlink", "directory"]
)
def test_projection_refuses_unowned_directories(
    tmp_path: Path, marker_kind: str
) -> None:
    cfg = _seed(tmp_path)
    out = tmp_path / "fs"
    root = out / SLUG
    root.mkdir(parents=True)
    sentinel = root / "sentinel.txt"
    sentinel.write_text("preserve me")
    marker = root / ".session-rag-projection"
    if marker_kind == "wrong_slug":
        marker.write_text("some-other-project")
    elif marker_kind == "symlink":
        marker_source = out / "marker-source"
        marker_source.write_text(SLUG)
        marker.symlink_to(marker_source)
    elif marker_kind == "directory":
        marker.mkdir()

    with pytest.raises(ValueError, match="fresh output directory"):
        project_filesystem(cfg, SLUG, out)
    assert sentinel.read_text() == "preserve me"


def test_projection_refuses_symlink_destination(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    out = tmp_path / "fs"
    safe_out = tmp_path / "owned"
    project_filesystem(cfg, SLUG, safe_out)
    out.mkdir()
    (out / SLUG).symlink_to(safe_out / SLUG, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        project_filesystem(cfg, SLUG, out, sections=["claims"])
    assert (safe_out / SLUG / "sessions").is_dir()


def test_projection_refuses_destinations_containing_source_or_catalog(
    tmp_path: Path,
) -> None:
    cfg = _seed(tmp_path)
    out = tmp_path / "fs"
    source = out / SLUG / "repo"
    source.mkdir(parents=True)
    (source.parent / ".session-rag-projection").write_text(SLUG)
    cfg.projects.append(ProjectMappingConfig(slug=SLUG, root=str(source)))

    with pytest.raises(ValueError, match="contains protected path"):
        project_filesystem(cfg, SLUG, out)
    assert source.is_dir()

    catalog = cfg.project_dir(SLUG) / "catalog.sqlite"
    (catalog.parent / ".session-rag-projection").write_text(SLUG)
    with pytest.raises(ValueError, match="contains protected path"):
        project_filesystem(cfg, SLUG, cfg.projects_dir)
    assert catalog.is_file()


def test_projection_protects_registered_worktree_when_targeted_by_slug(
    tmp_path: Path,
) -> None:
    cfg = _seed(tmp_path)
    out = tmp_path / "fs"
    worktree = out / SLUG
    worktree.mkdir(parents=True)
    (worktree / ".session-rag-projection").write_text(SLUG)
    source = tmp_path / "repo"
    source.mkdir()
    with RegistryStore(cfg.store_dir) as registry:
        registry.upsert_project(
            ProjectInfo(
                project_slug=SLUG,
                project_root=str(source),
                project_name="repo",
                raw_workspace_path=str(worktree),
                worktree=str(worktree),
            )
        )
    before = cfg.registry_db_path.read_bytes()

    with pytest.raises(ValueError, match="contains protected path"):
        project_filesystem(cfg, SLUG, out)
    assert worktree.is_dir()
    assert cfg.registry_db_path.read_bytes() == before


@pytest.mark.parametrize(
    "slug", ["", ".", "..", "../outside", "nested/slug", "nested\\slug"]
)
def test_projection_rejects_unsafe_explicit_slugs(
    tmp_path: Path, slug: str
) -> None:
    cfg = AppConfig(store_dir=tmp_path / "store")
    source = tmp_path / "repo"
    source.mkdir()
    cfg.projects.append(ProjectMappingConfig(slug=slug, root=str(source)))
    with pytest.raises(ValueError, match="Unsafe project slug"):
        project_filesystem(cfg, str(source), tmp_path / "fs")


def test_projection_restores_previous_snapshot_when_publish_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _seed(tmp_path)
    out = tmp_path / "fs"
    root = out / SLUG
    project_filesystem(cfg, SLUG, out, sections=["sessions"])
    prior_index = (root / "index.json").read_bytes()
    rename = Path.rename

    def fail_publish(path: Path, target: Path) -> Path:
        if path.name.startswith(".session-rag-staging-") and target == root:
            raise OSError("publish failed")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError, match="publish failed"):
        project_filesystem(cfg, SLUG, out, sections=["claims"])
    assert (root / "index.json").read_bytes() == prior_index
    assert (root / "sessions").is_dir()
    assert not (root / "claims").exists()
    assert not list(out.glob(".session-rag-staging-*"))
    assert not list(out.glob(".session-rag-previous-*"))


def test_projection_errors(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    with pytest.raises(ValueError, match="Unknown projection section"):
        project_filesystem(cfg, SLUG, tmp_path / "fs", sections=["episodes"])
    with pytest.raises(ValueError, match="turns_per_file"):
        project_filesystem(cfg, SLUG, tmp_path / "fs", turns_per_file=0)
    with pytest.raises(FileNotFoundError, match="No catalog"):
        project_filesystem(cfg, "ghost-slug", tmp_path / "fs")


def test_projection_is_read_only(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    catalog_path = cfg.project_dir(SLUG) / "catalog.sqlite"
    before = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    project_filesystem(cfg, SLUG, tmp_path / "fs")
    assert hashlib.sha256(catalog_path.read_bytes()).hexdigest() == before
    assert not cfg.registry_db_path.exists()


def test_entity_uri_round_trip_and_read(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    eid = entity_id_for("symbol", normalize_entity_name("Widget"))
    uri = entities_uri(SLUG, eid)
    ref = parse_evidence_uri(uri)
    assert (ref.kind, ref.project_slug, ref.entity_id) == ("entity", SLUG, eid)
    with pytest.raises(ValueError):
        parse_evidence_uri("session-rag://s/entities/")
    reader = ProjectReader(cfg)
    entity = reader.get_entity(SLUG, eid)
    assert entity is not None
    assert entity["uri"] == uri
    assert entity["name"] == "Widget"
    assert len(entity["relations"]) == 1
    assert reader.get_entity(SLUG, "ghost") is None
    via_uri = reader.read_evidence_uri(uri)
    assert via_uri is not None and via_uri["entity_id"] == eid
    assert reader.read_evidence_uri(entities_uri(SLUG, "ghost")) is None
    _, found = reader.search_entities(SLUG, "Widget")
    assert found and found[0]["uri"] == entities_uri(
        SLUG, found[0]["entity_id"]
    )


def test_mcp_entity_resource(tmp_path: Path) -> None:
    cfg = _seed(tmp_path)
    server = create_mcp_server(cfg, auto_refresh=False)
    templates = asyncio.run(server.list_resource_templates())
    assert "session-rag://{slug}/entities/{entity_id}" in [
        t.uri_template for t in templates
    ]
    eid = entity_id_for("symbol", normalize_entity_name("Widget"))
    back = _read_resource(server, entities_uri(SLUG, eid))
    assert back["data"]["found"] is True
    assert back["data"]["name"] == "Widget"
    missing = _read_resource(server, entities_uri(SLUG, "ghost"))
    assert missing["data"]["found"] is False


def test_cli_project_fs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _seed(tmp_path)
    rc = cli_main(
        [
            "--store-dir",
            str(cfg.store_dir),
            "project-fs",
            "--project",
            SLUG,
            "--output-dir",
            str(tmp_path / "fs"),
            "--sections",
            "sessions,topics",
            "--json",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["project_slug"] == SLUG
    assert sorted(summary["sections"]) == ["sessions", "topics"]
    assert (tmp_path / "fs" / SLUG / "sessions" / "index.json").is_file()
    with pytest.raises(SystemExit):
        cli_main(
            ["--store-dir", str(cfg.store_dir), "project-fs", "--project", SLUG]
        )
