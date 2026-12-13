"""Canonical stable evidence URIs: build and parse session-rag:// references."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote, unquote

SCHEME = "session-rag"


@dataclass(slots=True)
class EvidenceRef:
    """Parsed session-rag evidence URI with its components."""

    kind: str
    project_slug: str
    session_uid: str | None = None
    turn_start: int | None = None
    turn_end: int | None = None
    chunk_id: str | None = None
    artifact_uid: str | None = None
    branch: str | None = None
    entity_id: str | None = None


def _segment(value: str) -> str:
    return quote(value, safe=":")


def session_turns_uri(
    project_slug: str,
    session_uid: str,
    turn_start: int | None = None,
    turn_end: int | None = None,
) -> str:
    """Build a session-rag URI for a session or turn range."""
    base = (
        f"{SCHEME}://{_segment(project_slug)}/sessions/{_segment(session_uid)}"
    )
    if turn_start is None and turn_end is None:
        return base
    if turn_start is None or turn_end is None:
        raise ValueError("turn_start and turn_end must be given together")
    if turn_start < 0 or turn_end < turn_start:
        raise ValueError(f"Invalid turn range {turn_start}-{turn_end}")
    return f"{base}/turns/{turn_start}-{turn_end}"


def chunk_uri(
    project_slug: str, chunk_id: str, passage_id: str | None = None
) -> str:
    """Build a session-rag URI for a chunk, optional passage."""
    uri = f"{SCHEME}://{_segment(project_slug)}/chunks/{_segment(chunk_id)}"
    if passage_id:
        uri += f"#{_segment(passage_id)}"
    return uri


def artifact_uri(project_slug: str, artifact_uid: str) -> str:
    """Build a session-rag URI for an artifact."""
    return f"{SCHEME}://{_segment(project_slug)}/artifacts/{_segment(artifact_uid)}"


def topics_uri(project_slug: str, branch: str) -> str:
    """Build a session-rag URI for a branch topic."""
    return f"{SCHEME}://{_segment(project_slug)}/topics/{_segment(branch)}"


def entities_uri(project_slug: str, entity_id: str) -> str:
    """Build a session-rag URI for an entity."""
    return f"{SCHEME}://{_segment(project_slug)}/entities/{_segment(entity_id)}"


def parse_evidence_uri(uri: str) -> EvidenceRef:
    """Parse a session-rag URI into an EvidenceRef record."""
    text = uri.strip()
    if "#" in text:
        text = text.split("#", 1)[0]
    prefix = f"{SCHEME}://"
    if not text.startswith(prefix):
        raise ValueError(f"Invalid evidence URI scheme in {uri!r}")
    rest = text[len(prefix) :]
    parts = rest.split("/")
    if len(parts) < 3:
        raise ValueError(f"Invalid evidence URI shape in {uri!r}")
    slug = unquote(parts[0])
    kind = parts[1]
    if not slug or not kind:
        raise ValueError(f"Invalid evidence URI shape in {uri!r}")
    if kind == "sessions":
        session_uid = unquote(parts[2])
        if not session_uid:
            raise ValueError(f"Invalid evidence URI shape in {uri!r}")
        if len(parts) == 3:
            return EvidenceRef(
                kind="session_turns", project_slug=slug, session_uid=session_uid
            )
        if len(parts) == 5 and parts[3] == "turns":
            bounds = parts[4].split("-")
            if len(bounds) != 2:
                raise ValueError(f"Invalid turn range in {uri!r}")
            try:
                start = int(bounds[0])
                end = int(bounds[1])
            except ValueError:
                raise ValueError(f"Invalid turn range in {uri!r}") from None
            if start < 0 or end < start:
                raise ValueError(f"Invalid turn range in {uri!r}")
            return EvidenceRef(
                kind="session_turns",
                project_slug=slug,
                session_uid=session_uid,
                turn_start=start,
                turn_end=end,
            )
        raise ValueError(f"Invalid evidence URI shape in {uri!r}")
    if kind == "chunks" and len(parts) == 3 and parts[2]:
        return EvidenceRef(
            kind="chunk", project_slug=slug, chunk_id=unquote(parts[2])
        )
    if kind == "artifacts" and len(parts) == 3 and parts[2]:
        return EvidenceRef(
            kind="artifact", project_slug=slug, artifact_uid=unquote(parts[2])
        )
    if kind == "topics" and len(parts) == 3 and parts[2]:
        return EvidenceRef(
            kind="topic", project_slug=slug, branch=unquote(parts[2])
        )
    if kind == "entities" and len(parts) == 3 and parts[2]:
        return EvidenceRef(
            kind="entity", project_slug=slug, entity_id=unquote(parts[2])
        )
    raise ValueError(f"Invalid evidence URI shape in {uri!r}")
