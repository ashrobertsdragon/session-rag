"""Turn-aware chunker (~1500-2000 tokens) for RAG ingestion."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime

from session_rag.config import ChunkingConfig, ContentConfig
from session_rag.models import (
    ArtifactRecord,
    ChunkRecord,
    SessionRecord,
    TurnRecord,
)

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_SYNTHETIC_HEADER_RE = re.compile(r"^\[Project:[^\n]*\]\n+")
_SECTION_LINE_RE = re.compile(r"^Section:[^\n]*\n+")
_SNIPPET_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")


class TokenCounter:
    """cl100k_base token counter with graceful offline fallback."""

    def __init__(self) -> None:
        """Initialize the counter, loading tiktoken when available."""
        self._enc = None
        try:
            import tiktoken

            self._enc = tiktoken.get_encoding("cl100k_base")
        except Exception as exc:
            logger.debug(
                "tiktoken encoding unavailable (%s); "
                "using heuristic token counter",
                exc,
            )

    @property
    def name(self) -> str:
        """Return the active counter backend name."""
        return "cl100k_base" if self._enc is not None else "heuristic-4char"

    def count(self, text: str) -> int:
        """Return the token count for the given text."""
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        return max(1, (len(text) + 3) // 4)

    def slice_tail(self, text: str, max_tokens: int) -> str:
        """Return the last max_tokens of text."""
        if max_tokens <= 0 or not text:
            return ""
        if self._enc is not None:
            toks = self._enc.encode(text, disallowed_special=())
            if len(toks) <= max_tokens:
                return text
            return self._enc.decode(toks[-max_tokens:])
        max_chars = max_tokens * 4
        return text[-max_chars:]

    def split_by_tokens(
        self, text: str, max_tokens: int, overlap_tokens: int
    ) -> list[str]:
        """Split text into overlapping token windows."""
        if max_tokens <= 0:
            return [text]
        if self.count(text) <= max_tokens:
            return [text]
        step = max(1, max_tokens - max(0, overlap_tokens))
        if self._enc is not None:
            toks = self._enc.encode(text, disallowed_special=())
            pieces: list[str] = []
            start = 0
            while start < len(toks):
                end = min(len(toks), start + max_tokens)
                pieces.append(self._enc.decode(toks[start:end]))
                if end >= len(toks):
                    break
                start += step
            return pieces
        max_chars = max_tokens * 4
        step_chars = max(1, step * 4)
        pieces = []
        start = 0
        while start < len(text):
            end = min(len(text), start + max_chars)
            pieces.append(text[start:end])
            if end >= len(text):
                break
            start += step_chars
        return pieces


_SHARED_COUNTER: TokenCounter | None = None


def get_token_counter() -> TokenCounter:
    """Return the shared process-wide token counter."""
    global _SHARED_COUNTER
    if _SHARED_COUNTER is None:
        _SHARED_COUNTER = TokenCounter()
    return _SHARED_COUNTER


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat().replace("+00:00", "Z")


def split_passages(
    text: str, passage_tokens: int, counter: TokenCounter | None = None
) -> list[str]:
    """Tile chunk text into focused search passages (no overlap, deterministic).

    Passages are the small retrieval unit in small-to-big search: ranking
    happens per passage while reading expands to the parent chunk.
    """
    if not text.strip() or passage_tokens <= 0:
        return []
    tc = counter or get_token_counter()
    pieces = tc.split_by_tokens(text, passage_tokens, 0)
    return [p for p in pieces if p.strip()]


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 20)].rstrip() + "\n… [truncated]"


def render_turn(turn: TurnRecord, content_cfg: ContentConfig) -> str:
    """Render a normalized TurnRecord into retrieval-friendly Markdown."""
    role_label = {
        "user": "User",
        "assistant": "Assistant",
        "system": "System",
        "agent_message": "Agent Message",
    }.get(turn.role, turn.role.title())

    meta_bits: list[str] = []
    if turn.model and turn.role == "assistant":
        meta_bits.append(turn.model)
    if turn.timestamp:
        meta_bits.append(turn.timestamp)
    meta_suffix = f" ({', '.join(meta_bits)})" if meta_bits else ""

    lines: list[str] = [
        f"### Turn {turn.turn_index} — {role_label}{meta_suffix}"
    ]

    if content_cfg.include_thinking and turn.thinking:
        thinking = _truncate_text(
            turn.thinking.strip(), content_cfg.max_thinking_chars
        )
        lines.append("<thinking>")
        lines.append(thinking)
        lines.append("</thinking>")

    if content_cfg.include_tool_summaries and turn.tool_calls:
        lines.append("Tools:")
        for tc in turn.tool_calls:
            parts = [f"- `{tc.tool_name}`"]
            if tc.target:
                parts.append(f": `{tc.target}`")
            if tc.status:
                parts.append(f" -> {tc.status}")
            if tc.output_preview:
                parts.append(f" ({tc.output_preview})")
            lines.append("".join(parts))

    if turn.text and turn.text.strip():
        lines.append(turn.text.strip())

    return "\n".join(lines).strip()


def _split_oversized_text(
    text: str,
    budget_tokens: int,
    overlap_tokens: int,
    counter: TokenCounter,
) -> list[str]:
    """Split a large block within budget_tokens.

    Falls back along paragraph, line, then token boundaries.
    """
    if counter.count(text) <= budget_tokens:
        return [text]

    paragraphs: list[str] = []
    buf: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and not line.strip():
            if buf:
                paragraphs.append("\n".join(buf))
                buf = []
        else:
            buf.append(line)
    if buf:
        paragraphs.append("\n".join(buf))

    pieces: list[str] = []
    cur: list[str] = []
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur, cur_tokens
        if cur:
            pieces.append("\n\n".join(cur).strip())
            cur = []
            cur_tokens = 0

    for para in paragraphs:
        p_toks = counter.count(para)
        if p_toks > budget_tokens:
            flush()

            line_buf: list[str] = []
            line_toks = 0
            for ln in para.splitlines():
                lt = counter.count(ln)
                if lt > budget_tokens:
                    if line_buf:
                        pieces.append("\n".join(line_buf).strip())
                        line_buf = []
                        line_toks = 0
                    pieces.extend(
                        counter.split_by_tokens(
                            ln, budget_tokens, overlap_tokens
                        )
                    )
                elif line_toks + lt + 1 > budget_tokens and line_buf:
                    pieces.append("\n".join(line_buf).strip())
                    line_buf = [ln]
                    line_toks = lt
                else:
                    line_buf.append(ln)
                    line_toks += lt + 1
            if line_buf:
                pieces.append("\n".join(line_buf).strip())
        elif cur_tokens + p_toks + 2 > budget_tokens and cur:
            flush()
            cur = [para]
            cur_tokens = p_toks
        else:
            cur.append(para)
            cur_tokens += p_toks + 2
    flush()

    return [p for p in pieces if p.strip()]


@dataclass(slots=True)
class _RenderedTurnUnit:
    turn: TurnRecord
    rendered: str
    tokens: int


def _session_header(session: SessionRecord) -> str:
    bits = [
        f"Project: {session.project_slug}",
        f"Harness: {session.harness}",
    ]
    if session.git_branch:
        bits.append(f"Branch: {session.git_branch}")
    bits.append(f"Kind: {session.record_kind}")
    bits.append(f"Session: {session.session_id[:16]}")
    if session.is_subagent and session.parent_session_id:
        bits.append(f"Parent: {session.parent_session_id[:16]}")
    if session.title:
        bits.append(f"Title: {session.title[:100]}")
    return "[" + " | ".join(bits) + "]"


def strip_chunk_header(text: str) -> str:
    """Remove synthetic metadata headers from chunk text.

    Strips the leading [Project: ...] header and Section: line.
    """
    body = _SYNTHETIC_HEADER_RE.sub("", text, count=1)
    body = _SECTION_LINE_RE.sub("", body, count=1)
    return body.lstrip("\n")


def extract_body_snippet(
    text: str, query: str = "", max_chars: int = 300
) -> str:
    """Return a clean body excerpt without metadata headers.

    Centers the excerpt on a query match when one is found.
    """
    body = strip_chunk_header(text).strip()
    if not body:
        body = text.strip()
    if len(body) <= max_chars:
        return body

    if query:
        tokens = [t for t in _SNIPPET_TOKEN_RE.findall(query) if len(t) >= 3]
        lower_body = body.lower()
        best_pos: int | None = None
        for tok in tokens:
            pos = lower_body.find(tok.lower())
            if pos != -1 and (best_pos is None or pos < best_pos):
                best_pos = pos
        if best_pos is not None:
            half = max_chars // 3
            start = max(0, best_pos - half)
            if start > 0:
                ws = body.find(" ", start, best_pos)
                if ws != -1 and ws < best_pos:
                    start = ws + 1
            end = min(len(body), start + max_chars)
            if end < len(body):
                ws = body.rfind(" ", start + max_chars // 2, end)
                if ws != -1:
                    end = ws
            excerpt = body[start:end].strip()
            prefix = "… " if start > 0 else ""
            suffix = " …" if end < len(body) else ""
            return f"{prefix}{excerpt}{suffix}"

    end = max_chars
    ws = body.rfind(" ", max_chars // 2, end)
    if ws != -1:
        end = ws
    return body[:end].rstrip() + " …"


def _make_chunk_id(
    owner_uid: str, record_kind: str, chunk_index: int, content_hash: str
) -> str:
    raw = f"{owner_uid}:{record_kind}:{chunk_index}:{content_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def chunk_session(
    session: SessionRecord,
    chunk_cfg: ChunkingConfig,
    content_cfg: ContentConfig,
    collected_at: str | None = None,
    counter: TokenCounter | None = None,
) -> list[ChunkRecord]:
    """Chunk a SessionRecord into turn-aware chunks.

    Targets ~1500-2000 tokens per chunk.
    """
    if not session.turns:
        return []
    tc = counter or get_token_counter()
    now = collected_at or _utc_now()
    header = _session_header(session)
    header_tokens = tc.count(header) + 2

    target_body = max(256, chunk_cfg.target_tokens - header_tokens)
    max_body = max(target_body, chunk_cfg.max_tokens - header_tokens)
    overlap = min(chunk_cfg.overlap_tokens, target_body // 4)

    units: list[_RenderedTurnUnit] = []
    for turn in session.turns:
        rendered = render_turn(turn, content_cfg)
        if not rendered:
            continue
        units.append(
            _RenderedTurnUnit(
                turn=turn, rendered=rendered, tokens=tc.count(rendered)
            )
        )

    if not units:
        return []

    raw_chunks: list[tuple[str, list[TurnRecord]]] = []
    cur_parts: list[str] = []
    cur_turns: list[TurnRecord] = []
    cur_tokens = 0

    def emit_current() -> str:
        nonlocal cur_parts, cur_turns, cur_tokens
        body = "\n\n".join(cur_parts).strip()
        raw_chunks.append((body, list(cur_turns)))
        tail = tc.slice_tail(body, overlap) if overlap > 0 else ""
        cur_parts = []
        cur_turns = []
        cur_tokens = 0
        return tail

    for unit in units:
        if unit.tokens > max_body:
            if cur_parts:
                emit_current()
            sub_pieces = _split_oversized_text(
                unit.rendered, target_body, overlap, tc
            )
            for piece in sub_pieces:
                raw_chunks.append((piece, [unit.turn]))
            continue

        if cur_parts and (cur_tokens + unit.tokens + 2 > target_body):
            prev_tail = emit_current()
            if prev_tail and (
                tc.count(prev_tail) + unit.tokens + 4 <= max_body
            ):
                cur_parts.append(f"…{prev_tail.strip()}")
                cur_tokens += tc.count(prev_tail) + 2

        cur_parts.append(unit.rendered)
        cur_turns.append(unit.turn)
        cur_tokens += unit.tokens + 2

    if cur_parts:
        emit_current()

    total = len(raw_chunks)
    records: list[ChunkRecord] = []
    for idx, (body, turns_in_chunk) in enumerate(raw_chunks):
        full_text = f"{header}\n\n{body}".strip()
        content_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
        chunk_id = _make_chunk_id(
            session.session_uid, session.record_kind, idx, content_hash
        )

        t_start = min(t.turn_index for t in turns_in_chunk)
        t_end = max(t.turn_index for t in turns_in_chunk)
        timestamps = [t.timestamp for t in turns_in_chunk if t.timestamp]
        ts_start = timestamps[0] if timestamps else session.started_at
        ts_end = timestamps[-1] if timestamps else session.ended_at
        has_thinking = (
            any(bool(t.thinking) for t in turns_in_chunk)
            and content_cfg.include_thinking
        )
        tool_names = sorted(
            {
                tc_item.tool_name
                for t in turns_in_chunk
                for tc_item in t.tool_calls
                if tc_item.tool_name
            }
        )
        redactions = sum(t.redaction_count for t in turns_in_chunk)

        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                session_uid=session.session_uid,
                artifact_uid=None,
                project_slug=session.project_slug,
                project_root=session.project_root,
                project_name=session.project_name,
                raw_workspace_path=session.raw_workspace_path,
                worktree=session.worktree,
                text=full_text,
                content_hash=content_hash,
                token_count=tc.count(full_text),
                char_count=len(full_text),
                chunk_index=idx,
                total_chunks=total,
                record_kind=session.record_kind,
                harness=session.harness,
                profile=session.profile,
                session_id=session.session_id,
                parent_session_id=session.parent_session_id,
                is_subagent=session.is_subagent,
                agent_role=session.agent_role,
                title=session.title,
                git_branch=session.git_branch,
                model=session.model,
                source_path=session.source_path,
                artifact_name=None,
                turn_start=t_start,
                turn_end=t_end,
                timestamp_start=ts_start,
                timestamp_end=ts_end,
                has_thinking=has_thinking,
                has_tool_calls=bool(tool_names)
                and content_cfg.include_tool_summaries,
                tool_names=tool_names
                if content_cfg.include_tool_summaries
                else [],
                redaction_count=redactions,
                collected_at=now,
            )
        )
    return records


def _split_markdown_sections(content: str) -> list[tuple[str, str]]:
    """Split Markdown into (heading_breadcrumb, section_text) pairs."""
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    cur_lines: list[str] = []
    cur_breadcrumb = ""

    def flush() -> None:
        nonlocal cur_lines
        body = "\n".join(cur_lines).strip()
        if body:
            sections.append((cur_breadcrumb, body))
        cur_lines = []

    in_fence = False
    for line in content.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else _HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_text))
            cur_breadcrumb = " > ".join(h for _, h in heading_stack)
            cur_lines = [line]
        else:
            cur_lines.append(line)
    flush()
    return sections or [("", content.strip())]


def chunk_artifact(
    artifact: ArtifactRecord,
    chunk_cfg: ChunkingConfig,
    collected_at: str | None = None,
    counter: TokenCounter | None = None,
) -> list[ChunkRecord]:
    """Chunk a Markdown artifact along heading boundaries.

    Targets ~1500-2000 tokens per chunk.
    """
    if not artifact.content.strip():
        return []
    tc = counter or get_token_counter()
    now = collected_at or _utc_now()

    header_bits = [
        f"Project: {artifact.project_slug}",
        f"Harness: {artifact.harness}",
        f"Kind: {artifact.record_kind}",
        f"File: {artifact.artifact_name}",
    ]
    if artifact.title:
        header_bits.append(f"Title: {artifact.title[:100]}")
    base_header = "[" + " | ".join(header_bits) + "]"
    sections = _split_markdown_sections(artifact.content)
    max_prefix_tokens = max(
        (
            tc.count(f"{base_header}\nSection: {bc}") + 2
            if bc
            else tc.count(base_header) + 2
        )
        for bc, _ in sections
    )

    target_body = max(256, chunk_cfg.target_tokens - max_prefix_tokens)
    max_body = max(target_body, chunk_cfg.max_tokens - max_prefix_tokens)
    overlap = min(chunk_cfg.overlap_tokens, target_body // 4)
    raw_bodies: list[tuple[str, str]] = []
    cur_parts: list[str] = []
    cur_bc = ""
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur_parts, cur_bc, cur_tokens
        if cur_parts:
            raw_bodies.append((cur_bc, "\n\n".join(cur_parts).strip()))
            cur_parts = []
            cur_bc = ""
            cur_tokens = 0

    for bc, sec_text in sections:
        sec_tokens = tc.count(sec_text)
        if sec_tokens > max_body:
            flush()
            for piece in _split_oversized_text(
                sec_text, target_body, overlap, tc
            ):
                raw_bodies.append((bc, piece))
            continue
        if cur_parts and cur_tokens + sec_tokens + 2 > target_body:
            flush()
        if not cur_parts:
            cur_bc = bc
        cur_parts.append(sec_text)
        cur_tokens += sec_tokens + 2
    flush()

    total = len(raw_bodies)
    records: list[ChunkRecord] = []
    for idx, (bc, body) in enumerate(raw_bodies):
        prefix = f"{base_header}\nSection: {bc}" if bc else base_header
        full_text = f"{prefix}\n\n{body}".strip()
        content_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
        chunk_id = _make_chunk_id(
            artifact.artifact_uid, artifact.record_kind, idx, content_hash
        )

        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                session_uid=None,
                artifact_uid=artifact.artifact_uid,
                project_slug=artifact.project_slug,
                project_root=artifact.project_root,
                project_name=artifact.project_name,
                raw_workspace_path=artifact.raw_workspace_path,
                worktree=None,
                text=full_text,
                content_hash=content_hash,
                token_count=tc.count(full_text),
                char_count=len(full_text),
                chunk_index=idx,
                total_chunks=total,
                record_kind=artifact.record_kind,
                harness=artifact.harness,
                profile=artifact.profile,
                session_id=artifact.session_id,
                parent_session_id=None,
                is_subagent=False,
                agent_role=None,
                title=artifact.title,
                git_branch=None,
                model=None,
                source_path=artifact.source_path,
                artifact_name=artifact.artifact_name,
                turn_start=None,
                turn_end=None,
                timestamp_start=artifact.updated_at,
                timestamp_end=artifact.updated_at,
                has_thinking=False,
                has_tool_calls=False,
                tool_names=[],
                redaction_count=artifact.redaction_count if idx == 0 else 0,
                collected_at=now,
            )
        )
    return records
