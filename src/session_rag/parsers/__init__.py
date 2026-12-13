"""Shared parser helpers.

Streaming JSONL/.zst reads, timestamps, tool summaries, fingerprinting.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from session_rag.config import ContentConfig
from session_rag.models import ToolCallSummary

logger = logging.getLogger(__name__)

_BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/]{200,}={0,2}")
_WHITESPACE_RE = re.compile(r"\s+")

_TARGET_KEYS = (
    "command",
    "CommandLine",
    "cmd",
    "path",
    "Path",
    "file_path",
    "filePath",
    "AbsolutePath",
    "TargetFile",
    "DirectoryPath",
    "SearchPath",
    "query",
    "Query",
    "pattern",
    "url",
    "Url",
    "uri",
    "Uri",
    "prompt",
    "Prompt",
    "recipient",
    "Recipient",
    "description",
)


@dataclass(slots=True)
class SourceFingerprint:
    """Content fingerprint of a parsed source file."""

    source_path: str
    mtime_ns: int
    size_bytes: int
    sha256: str


def stat_source(path: Path) -> tuple[int, int]:
    """Return (mtime_ns, size_bytes) for a path."""
    st = path.stat()
    return st.st_mtime_ns, st.st_size


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_file(path: Path) -> SourceFingerprint:
    """Build a content fingerprint for a source file."""
    mtime_ns, size_bytes = stat_source(path)
    return SourceFingerprint(
        source_path=str(path),
        mtime_ns=mtime_ns,
        size_bytes=size_bytes,
        sha256=sha256_file(path),
    )


def open_text_stream(path: Path) -> io.TextIOBase:
    """Open plain text or .zst-compressed file for streaming line reads."""
    if path.suffix.lower() == ".zst":
        try:
            from compression import zstd as std_zstd  # type: ignore[import-not-found]

            return std_zstd.open(
                path, mode="rt", encoding="utf-8", errors="replace"
            )
        except ImportError:
            import zstandard

            raw_f = path.open("rb")
            dctx = zstandard.ZstdDecompressor()
            stream_reader = dctx.stream_reader(raw_f, closefd=True)
            return io.TextIOWrapper(
                stream_reader, encoding="utf-8", errors="replace"
            )
    return path.open("r", encoding="utf-8", errors="replace")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON objects from a JSONL file.

    Reads plain or .zst-compressed files, skipping corrupt lines.
    """
    try:
        with open_text_stream(path) as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug(
                        "Skipping malformed JSONL line %d in %s", line_no, path
                    )
                    continue
                if isinstance(obj, dict):
                    yield obj
    except OSError as exc:
        logger.warning("Failed to read JSONL %s: %s", path, exc)


def parse_timestamp(value: Any) -> str | None:
    """Normalize a timestamp into UTC ISO-8601.

    Accepts ISO-8601 strings or Unix times in s, ms, us, or ns.
    """
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts <= 0:
            return None

        if ts >= 1e17:
            ts /= 1e9
        elif ts >= 1e14:
            ts /= 1e6
        elif ts >= 1e11:
            ts /= 1e3
        try:
            return (
                datetime.fromtimestamp(ts, tz=UTC)
                .isoformat()
                .replace("+00:00", "Z")
            )
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None

        s_norm = s.replace(" ", "T")
        if s_norm.endswith("Z"):
            s_norm = s_norm[:-1] + "+00:00"

        m = re.match(
            r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\.(\d+)(.*)$", s_norm
        )
        if m:
            frac = m.group(2)[:6].ljust(6, "0")
            s_norm = f"{m.group(1)}.{frac}{m.group(3)}"
        try:
            dt = datetime.fromisoformat(s_norm)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")
        except ValueError:
            return s
    return None


def collapse_whitespace(text: str, max_chars: int) -> str:
    """Scrub blobs, collapse whitespace, and cap length."""
    cleaned = _BASE64_BLOB_RE.sub("[BINARY_BLOB]", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 1)].rstrip() + "…"


def extract_target_from_args(args: Any, max_chars: int = 200) -> str | None:
    """Extract a concise high-signal target from tool arguments.

    Prefers paths, commands, queries, and URLs.
    """
    if args is None:
        return None
    if isinstance(args, str):
        s = args.strip()
        if not s:
            return None
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    return extract_target_from_args(parsed, max_chars=max_chars)
            except json.JSONDecodeError:
                pass
        return collapse_whitespace(s, max_chars)
    if isinstance(args, dict):
        parts: list[str] = []
        for key in _TARGET_KEYS:
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(collapse_whitespace(val, max_chars))
                if len(parts) >= 2:
                    break
        if parts:
            return collapse_whitespace(" | ".join(parts), max_chars)

        for k, v in args.items():
            if isinstance(v, (str, int, float, bool)) and str(v).strip():
                parts.append(f"{k}={collapse_whitespace(str(v), 60)}")
                if len(parts) >= 2:
                    break
        if parts:
            return collapse_whitespace(", ".join(parts), max_chars)
    return None


def summarize_tool_output(
    output: Any,
    status: str | None = None,
    max_chars: int = 300,
) -> tuple[str | None, str | None]:
    """Derive concise (status, output_preview) from raw tool output."""
    text = ""
    if isinstance(output, str):
        text = output.strip()
    elif isinstance(output, dict):
        if output.get("error"):
            text = str(output["error"])
            status = status or "error"
        elif output.get("output"):
            text = str(output["output"])
        elif output.get("content"):
            text = str(output["content"])
        else:
            text = json.dumps(output, ensure_ascii=False)
    elif isinstance(output, list):
        chunks = []
        for item in output:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                chunks.append(item["text"])
            elif isinstance(item, str):
                chunks.append(item)
        text = "\n".join(chunks).strip()

    lower = text.lower()
    inferred_status = status
    if inferred_status is None and text:
        if (
            "traceback (most recent call last)" in lower
            or "error:" in lower[:200]
            or "exit code: 1" in lower[:200]
            or "failed" in lower[:120]
        ):
            inferred_status = "error"
        else:
            inferred_status = "ok"

    if not text:
        return inferred_status, None
    if inferred_status and (
        "error" in inferred_status or "exit" in inferred_status
    ):
        preview = collapse_whitespace(text, max_chars)
        return inferred_status, preview

    first_line = text.splitlines()[0] if text else ""
    preview = collapse_whitespace(first_line, min(max_chars, 140))
    return inferred_status, preview or None


def build_tool_summary(
    tool_name: str,
    args: Any,
    content_cfg: ContentConfig,
    call_id: str | None = None,
    output: Any = None,
    status: str | None = None,
) -> ToolCallSummary:
    """Build a ToolCallSummary from a raw tool call."""
    target = extract_target_from_args(
        args, max_chars=content_cfg.max_tool_arg_chars
    )
    final_status, preview = summarize_tool_output(
        output, status=status, max_chars=content_cfg.max_tool_output_chars
    )
    return ToolCallSummary(
        tool_name=tool_name or "tool",
        call_id=call_id,
        target=target,
        status=final_status,
        output_preview=preview,
    )


def extract_markdown_title(content: str, fallback: str) -> str:
    """Return the first H1 heading or a fallback."""
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback
