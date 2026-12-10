"""Explicit presentation modes and response-wide token budgets for read payloads."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from session_rag.chunking import TokenCounter
from session_rag.uris import chunk_uri

VALID_PRESENTATION_MODES = ("compact", "snippet", "full")

_TEXT_KEYS = ("snippet", "text", "passage_snippet", "thinking")
_STUB_ID_KEYS = (
    "chunk_id",
    "summary_id",
    "session_uid",
    "artifact_uid",
    "session_id",
    "passage_id",
    "turn_index",
    "uri",
    "score",
    "level",
    "role",
    "model",
    "timestamp",
)


def rendered_cost(item: dict[str, Any], counter: TokenCounter) -> int:
    return counter.count(json.dumps(item, ensure_ascii=False, sort_keys=True))


def project_hit(item: dict[str, Any], mode: str) -> dict[str, Any]:
    if mode not in VALID_PRESENTATION_MODES:
        raise ValueError(
            f"Invalid presentation mode {mode!r}; expected one of {VALID_PRESENTATION_MODES}"
        )
    if mode != "compact":
        return item
    projected = {k: v for k, v in item.items() if k not in _TEXT_KEYS}
    children = projected.get("child_chunks")
    if isinstance(children, list):
        slug = str(item.get("project_slug", ""))
        projected["child_chunks"] = [
            {"chunk_id": child.get("chunk_id"), "uri": chunk_uri(slug, str(child.get("chunk_id")))}
            for child in children
            if isinstance(child, dict) and child.get("chunk_id")
        ]
    return projected


def hit_stub(item: dict[str, Any], omitted_cost: int) -> dict[str, Any]:
    stub = {k: item[k] for k in _STUB_ID_KEYS if k in item}
    stub["truncated"] = True
    stub["omitted_tokens_estimate"] = omitted_cost
    return stub


def apply_budget(
    items: list[dict[str, Any]],
    max_tokens: int,
    counter: TokenCounter,
    stub_fn: Callable[[dict[str, Any], int], dict[str, Any]] = hit_stub,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    out: list[dict[str, Any]] = []
    used = 0
    full_count = 0
    for item in items:
        cost = rendered_cost(item, counter)
        if used + cost <= max_tokens:
            out.append(item)
            used += cost
            full_count += 1
            continue
        stub = stub_fn(item, cost)
        out.append(stub)
        used += rendered_cost(stub, counter)
    report = {
        "max_tokens": max_tokens,
        "used_tokens_estimate": used,
        "tokenizer": counter.name,
        "returned_full": full_count,
        "returned_stub": len(items) - full_count,
        "over_budget": used > max_tokens,
    }
    return out, report


def present_hits(
    items: list[dict[str, Any]],
    mode: str,
    max_tokens: int | None,
    counter: TokenCounter,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    projected = [project_hit(item, mode) for item in items]
    presentation: dict[str, Any] = {"mode": mode, "tokenizer": counter.name}
    if max_tokens is None:
        presentation["used_tokens_estimate"] = sum(
            rendered_cost(item, counter) for item in projected
        )
        return projected, presentation
    budgeted, report = apply_budget(projected, max_tokens, counter)
    presentation.update(report)
    return budgeted, presentation
