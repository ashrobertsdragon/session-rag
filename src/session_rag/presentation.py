"""Presentation modes and token budgets for read payloads."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import NotRequired, TypedDict

from pydantic import JsonValue

from session_rag.chunking import TokenCounter
from session_rag.uris import chunk_uri

VALID_PRESENTATION_MODES = ("compact", "snippet", "full")

type ResultItem = dict[str, JsonValue]


class PresentationReport(TypedDict):
    """Token budget report attached to a presented response."""

    tokenizer: str
    used_tokens_estimate: int
    mode: NotRequired[str]
    max_tokens: NotRequired[int]
    returned_full: NotRequired[int]
    returned_stub: NotRequired[int]
    omitted_items: NotRequired[int]
    over_budget: NotRequired[bool]


type ResponseRenderer = Callable[[list[ResultItem], PresentationReport], str]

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


def rendered_cost(item: ResultItem, counter: TokenCounter) -> int:
    """Measure an item's rendered token cost with a counter."""
    return counter.count(json.dumps(item, ensure_ascii=False, sort_keys=True))


def project_hit(item: ResultItem, mode: str) -> ResultItem:
    """Project one hit into the requested presentation mode."""
    if mode not in VALID_PRESENTATION_MODES:
        raise ValueError(
            f"Invalid presentation mode {mode!r}; "
            f"expected one of {VALID_PRESENTATION_MODES}"
        )
    if mode != "compact":
        return item
    projected = {k: v for k, v in item.items() if k not in _TEXT_KEYS}
    children = projected.get("child_chunks")
    if isinstance(children, list):
        slug = str(item.get("project_slug", ""))
        projected["child_chunks"] = [
            {
                "chunk_id": child.get("chunk_id"),
                "uri": chunk_uri(slug, str(child.get("chunk_id"))),
            }
            for child in children
            if isinstance(child, dict) and child.get("chunk_id")
        ]
    return projected


def hit_stub(item: ResultItem, omitted_cost: int) -> ResultItem:
    """Build a stub entry recording an item's omitted token cost."""
    stub = {k: item[k] for k in _STUB_ID_KEYS if k in item}
    stub["truncated"] = True
    stub["omitted_tokens_estimate"] = omitted_cost
    return stub


def _render_items(items: list[ResultItem], report: PresentationReport) -> str:
    return json.dumps(
        {"items": items, "presentation": report}, ensure_ascii=False
    )


def _measure_response(
    items: list[ResultItem],
    report: PresentationReport,
    render: ResponseRenderer,
    counter: TokenCounter,
) -> int:
    """Count the full response, including the estimate's own digits."""
    report["used_tokens_estimate"] = 0
    measured = counter.count(render(items, report))
    while measured > report["used_tokens_estimate"]:
        report["used_tokens_estimate"] = measured
        measured = counter.count(render(items, report))
    return report["used_tokens_estimate"]


def apply_budget(
    items: list[ResultItem],
    max_tokens: int,
    counter: TokenCounter,
    stub_fn: Callable[[ResultItem, int], ResultItem] = hit_stub,
    *,
    render: ResponseRenderer = _render_items,
    mode: str | None = None,
) -> tuple[list[ResultItem], PresentationReport]:
    """Fit a full prefix, then stub the remaining items in order."""
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")

    def measure(
        shown: list[ResultItem], full: int, *, over_budget: bool = False
    ) -> PresentationReport:
        report = PresentationReport(
            max_tokens=max_tokens,
            used_tokens_estimate=0,
            tokenizer=counter.name,
            returned_full=full,
            returned_stub=len(shown) - full,
            omitted_items=len(items) - len(shown),
            over_budget=over_budget,
        )
        if mode is not None:
            report["mode"] = mode
        _measure_response(shown, report, render, counter)
        return report

    shown: list[ResultItem] = []
    report = measure(shown, 0)
    if report["used_tokens_estimate"] > max_tokens:
        return shown, measure(shown, 0, over_budget=True)

    for item in items:
        candidate = [*shown, item]
        candidate_report = measure(candidate, len(candidate))
        if candidate_report["used_tokens_estimate"] > max_tokens:
            break
        shown, report = candidate, candidate_report

    full_count = len(shown)
    for item in items[full_count:]:
        candidate = [*shown, stub_fn(item, rendered_cost(item, counter))]
        candidate_report = measure(candidate, full_count)
        if candidate_report["used_tokens_estimate"] <= max_tokens:
            shown, report = candidate, candidate_report
    return shown, report


def present_hits(
    items: list[ResultItem],
    mode: str,
    max_tokens: int | None,
    counter: TokenCounter,
    *,
    render: ResponseRenderer = _render_items,
) -> tuple[list[ResultItem], PresentationReport]:
    """Present hits in a mode, applying an optional token budget."""
    projected = [project_hit(item, mode) for item in items]
    if max_tokens is None:
        report = PresentationReport(
            mode=mode, tokenizer=counter.name, used_tokens_estimate=0
        )
        _measure_response(projected, report, render, counter)
        return projected, report
    return apply_budget(
        projected, max_tokens, counter, render=render, mode=mode
    )
