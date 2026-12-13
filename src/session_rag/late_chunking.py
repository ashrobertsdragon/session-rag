"""Late-chunking-style document windowing for pooled embedding backends.

True Jina late chunking pools per-chunk vectors from token embeddings of
the whole document, which needs token-level model output that
OpenAI-compatible embedding APIs do not expose. This module implements
the closest approximation available to pooled backends: each chunk is
embedded with a truncated window of its owner document's sibling chunks
prepended, so the vector carries surrounding document context even when
generated descriptions are unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass

from session_rag.chunking import TokenCounter, get_token_counter
from session_rag.embeddings.base import prepare_text_for_embedding
from session_rag.enrichment import embed_text

STRATEGY_PER_CHUNK = "per_chunk"
STRATEGY_LATE_WINDOW = "late_window"
VALID_CHUNKING_STRATEGIES = (STRATEGY_PER_CHUNK, STRATEGY_LATE_WINDOW)


@dataclass(slots=True)
class LateChunkItem:
    """One chunk plus its owner key for late-window batching."""

    owner: tuple[str | None, str | None]
    chunk_id: str
    chunk_index: int
    text: str
    context_text: str = ""


def _fit_context(
    text: str,
    before: str,
    after: str,
    budget_tokens: int,
    max_input_tokens: int,
    counter: TokenCounter,
) -> str:
    if max_input_tokens > 0:
        budget_tokens = min(
            budget_tokens, max_input_tokens - counter.count(before + after)
        )
    while budget_tokens > 0:
        prefix, _ = prepare_text_for_embedding(text, "", budget_tokens, counter)
        prefix = prefix.strip()
        if not prefix:
            break
        if max_input_tokens <= 0:
            return prefix
        excess = counter.count(f"{before}{prefix}{after}") - max_input_tokens
        if excess <= 0:
            return prefix
        budget_tokens -= excess
    return ""


def build_late_window_text(
    chunk_text: str,
    context_text: str,
    sibling_texts: list[str],
    budget_tokens: int,
    counter: TokenCounter | None = None,
    *,
    max_input_tokens: int = 0,
    document_prefix: str = "",
) -> str:
    """Build a late-window embedding input for one chunk."""
    counter = counter or get_token_counter()
    target = embed_text(chunk_text, context_text or "")
    if (
        max_input_tokens > 0
        and counter.count(document_prefix + target) > max_input_tokens
    ):
        generated_context = _fit_context(
            context_text.strip(),
            document_prefix,
            f"\n\n{chunk_text}",
            max_input_tokens,
            max_input_tokens,
            counter,
        )
        target = embed_text(chunk_text, generated_context)

    if budget_tokens <= 0:
        return target
    joined = "\n\n".join(text for text in sibling_texts if text.strip())
    if not joined.strip():
        return target
    leading = "Document context:\n"
    trailing = f"\n\nTarget chunk:\n{target}"
    prefix = _fit_context(
        joined,
        document_prefix + leading,
        trailing,
        budget_tokens,
        max_input_tokens,
        counter,
    )
    return f"{leading}{prefix}{trailing}" if prefix else target


def late_window_inputs(
    items: list[LateChunkItem],
    siblings_by_owner: dict[
        tuple[str | None, str | None], list[tuple[str, int, str]]
    ],
    budget_tokens: int,
    counter: TokenCounter | None = None,
    *,
    max_input_tokens: int = 0,
    document_prefix: str = "",
) -> list[str]:
    """Build late-window embedding inputs for a batch of chunks."""
    tok_counter = counter or get_token_counter()
    out: list[str] = []
    for item in items:
        siblings = [
            text
            for cid, _, text in sorted(
                siblings_by_owner.get(item.owner, []),
                key=lambda e: (e[1], e[0]),
            )
            if cid != item.chunk_id
        ]
        out.append(
            build_late_window_text(
                item.text,
                item.context_text,
                siblings,
                budget_tokens,
                tok_counter,
                max_input_tokens=max_input_tokens,
                document_prefix=document_prefix,
            )
        )
    return out
