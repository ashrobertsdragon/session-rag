"""Late-chunking-style document windowing for pooled embedding backends.

True Jina late chunking pools per-chunk vectors from token embeddings of
the whole document, which needs token-level model output that
OpenAI-compatible embedding APIs do not expose. This module implements
the closest approximation available to pooled backends: each chunk is
embedded with a truncated window of its owner document's sibling chunks
prepended, so the vector carries surrounding document context without
any generated description.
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
    owner: tuple[str | None, str | None]
    chunk_id: str
    chunk_index: int
    text: str
    context_text: str = ""


def build_late_window_text(
    chunk_text: str,
    context_text: str,
    sibling_texts: list[str],
    budget_tokens: int,
    counter: TokenCounter | None = None,
) -> str:
    target = embed_text(chunk_text, context_text or "")
    if budget_tokens <= 0:
        return target
    joined = "\n\n".join(text for text in sibling_texts if text.strip())
    if not joined.strip():
        return target
    prefix, _ = prepare_text_for_embedding(
        joined, "", budget_tokens, counter or get_token_counter()
    )
    if not prefix.strip():
        return target
    return f"Document context:\n{prefix}\n\nTarget chunk:\n{target}"


def late_window_inputs(
    items: list[LateChunkItem],
    siblings_by_owner: dict[tuple[str | None, str | None], list[tuple[str, int, str]]],
    budget_tokens: int,
    counter: TokenCounter | None = None,
) -> list[str]:
    tok_counter = counter or get_token_counter()
    out: list[str] = []
    for item in items:
        siblings = [
            text
            for cid, _, text in sorted(
                siblings_by_owner.get(item.owner, []), key=lambda e: (e[1], e[0])
            )
            if cid != item.chunk_id
        ]
        out.append(
            build_late_window_text(
                item.text, item.context_text, siblings, budget_tokens, tok_counter
            )
        )
    return out
