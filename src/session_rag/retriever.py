"""Per-project retrieval layer.

Built-in FTS5 (BM25), pluggable external vector retriever (RRF),
and progressive disclosure.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shlex
import subprocess
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime
from typing import Any, Protocol

from session_rag.chunking import extract_body_snippet
from session_rag.config import VALID_RETRIEVER_MODES, AppConfig
from session_rag.embedding_sync import read_project_embedding_status
from session_rag.embeddings import (
    EmbeddingError,
    EmbeddingProvider,
    create_embedder,
    prepare_text_for_embedding,
)
from session_rag.filters import normalize_search_bound, parse_search_instant
from session_rag.graph import traverse
from session_rag.graph_rank import rank_reached
from session_rag.models import (
    VALID_SEARCH_LEVELS,
    VALID_TEMPORAL_ORDERS,
    SearchFilters,
    SearchHit,
    SummaryHit,
)
from session_rag.project_resolver import GLOBAL_SLUG, ProjectResolver
from session_rag.rerank import Reranker, create_reranker
from session_rag.store import ProjectCatalog, RegistryStore
from session_rag.topics import summarize_topic
from session_rag.uris import (
    artifact_uri,
    chunk_uri,
    entities_uri,
    parse_evidence_uri,
    session_turns_uri,
    topics_uri,
)
from session_rag.vector_store import QdrantVectorStore, VectorStoreError

logger = logging.getLogger(__name__)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")

_TEMPORAL_POOL_MIN = 64
_EXPANSION_CHILDREN = 3
_ENTITY_LINKED_PER_SEED = 5

type CatalogLookup = Callable[[str], ProjectCatalog | None]
type SqlValue = str | int | None


def _sql_instant(value: str | None) -> str | None:
    instant = parse_search_instant(value)
    return instant.isoformat(timespec="microseconds") if instant else None


@contextmanager
def _read_catalogs(
    cfg: AppConfig, existing: CatalogLookup | None = None
) -> Generator[CatalogLookup, None, None]:
    if existing is not None:
        yield existing
        return
    with ExitStack() as stack:
        catalogs: dict[str, ProjectCatalog | None] = {}

        def lookup(slug: str) -> ProjectCatalog | None:
            if slug not in catalogs:
                directory = cfg.project_dir(slug)
                catalog = None
                if (directory / "catalog.sqlite").is_file():
                    catalog = stack.enter_context(
                        ProjectCatalog(directory, slug, read_only=True)
                    )
                    catalog.con.create_function(
                        "utc_instant", 1, _sql_instant, deterministic=True
                    )
                catalogs[slug] = catalog
            return catalogs[slug]

        yield lookup


def _order_temporally[T: (SearchHit, SummaryHit)](
    hits: list[T], order: str, limit: int
) -> list[T]:
    """Order-then-limit by hit timestamp; undated hits sink last (stable)."""
    dated: list[tuple[datetime, T]] = []
    undated: list[T] = []
    for h in hits:
        start, end = h.timestamp_start, h.timestamp_end
        first, fallback = (end, start) if order == "newest" else (start, end)
        instant = parse_search_instant(first) or parse_search_instant(fallback)
        if instant is None:
            undated.append(h)
        else:
            dated.append((instant, h))
    dated.sort(key=lambda kv: kv[0], reverse=(order == "newest"))
    return ([h for _, h in dated] + undated)[:limit]


def _temporal_pool_limit(limit: int, candidate_multiplier: int) -> int:
    return max(limit * max(1, candidate_multiplier), _TEMPORAL_POOL_MIN)


def _view_filter_clauses(
    filters: SearchFilters, alias: str
) -> tuple[list[str], list[SqlValue]]:
    clauses: list[str] = []
    params: list[SqlValue] = []
    for column, values in (
        ("git_branch", filters.branches),
        ("model", filters.models),
        ("profile", filters.profiles),
        ("agent_role", filters.agent_roles),
    ):
        if values:
            ph = ",".join("?" for _ in values)
            clauses.append(f"{alias}.{column} IN ({ph})")
            params.extend(values)
    if filters.roles:
        ph = ",".join("?" for _ in filters.roles)
        clauses.append(
            f"""EXISTS (
                SELECT 1 FROM turns t
                WHERE t.session_uid = {alias}.session_uid
                  AND t.turn_index BETWEEN {alias}.turn_start"""
            f""" AND {alias}.turn_end
                  AND t.role IN ({ph})
            )"""
        )
        params.extend(filters.roles)
    if filters.tools:
        ph = ",".join("?" for _ in filters.tools)
        clauses.append(
            f"EXISTS (SELECT 1 FROM json_each({alias}.tool_names_json)"
            f" WHERE value IN ({ph}))"
        )
        params.extend(filters.tools)
    if filters.has_tools is True:
        clauses.append(f"{alias}.has_tool_calls != 0")
    elif filters.has_tools is False:
        clauses.append(f"{alias}.has_tool_calls = 0")
    if filters.exclude_sessions:
        ph = ",".join("?" for _ in filters.exclude_sessions)
        clauses.append(
            f"""({alias}.session_uid IS NULL OR {alias}.session_uid"""
            f""" NOT IN ({ph}))
            AND ({alias}.session_id IS NULL OR {alias}.session_id"""
            f""" NOT IN ({ph}))"""
        )
        params.extend(filters.exclude_sessions)
        params.extend(filters.exclude_sessions)
    return clauses, params


def _time_filter_clauses(
    filters: SearchFilters, alias: str
) -> tuple[list[str], list[str | None]]:
    clauses = []
    params = []
    start = f"utc_instant({alias}.timestamp_start)"
    end = f"utc_instant({alias}.timestamp_end)"
    for bound, operator in (
        (normalize_search_bound(filters.since), ">="),
        (normalize_search_bound(filters.until, end_of_day=True), "<="),
    ):
        if bound:
            clauses.append(f"({end} {operator} ? OR {start} {operator} ?)")
            instant = _sql_instant(bound)
            params.extend((instant, instant))
    return clauses, params


def _search_order_sql(filters: SearchFilters, alias: str) -> str:
    start = f"utc_instant({alias}.timestamp_start)"
    end = f"utc_instant({alias}.timestamp_end)"
    if filters.order == "newest":
        return f"COALESCE({end}, {start}) DESC NULLS LAST, rank_score ASC"
    if filters.order == "oldest":
        return f"COALESCE({start}, {end}) ASC NULLS LAST, rank_score ASC"
    return "rank_score ASC"


def _record_filter_clauses(
    filters: SearchFilters, alias: str
) -> tuple[list[str], list[SqlValue]]:
    clauses: list[str] = []
    params: list[SqlValue] = []
    if filters.harnesses:
        ph = ",".join("?" for _ in filters.harnesses)
        clauses.append(f"{alias}.harness IN ({ph})")
        params.extend(filters.harnesses)
    if filters.record_kinds:
        ph = ",".join("?" for _ in filters.record_kinds)
        clauses.append(f"{alias}.record_kind IN ({ph})")
        params.extend(filters.record_kinds)
    if filters.excludes_subagents():
        clauses.append(f"{alias}.record_kind != 'subagent_transcript'")
    time_clauses, time_params = _time_filter_clauses(filters, alias)
    clauses.extend(time_clauses)
    params.extend(time_params)
    return clauses, params


def _chunk_filter_clauses(
    filters: SearchFilters, alias: str
) -> tuple[list[str], list[SqlValue]]:
    clauses, params = _record_filter_clauses(filters, alias)
    view_clauses, view_params = _view_filter_clauses(filters, alias)
    clauses.extend(view_clauses)
    params.extend(view_params)
    return clauses, params


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def _deduplicate_hits[T: (SearchHit, SummaryHit)](hits: list[T]) -> list[T]:
    seen: set[str] = set()
    unique: list[T] = []
    for hit in hits:
        key = _normalize_text(hit.text)
        if key in seen:
            continue
        seen.add(key)
        unique.append(hit)
    return unique


def _word_jaccard(first: frozenset[str], second: frozenset[str]) -> float:
    if not first and not second:
        return 1.0
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def _mmr_select[T: (SearchHit, SummaryHit)](
    hits: list[T], mmr_lambda: float, limit: int
) -> list[T]:
    if len(hits) <= 1 or limit <= 1:
        return hits[:limit]
    floor = min(0.0, min(hit.score for hit in hits))
    span = max(hit.score for hit in hits) - floor
    relevance = [
        (hit.score - floor) / span if span > 0 else 0.0 for hit in hits
    ]
    token_sets = [
        frozenset(_WORD_TOKEN_RE.findall(_normalize_text(hit.text)))
        for hit in hits
    ]
    order = sorted(range(len(hits)), key=lambda i: relevance[i], reverse=True)
    selected = [order[0]]
    remaining = order[1:]
    while remaining and len(selected) < limit:
        best: int | None = None
        best_value = float("-inf")
        for i in remaining:
            novelty = max(
                _word_jaccard(token_sets[i], token_sets[j]) for j in selected
            )
            value = mmr_lambda * relevance[i] - (1.0 - mmr_lambda) * novelty
            if best is None or value > best_value:
                best = i
                best_value = value
        selected.append(best if best is not None else remaining[0])
        remaining.remove(selected[-1])
    return [hits[i] for i in selected]


class Retriever(Protocol):
    """Pluggable per-project search over session history."""

    def search(
        self,
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int = 8,
    ) -> list[SearchHit]:
        """Search a project and return ranked chunk hits."""
        ...


def build_fts_query(raw_query: str) -> str:
    """Escape free-form text into a safe FTS5 MATCH expression."""
    tokens = _FTS_TOKEN_RE.findall(raw_query)
    if not tokens:
        return ""
    quoted = ['"' + t.replace('"', '""') + '"' for t in tokens[:16]]

    joiner = " OR " if len(quoted) > 3 else " AND "
    return joiner.join(quoted)


class Fts5Retriever:
    """Built-in per-project SQLite FTS5 BM25 retriever."""

    def __init__(self, cfg: AppConfig) -> None:
        """Store the application config."""
        self.cfg = cfg

    def _search_single_catalog(
        self,
        catalog: ProjectCatalog,
        fts_expr: str,
        filters: SearchFilters,
        limit: int,
        raw_query: str = "",
    ) -> list[SearchHit]:
        clauses, params = _chunk_filter_clauses(filters, "c")
        clauses.insert(0, "chunks_fts MATCH ?")
        params.insert(0, fts_expr)

        where_sql = " AND ".join(clauses)
        params.append(limit)

        rows = catalog.con.execute(
            """
            SELECT
                c.*,
                bm25(chunks_fts, 0.0, 1.0, 0.0, 4.0, 3.0, 2.0,"""
            f""" 2.0, 1.0, 2.0) AS rank_score,
                snippet(chunks_fts, 7, '[', ']', ' … ', 28) AS match_snippet
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            WHERE {where_sql}
            ORDER BY {_search_order_sql(filters, "c")}
            LIMIT ?
            """,
            params,
        ).fetchall()

        hits: list[SearchHit] = []
        for r in rows:
            raw_rank = float(r["rank_score"])
            score = (
                -raw_rank / (1.0 - raw_rank)
                if raw_rank < 0
                else 1.0 / (1.0 + raw_rank)
            )
            hits.append(
                SearchHit(
                    chunk_id=str(r["chunk_id"]),
                    score=score,
                    source="fts5",
                    project_slug=str(r["project_slug"]),
                    harness=str(r["harness"]),
                    record_kind=str(r["record_kind"]),
                    session_uid=r["session_uid"],
                    artifact_uid=r["artifact_uid"],
                    session_id=r["session_id"],
                    title=r["title"],
                    artifact_name=r["artifact_name"],
                    git_branch=r["git_branch"],
                    model=r["model"],
                    turn_start=r["turn_start"],
                    turn_end=r["turn_end"],
                    timestamp_start=r["timestamp_start"],
                    timestamp_end=r["timestamp_end"],
                    snippet=str(
                        r["match_snippet"]
                        or extract_body_snippet(str(r["text"]), query=raw_query)
                    ),
                    text=str(r["text"]),
                    tool_names=json.loads(r["tool_names_json"] or "[]"),
                )
            )
        return hits

    def search(
        self,
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int = 8,
        *,
        catalog_for: CatalogLookup | None = None,
    ) -> list[SearchHit]:
        """Search project chunks with FTS5 BM25."""
        fetch = (
            _temporal_pool_limit(limit, self.cfg.retriever.candidate_multiplier)
            if filters.is_temporal_order()
            else limit
        )
        with _read_catalogs(self.cfg, catalog_for) as lookup:
            hits, _ = self._rank_catalogs(
                self._search_single_catalog,
                lookup,
                project_slug,
                query,
                filters,
                limit,
                fetch,
            )
        return hits

    def _search_passages_catalog(
        self,
        catalog: ProjectCatalog,
        fts_expr: str,
        filters: SearchFilters,
        limit: int,
        raw_query: str = "",
    ) -> list[SearchHit]:
        clauses, params = _chunk_filter_clauses(filters, "c")
        clauses.insert(0, "passages_fts MATCH ?")
        params.insert(0, fts_expr)

        where_sql = " AND ".join(clauses)

        rows = catalog.con.execute(
            f"""
            SELECT
                c.*,
                p.passage_id AS passage_id,
                p.text AS passage_text,
                bm25(passages_fts, 0.0, 1.0) AS rank_score,
                snippet(passages_fts, 1, '[', ']', ' … ', 28) AS match_snippet
            FROM passages_fts
            JOIN passages p ON p.passage_id = passages_fts.passage_id
            JOIN chunks c ON c.chunk_id = p.chunk_id
            WHERE {where_sql}
            ORDER BY {_search_order_sql(filters, "c")}
            """,
            params,
        )

        hits: list[SearchHit] = []
        seen: set[str] = set()
        for r in rows:
            chunk_id = str(r["chunk_id"])
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            raw_rank = float(r["rank_score"])
            score = (
                -raw_rank / (1.0 - raw_rank)
                if raw_rank < 0
                else 1.0 / (1.0 + raw_rank)
            )
            passage_snippet = str(r["match_snippet"] or "")
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    score=score,
                    source="passages_fts",
                    project_slug=str(r["project_slug"]),
                    harness=str(r["harness"]),
                    record_kind=str(r["record_kind"]),
                    session_uid=r["session_uid"],
                    artifact_uid=r["artifact_uid"],
                    session_id=r["session_id"],
                    title=r["title"],
                    artifact_name=r["artifact_name"],
                    git_branch=r["git_branch"],
                    model=r["model"],
                    turn_start=r["turn_start"],
                    turn_end=r["turn_end"],
                    timestamp_start=r["timestamp_start"],
                    timestamp_end=r["timestamp_end"],
                    snippet=passage_snippet
                    or extract_body_snippet(str(r["text"]), query=raw_query),
                    text=str(r["text"]),
                    tool_names=json.loads(r["tool_names_json"] or "[]"),
                    passage_id=str(r["passage_id"]),
                    passage_snippet=passage_snippet or None,
                    passage_text=str(r["passage_text"]),
                )
            )
            if len(hits) >= limit:
                break
        return hits

    def search_passages(
        self,
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int = 8,
        *,
        catalog_for: CatalogLookup | None = None,
    ) -> list[SearchHit]:
        """Rank passages and return deduplicated parent chunks."""
        fetch = _temporal_pool_limit(
            limit, self.cfg.retriever.candidate_multiplier
        )
        with _read_catalogs(self.cfg, catalog_for) as lookup:
            hits, _ = self._rank_catalogs(
                self._search_passages_catalog,
                lookup,
                project_slug,
                query,
                filters,
                limit,
                fetch,
            )
        return hits

    def _search_summaries_catalog(
        self,
        catalog: ProjectCatalog,
        fts_expr: str,
        filters: SearchFilters,
        limit: int,
        raw_query: str = "",
    ) -> list[SummaryHit]:
        clauses, params = _record_filter_clauses(filters, "s")
        clauses.insert(0, "summaries_fts MATCH ?")
        params.insert(0, fts_expr)

        if filters.has_view_filters():
            owner_clauses, owner_params = _view_filter_clauses(filters, "c2")
            owner_sql = (
                " AND ".join(owner_clauses) if owner_clauses else "1 = 1"
            )
            clauses.append(
                f"""EXISTS (
                    SELECT 1 FROM chunks c2
                    WHERE (c2.session_uid = s.session_uid OR c2.artifact_uid"""
                f""" = s.artifact_uid)
                      AND ({owner_sql})
                )"""
            )
            params.extend(owner_params)

        where_sql = " AND ".join(clauses)
        params.append(limit)

        rows = catalog.con.execute(
            f"""
            SELECT
                s.*,
                bm25(summaries_fts, 0.0, 1.0, 4.0, 1.0) AS rank_score,
                snippet(summaries_fts, 3, '[', ']', ' … ', 28) AS match_snippet
            FROM summaries_fts
            JOIN summaries s ON s.summary_id = summaries_fts.summary_id
            WHERE {where_sql}
            ORDER BY {_search_order_sql(filters, "s")}
            LIMIT ?
            """,
            params,
        ).fetchall()

        hits: list[SummaryHit] = []
        for r in rows:
            raw_rank = float(r["rank_score"])
            score = (
                -raw_rank / (1.0 - raw_rank)
                if raw_rank < 0
                else 1.0 / (1.0 + raw_rank)
            )
            hits.append(
                SummaryHit(
                    summary_id=str(r["summary_id"]),
                    level=str(r["level"]),
                    score=score,
                    source="summaries_fts",
                    project_slug=str(r["project_slug"]),
                    harness=str(r["harness"]),
                    record_kind=str(r["record_kind"]),
                    session_uid=r["session_uid"],
                    artifact_uid=r["artifact_uid"],
                    title=r["title"],
                    timestamp_start=r["timestamp_start"],
                    timestamp_end=r["timestamp_end"],
                    snippet=str(
                        r["match_snippet"]
                        or extract_body_snippet(str(r["text"]), query=raw_query)
                    ),
                    text=str(r["text"]),
                )
            )
        return hits

    def _rank_children(
        self,
        catalog: ProjectCatalog,
        owner_predicate: str,
        owner_id: str,
        fts_expr: str,
        raw_query: str,
        filters: SearchFilters,
    ) -> list[dict[str, str]]:
        """Rank query-matching evidence for a summary or graph owner."""
        extra_clauses, extra_params = _chunk_filter_clauses(filters, "c")
        predicates = ["chunks_fts MATCH ?", owner_predicate, *extra_clauses]
        rows = catalog.con.execute(
            """
            SELECT c.chunk_id, c.text, snippet(chunks_fts, 7, '[', ']',"""
            f""" ' … ', 24) AS match_snippet
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            WHERE {" AND ".join(predicates)}
            ORDER BY bm25(chunks_fts) ASC
            LIMIT ?
            """,
            [fts_expr, owner_id, *extra_params, _EXPANSION_CHILDREN],
        ).fetchall()
        return [
            {
                "chunk_id": str(r["chunk_id"]),
                "snippet": str(
                    r["match_snippet"]
                    or extract_body_snippet(r["text"], query=raw_query)
                ),
            }
            for r in rows
        ]

    def _search_topics_catalog(
        self,
        catalog: ProjectCatalog,
        fts_expr: str,
        filters: SearchFilters,
        limit: int,
        raw_query: str = "",
    ) -> list[SummaryHit]:
        clauses, params = _chunk_filter_clauses(filters, "c")
        where_sql = " AND ".join(["chunks_fts MATCH ?", *clauses])
        rows = catalog.con.execute(
            f"""
            WITH matches AS MATERIALIZED (
                SELECT m.topic_id, c.session_uid, c.chunk_id, c.text,
                    s.started_at, s.ended_at,
                    bm25(chunks_fts) AS rank_score,
                    snippet(chunks_fts, 7, '[', ']', ' … ', 28) AS match_snippet
                FROM chunks_fts
                JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                JOIN topic_members m ON m.session_uid = c.session_uid
                JOIN sessions s ON s.session_uid = c.session_uid
                WHERE {where_sql}
            ),
            best_matches AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY topic_id ORDER BY rank_score, chunk_id
                ) AS match_number
                FROM matches
            ),
            members AS (
                SELECT topic_id, json_group_array(DISTINCT session_uid) AS uids,
                    MIN(utc_instant(started_at)) AS timestamp_start,
                    MAX(utc_instant(ended_at)) AS timestamp_end
                FROM matches
                GROUP BY topic_id
            )
            SELECT t.branch, b.rank_score, b.match_snippet, b.text, m.uids
            FROM members m
            JOIN topics t USING (topic_id)
            JOIN best_matches b USING (topic_id)
            WHERE b.match_number = 1
            ORDER BY {_search_order_sql(filters, "m")}, m.topic_id
            LIMIT ?
            """,
            [fts_expr, *params, limit],
        ).fetchall()

        hits: list[SummaryHit] = []
        for row in rows:
            member_rows = catalog.con.execute(
                """
                SELECT session_uid, harness, title, started_at, ended_at
                FROM sessions
                WHERE session_uid IN (SELECT value FROM json_each(?))
                ORDER BY session_uid
                """,
                (row["uids"],),
            ).fetchall()
            draft = summarize_topic(
                str(row["branch"]), [dict(r) for r in member_rows]
            )
            raw_rank = float(row["rank_score"])
            score = (
                -raw_rank / (1.0 - raw_rank)
                if raw_rank < 0
                else 1.0 / (1.0 + raw_rank)
            )
            hits.append(
                SummaryHit(
                    summary_id=draft.topic_id,
                    level="topic",
                    score=score,
                    source="topics_fts",
                    project_slug=catalog.project_slug,
                    harness="",
                    record_kind="",
                    session_uid=None,
                    artifact_uid=None,
                    title=draft.title,
                    timestamp_start=draft.timestamp_start,
                    timestamp_end=draft.timestamp_end,
                    snippet=str(
                        row["match_snippet"]
                        or extract_body_snippet(
                            str(row["text"]), query=raw_query
                        )
                    ),
                    text=draft.text,
                    topic_branch=draft.branch,
                )
            )
        return hits

    def _rank_catalogs[T: (SearchHit, SummaryHit)](
        self,
        rank: Callable[[ProjectCatalog, str, SearchFilters, int, str], list[T]],
        catalog_for: CatalogLookup,
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int,
        fetch: int,
        *,
        use_effective_expr_globally: bool = False,
    ) -> tuple[list[T], str]:
        expr = build_fts_query(query)
        if not expr:
            return [], expr
        effective_expr = expr
        catalog = catalog_for(project_slug)
        hits = rank(catalog, expr, filters, fetch, query) if catalog else []
        if not hits and " AND " in expr:
            effective_expr = expr.replace(" AND ", " OR ")
            if catalog:
                hits = rank(catalog, effective_expr, filters, fetch, query)

        if filters.include_global and project_slug != GLOBAL_SLUG:
            global_catalog = catalog_for(GLOBAL_SLUG)
            if global_catalog:
                global_expr = (
                    effective_expr if use_effective_expr_globally else expr
                )
                global_limit = (
                    fetch if filters.is_temporal_order() else max(2, fetch // 2)
                )
                local_passages = {
                    hit.chunk_id
                    for hit in hits
                    if isinstance(hit, SearchHit) and hit.passage_id
                }
                hits.extend(
                    hit
                    for hit in rank(
                        global_catalog,
                        global_expr,
                        filters,
                        global_limit,
                        query,
                    )
                    if not isinstance(hit, SearchHit)
                    or hit.chunk_id not in local_passages
                )
                hits.sort(key=lambda hit: hit.score, reverse=True)
        if filters.is_temporal_order():
            hits = _order_temporally(hits, filters.order, limit)
        return hits[:limit], effective_expr

    def search_topics(
        self,
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int = 8,
        *,
        catalog_for: CatalogLookup | None = None,
    ) -> list[SummaryHit]:
        """Search workstream topics with member evidence expansion."""
        return self._search_summaries(
            self._search_topics_catalog,
            project_slug,
            query,
            filters,
            limit,
            catalog_for,
        )

    def search_sessions(
        self,
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int = 8,
        *,
        catalog_for: CatalogLookup | None = None,
    ) -> list[SummaryHit]:
        """Search summaries and expand each hit to evidence chunks."""
        return self._search_summaries(
            self._search_summaries_catalog,
            project_slug,
            query,
            filters,
            limit,
            catalog_for,
        )

    def _search_summaries(
        self,
        rank: Callable[
            [ProjectCatalog, str, SearchFilters, int, str], list[SummaryHit]
        ],
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int,
        catalog_for: CatalogLookup | None,
    ) -> list[SummaryHit]:
        fetch = (
            _temporal_pool_limit(limit, self.cfg.retriever.candidate_multiplier)
            if filters.is_temporal_order()
            else limit
        )
        with _read_catalogs(self.cfg, catalog_for) as lookup:
            hits, expr = self._rank_catalogs(
                rank,
                lookup,
                project_slug,
                query,
                filters,
                limit,
                fetch,
                use_effective_expr_globally=True,
            )
            for hit in hits:
                if hit.level == "topic":
                    predicate = (
                        "c.session_uid IN (SELECT session_uid"
                        " FROM topic_members WHERE topic_id = ?)"
                    )
                    owner_id = hit.summary_id
                elif hit.session_uid:
                    predicate, owner_id = "c.session_uid = ?", hit.session_uid
                elif hit.artifact_uid:
                    predicate, owner_id = "c.artifact_uid = ?", hit.artifact_uid
                else:
                    continue
                catalog = lookup(hit.project_slug)
                if catalog:
                    hit.child_chunks = self._rank_children(
                        catalog, predicate, owner_id, expr, query, filters
                    )
        return hits


class HybridRetriever:
    """Fuse FTS5, Qdrant vectors, and external results via RRF."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        embedder: EmbeddingProvider | None = None,
        vector_store: QdrantVectorStore | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        """Store config and optional injected backends."""
        self.cfg = cfg
        self.fts = Fts5Retriever(cfg)
        self._injected_embedder = embedder
        self._injected_store = vector_store
        self._injected_reranker = reranker

    def _query_qdrant(
        self,
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int,
    ) -> list[tuple[str, str, float]]:
        has_injected = (
            self._injected_embedder is not None
            and self._injected_store is not None
        )
        if not self.cfg.embeddings.enabled and not has_injected:
            return []

        emb = self._injected_embedder
        store = self._injected_store
        owns_emb = emb is None
        owns_store = store is None
        try:
            if emb is None:
                emb = create_embedder(self.cfg, for_query=True)
            if store is None:
                store = QdrantVectorStore(
                    self.cfg.qdrant,
                    self.cfg.qdrant_collection_name(),
                    for_query=True,
                )
            qvec = emb.embed_query(query)
            return store.search(
                qvec,
                project_slug,
                filters,
                limit=limit,
                score_threshold=self.cfg.retriever.vector_score_threshold,
            )
        except (EmbeddingError, VectorStoreError, Exception) as exc:
            logger.warning(
                "Qdrant semantic retrieval failed; falling back: %s", exc
            )
            return []
        finally:
            if owns_emb and emb is not None:
                emb.close()
            if owns_store and store is not None:
                store.close()

    def _query_external(
        self,
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int,
    ) -> list[tuple[str, float]]:
        cmd_str = self.cfg.retriever.external_command
        if not cmd_str:
            return []
        req = {
            "project_slug": project_slug,
            "query": query,
            "limit": limit,
            "filters": {
                "harnesses": filters.harnesses,
                "record_kinds": filters.record_kinds,
                "since": normalize_search_bound(filters.since),
                "until": normalize_search_bound(filters.until, end_of_day=True),
                "include_subagents": filters.include_subagents,
                "branches": filters.branches,
                "models": filters.models,
                "profiles": filters.profiles,
                "agent_roles": filters.agent_roles,
                "roles": filters.roles,
                "tools": filters.tools,
                "has_tools": filters.has_tools,
                "exclude_sessions": filters.exclude_sessions,
            },
        }
        try:
            proc = subprocess.run(
                shlex.split(cmd_str),
                input=json.dumps(req),
                capture_output=True,
                text=True,
                timeout=self.cfg.retriever.external_timeout_seconds,
                check=False,
            )
            if proc.returncode != 0:
                logger.warning(
                    "External retriever exited %d: %s",
                    proc.returncode,
                    proc.stderr[:200],
                )
                return []
            raw = json.loads(proc.stdout)
            if not isinstance(raw, list):
                return []
            out: list[tuple[str, float]] = []
            for item in raw:
                if isinstance(item, dict) and item.get("chunk_id"):
                    out.append(
                        (str(item["chunk_id"]), float(item.get("score", 0.0)))
                    )
            return out
        except Exception as exc:
            logger.warning("External retriever failed: %s", exc)
            return []

    def _load_chunks_by_pairs(
        self,
        pairs: list[tuple[str, str]],
        *,
        catalog_for: CatalogLookup,
        default_source: str = "external",
        query: str = "",
        filters: SearchFilters | None = None,
    ) -> dict[str, SearchHit]:
        if not pairs:
            return {}
        by_slug: dict[str, list[str]] = {}
        for slug, cid in pairs:
            cids = by_slug.setdefault(slug, [])
            if cid not in cids:
                cids.append(cid)

        out: dict[str, SearchHit] = {}
        for slug, chunk_ids in by_slug.items():
            catalog = catalog_for(slug)
            if catalog is None:
                continue
            ph = ",".join("?" for _ in chunk_ids)
            predicates = [f"chunk_id IN ({ph})"]
            args: list[Any] = list(chunk_ids)
            if filters is not None:
                extra_clauses, extra_params = _chunk_filter_clauses(
                    filters, "chunks"
                )
                predicates.extend(extra_clauses)
                args.extend(extra_params)
            rows = catalog.con.execute(
                f"SELECT * FROM chunks WHERE {' AND '.join(predicates)}", args
            ).fetchall()
            for r in rows:
                txt = str(r["text"])
                out[str(r["chunk_id"])] = SearchHit(
                    chunk_id=str(r["chunk_id"]),
                    score=0.0,
                    source=default_source,
                    project_slug=str(r["project_slug"]),
                    harness=str(r["harness"]),
                    record_kind=str(r["record_kind"]),
                    session_uid=r["session_uid"],
                    artifact_uid=r["artifact_uid"],
                    session_id=r["session_id"],
                    title=r["title"],
                    artifact_name=r["artifact_name"],
                    git_branch=r["git_branch"],
                    model=r["model"],
                    turn_start=r["turn_start"],
                    turn_end=r["turn_end"],
                    timestamp_start=r["timestamp_start"],
                    timestamp_end=r["timestamp_end"],
                    snippet=extract_body_snippet(txt, query=query),
                    text=txt,
                    tool_names=json.loads(r["tool_names_json"] or "[]"),
                )
        return out

    def _fallback_owner_chunks(
        self,
        catalog: ProjectCatalog,
        owner_col: str,
        owner_uid: str,
        filters: SearchFilters,
    ) -> list[str]:
        predicates = [f"c.{owner_col} = ?"]
        args: list[Any] = [owner_uid]
        extra_clauses, extra_params = _chunk_filter_clauses(filters, "c")
        predicates.extend(extra_clauses)
        args.extend(extra_params)
        rows = catalog.con.execute(
            f"""
            SELECT c.chunk_id AS chunk_id FROM chunks c
            WHERE {" AND ".join(predicates)}
            ORDER BY COALESCE(utc_instant(c.timestamp_end),"""
            """ utc_instant(c.timestamp_start)) DESC,
                c.chunk_id ASC
            LIMIT ?
            """,
            [*args, _EXPANSION_CHILDREN],
        ).fetchall()
        return [str(r["chunk_id"]) for r in rows]

    def _entity_linked_chunks(
        self,
        seeds: list[SearchHit],
        exclude: list[str],
        filters: SearchFilters,
        catalog_for: CatalogLookup,
    ) -> list[tuple[str, str]]:
        """Rank chunks by entities shared with seeds."""
        capped = seeds[: max(self.cfg.retriever.graph_max_seeds, 1)]
        by_slug: dict[str, list[str]] = {}
        for hit in capped:
            by_slug.setdefault(hit.project_slug, []).append(hit.chunk_id)
        out: list[tuple[str, str]] = []
        seen = set(exclude) | {hit.chunk_id for hit in seeds}
        for slug, cids in sorted(by_slug.items()):
            catalog = catalog_for(slug)
            if catalog is None:
                continue
            ph = ",".join("?" for _ in cids)
            cap = _ENTITY_LINKED_PER_SEED * len(cids)
            predicates, args = _chunk_filter_clauses(filters, "c")
            predicates[:0] = [
                f"m1.chunk_id IN ({ph})",
                "m2.chunk_id NOT IN (SELECT value FROM json_each(?))",
            ]
            rows = catalog.con.execute(
                f"""
                SELECT m2.chunk_id AS chunk_id, COUNT(*) AS shared
                FROM entity_mentions m1
                JOIN entity_mentions m2 ON m2.entity_id = m1.entity_id
                JOIN chunks c ON c.chunk_id = m2.chunk_id
                WHERE {" AND ".join(predicates)}
                GROUP BY m2.chunk_id
                ORDER BY shared DESC, m2.chunk_id ASC
                LIMIT ?
                """,
                [*cids, json.dumps(sorted(seen)), *args, cap],
            ).fetchall()
            for r in rows:
                cid = str(r["chunk_id"])
                seen.add(cid)
                out.append((slug, cid))
        return out

    def _expand_with_graph(
        self,
        seeds: list[SearchHit],
        query: str,
        filters: SearchFilters,
        fetch_limit: int,
        catalog_for: CatalogLookup,
    ) -> list[SearchHit]:
        """Fuse seed hits with bounded graph-traversal candidates via RRF.

        Seed chunks map to their owner sessions/artifacts, the deterministic
        activity graph is traversed for one or two hops, and seed plus
        reached owners contribute query-matching evidence topped up with
        their most recent chunks; chunks sharing extracted entities with
        seeds join the same graph leg afterwards. Graph-only hits carry
        source "graph". Reached owners are ordered by breadth-first decay
        scores, or by Personalized PageRank when graph_ranker is "ppr".
        """
        rcfg = self.cfg.retriever
        if not seeds or rcfg.graph_max_hops < 1:
            return seeds
        seed_nodes: dict[tuple[str, str, str], float] = {}
        for hit in seeds[: max(rcfg.graph_max_seeds, 1)]:
            node: tuple[str, str] | None = None
            if hit.session_uid:
                node = ("session", hit.session_uid)
            elif hit.artifact_uid:
                node = ("artifact", hit.artifact_uid)
            if node is None:
                continue
            key = (hit.project_slug, node[0], node[1])
            seed_nodes[key] = max(seed_nodes.get(key, float("-inf")), hit.score)
        if not seed_nodes:
            return seeds
        by_slug: dict[str, dict[tuple[str, str], float]] = {}
        for (slug, ntype, nid), score in seed_nodes.items():
            by_slug.setdefault(slug, {})[(ntype, nid)] = score
        reached: dict[tuple[str, str, str], float] = {}
        for slug, group in by_slug.items():
            catalog = catalog_for(slug)
            if catalog is None:
                continue
            if rcfg.graph_ranker == "ppr":
                local = rank_reached(
                    group,
                    rcfg.graph_max_hops,
                    catalog.graph_neighbors,
                    rcfg.graph_relation_weights,
                    rcfg.graph_max_neighbors,
                    rcfg.graph_max_nodes,
                    damping=rcfg.graph_ppr_damping,
                )
            else:
                local = traverse(
                    group,
                    rcfg.graph_max_hops,
                    catalog.graph_neighbors,
                    rcfg.graph_relation_weights,
                    rcfg.graph_hop_decay,
                    rcfg.graph_max_neighbors,
                    rcfg.graph_max_nodes,
                )
            for node, score in local.items():
                key = (slug, node[0], node[1])
                reached[key] = max(reached.get(key, 0.0), score)
        fts_expr = build_fts_query(query)
        seed_ids = {hit.chunk_id for hit in seeds}
        queue: list[tuple[float, tuple[str, str, str], bool]] = [
            (score, key, True) for key, score in seed_nodes.items()
        ]
        queue.extend((score, key, False) for key, score in reached.items())
        queue.sort(key=lambda item: (not item[2], -item[0], item[1]))
        pairs: list[tuple[str, str]] = []
        child_order: list[str] = []
        if not fts_expr:
            return seeds
        for _, (slug, ntype, nid), is_seed_owner in queue:
            if ntype == "branch":
                continue
            catalog = catalog_for(slug)
            if catalog is None:
                continue
            owner_col = "session_uid" if ntype == "session" else "artifact_uid"
            child_ids = [
                child["chunk_id"]
                for child in self.fts._rank_children(
                    catalog, f"c.{owner_col} = ?", nid, fts_expr, query, filters
                )
            ]
            if len(child_ids) < _EXPANSION_CHILDREN:
                for fallback_id in self._fallback_owner_chunks(
                    catalog, owner_col, nid, filters
                ):
                    if fallback_id not in child_ids:
                        child_ids.append(fallback_id)
                    if len(child_ids) >= _EXPANSION_CHILDREN:
                        break
            for cid in child_ids:
                if cid in child_order:
                    continue
                if is_seed_owner and cid in seed_ids:
                    continue
                child_order.append(cid)
                pairs.append((slug, cid))
        for slug, cid in self._entity_linked_chunks(
            seeds, child_order, filters, catalog_for
        ):
            child_order.append(cid)
            pairs.append((slug, cid))
        if not pairs:
            return seeds
        loaded = self._load_chunks_by_pairs(
            pairs,
            catalog_for=catalog_for,
            default_source="graph",
            query=query,
            filters=filters,
        )
        k = rcfg.rrf_k
        scores: dict[str, float] = {}
        hit_map: dict[str, SearchHit] = {}
        for rank, hit in enumerate(seeds, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (
                k + rank
            )
            hit_map[hit.chunk_id] = hit
        leg_rank = 0
        for cid in child_order:
            hit = loaded.get(cid)
            if hit is None:
                continue
            leg_rank += 1
            scores[cid] = scores.get(cid, 0.0) + rcfg.graph_weight / (
                k + leg_rank
            )
            if cid not in hit_map:
                hit.source = "graph"
                hit_map[cid] = hit
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        out = []
        for cid, fused in ranked:
            hit = hit_map[cid]
            hit.score = fused
            out.append(hit)
        return out[:fetch_limit]

    def _maybe_rerank(
        self, query: str, hits: list[SearchHit], limit: int
    ) -> list[SearchHit]:
        """Reorder the shortlist with the configured cross-encoder, if any.

        Reranking refines an existing ranking; any failure degrades to the
        input order so search never loses results to a refinement stage.
        """
        pool_size = min(self.cfg.rerank.max_candidates, len(hits))
        if pool_size <= 1:
            return hits[:limit]
        reranker = self._injected_reranker
        owns_reranker = reranker is None
        try:
            if reranker is None:
                reranker = create_reranker(self.cfg)
            if reranker is None:
                return hits[:limit]
            pool = hits[:pool_size]
            documents = [
                prepare_text_for_embedding(
                    h.passage_text or h.text,
                    "",
                    self.cfg.rerank.max_input_tokens,
                )[0]
                for h in pool
            ]
            scored = reranker.rerank(query, documents)
            by_index = {
                h.index: h.score
                for h in scored
                if 0 <= h.index < len(pool) and math.isfinite(h.score)
            }
            ranked = sorted(by_index.items(), key=lambda kv: (-kv[1], kv[0]))
            ordered: list[SearchHit] = []
            for idx, score in ranked:
                hit = pool[idx]
                hit.score = score
                if "+rerank" not in hit.source:
                    hit.source = f"{hit.source}+rerank"
                ordered.append(hit)
            seen = set(by_index)
            ordered.extend(h for i, h in enumerate(pool) if i not in seen)
            ordered.extend(hits[pool_size:])
            return ordered[:limit]
        except Exception as exc:
            logger.warning("Reranking failed; keeping fusion order: %s", exc)
            return hits[:limit]
        finally:
            if owns_reranker and reranker is not None:
                try:
                    reranker.close()
                except Exception as exc:
                    logger.warning("Could not close reranker: %s", exc)

    def search(
        self,
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int = 8,
        mode: str | None = None,
        level: str = "chunk",
        expand_graph: bool | None = None,
        *,
        catalog_for: CatalogLookup | None = None,
    ) -> list[SearchHit] | list[SummaryHit]:
        """Search history with fusion, expansion, and shaping."""
        if filters.order not in VALID_TEMPORAL_ORDERS:
            raise ValueError(
                f"Invalid temporal order {filters.order!r};"
                f" expected one of {VALID_TEMPORAL_ORDERS}"
            )
        if level not in VALID_SEARCH_LEVELS:
            raise ValueError(
                f"Invalid search level {level!r};"
                f" expected one of {VALID_SEARCH_LEVELS}"
            )
        expand = (
            self.cfg.retriever.graph_expansion
            if expand_graph is None
            else expand_graph
        )
        shaping = (
            self.cfg.retriever.deduplicate
            or self.cfg.retriever.mmr_lambda < 1.0
        )
        mult = self.cfg.retriever.candidate_multiplier
        fetch_limit = _temporal_pool_limit(limit, mult) if shaping else limit
        if (
            level in ("chunk", "passage")
            and not filters.is_temporal_order()
            and (self.cfg.rerank.enabled or self._injected_reranker is not None)
        ):
            fetch_limit = max(fetch_limit, self.cfg.rerank.max_candidates)
        with _read_catalogs(self.cfg, catalog_for) as lookup:
            if level in ("session", "topic"):
                search = (
                    self.fts.search_sessions
                    if level == "session"
                    else self.fts.search_topics
                )
                summaries = search(
                    project_slug,
                    query,
                    filters,
                    limit=fetch_limit,
                    catalog_for=lookup,
                )
                return self._shape_results(summaries, filters, limit)
            if level == "passage":
                hits = self.fts.search_passages(
                    project_slug,
                    query,
                    filters,
                    limit=fetch_limit,
                    catalog_for=lookup,
                )
            else:
                hits = self._search_inner(
                    project_slug,
                    query,
                    filters,
                    limit=fetch_limit,
                    mode=mode,
                    catalog_for=lookup,
                )
            if not filters.is_temporal_order():
                if expand:
                    hits = self._expand_with_graph(
                        hits, query, filters, fetch_limit, lookup
                    )
                hits = self._maybe_rerank(query, hits, fetch_limit)
        return self._shape_results(hits, filters, limit)

    def _shape_results[T: (SearchHit, SummaryHit)](
        self,
        hits: list[T],
        filters: SearchFilters,
        limit: int,
    ) -> list[T]:
        shaped = (
            _deduplicate_hits(hits) if self.cfg.retriever.deduplicate else hits
        )
        if filters.is_temporal_order() or self.cfg.retriever.mmr_lambda >= 1.0:
            return shaped[:limit]
        mmr_lambda = self.cfg.retriever.mmr_lambda

        scored: list[T] = []
        unscored: list[T] = []
        for hit in shaped:
            group = (
                scored
                if isinstance(hit, SearchHit) and hit.source.endswith("+rerank")
                else unscored
            )
            group.append(hit)
        if not scored:
            return _mmr_select(unscored, mmr_lambda, limit)

        prefix = _mmr_select(scored, mmr_lambda, limit)
        if len(prefix) == limit:
            return prefix
        return prefix + _mmr_select(unscored, mmr_lambda, limit - len(prefix))

    def _search_inner(
        self,
        project_slug: str,
        query: str,
        filters: SearchFilters,
        limit: int = 8,
        mode: str | None = None,
        *,
        catalog_for: CatalogLookup,
    ) -> list[SearchHit]:
        effective_mode = mode or self.cfg.retriever.mode
        if effective_mode not in VALID_RETRIEVER_MODES:
            raise ValueError(
                f"Invalid retriever mode {effective_mode!r};"
                f" expected one of {VALID_RETRIEVER_MODES}"
            )

        if effective_mode == "fts5":
            return self.fts.search(
                project_slug,
                query,
                filters,
                limit=limit,
                catalog_for=catalog_for,
            )

        if filters.needs_filter_pool():
            cand_limit = _temporal_pool_limit(
                limit, self.cfg.retriever.candidate_multiplier
            )
        else:
            cand_limit = max(
                limit * max(1, self.cfg.retriever.candidate_multiplier), 16
            )
        qdrant_triples = self._query_qdrant(
            project_slug, query, filters, limit=cand_limit
        )
        ext_pairs = self._query_external(
            project_slug, query, filters, limit=cand_limit
        )

        if effective_mode == "vector":
            if not qdrant_triples and not ext_pairs:
                logger.warning(
                    "Vector search returned no results or was unavailable;"
                    " falling back to FTS5."
                )
                return self.fts.search(
                    project_slug,
                    query,
                    filters,
                    limit=limit,
                    catalog_for=catalog_for,
                )

            if qdrant_triples and not ext_pairs:
                hit_map = self._load_chunks_by_pairs(
                    [(slug, cid) for cid, slug, _ in qdrant_triples],
                    catalog_for=catalog_for,
                    default_source="qdrant",
                    query=query,
                    filters=filters,
                )
                results: list[SearchHit] = []
                for cid, _slug, score in qdrant_triples:
                    hit = hit_map.get(cid)
                    if hit is None:
                        continue
                    hit.score = score
                    hit.source = "qdrant"
                    results.append(hit)
                if filters.is_temporal_order():
                    return _order_temporally(results, filters.order, limit)
                return results[:limit]

            if ext_pairs and not qdrant_triples:
                hit_map = self._load_chunks_by_pairs(
                    [(project_slug, cid) for cid, _ in ext_pairs],
                    catalog_for=catalog_for,
                    default_source="external",
                    query=query,
                    filters=filters,
                )
                results = []
                for cid, score in ext_pairs:
                    hit = hit_map.get(cid)
                    if hit is None:
                        continue
                    hit.score = score
                    hit.source = "external"
                    results.append(hit)
                if filters.is_temporal_order():
                    return _order_temporally(results, filters.order, limit)
                return results[:limit]

            fts_hits: list[SearchHit] = []
        else:
            fts_hits = self.fts.search(
                project_slug,
                query,
                filters,
                limit=cand_limit,
                catalog_for=catalog_for,
            )
            if not qdrant_triples and not ext_pairs:
                return fts_hits[:limit]

        k = self.cfg.retriever.rrf_k
        w_fts = self.cfg.retriever.fts_weight
        w_vec = self.cfg.retriever.vector_weight
        rrf_scores: dict[str, float] = {}
        hit_map = {}
        sources_by_cid: dict[str, set[str]] = {}

        for rank, h in enumerate(fts_hits, start=1):
            rrf_scores[h.chunk_id] = rrf_scores.get(h.chunk_id, 0.0) + w_fts / (
                k + rank
            )
            hit_map[h.chunk_id] = h
            sources_by_cid.setdefault(h.chunk_id, set()).add("fts5")

        missing_pairs: list[tuple[str, str]] = []
        for cid, slug, _ in qdrant_triples:
            if cid not in hit_map:
                missing_pairs.append((slug, cid))
        for cid, _ in ext_pairs:
            if cid not in hit_map:
                missing_pairs.append((project_slug, cid))
        if missing_pairs:
            loaded = self._load_chunks_by_pairs(
                missing_pairs,
                catalog_for=catalog_for,
                default_source="qdrant",
                query=query,
                filters=filters,
            )
            hit_map.update(loaded)

        for rank, (cid, _slug, _vec_score) in enumerate(
            qdrant_triples, start=1
        ):
            if cid not in hit_map:
                continue
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + w_vec / (k + rank)
            sources_by_cid.setdefault(cid, set()).add("qdrant")

        for rank, (cid, _ext_score) in enumerate(ext_pairs, start=1):
            if cid not in hit_map:
                continue
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + w_vec / (k + rank)
            sources_by_cid.setdefault(cid, set()).add("external")

        ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)
        results = []
        for cid, fused_score in ranked:
            hit = hit_map[cid]
            hit.score = fused_score
            srcs = sources_by_cid.get(cid, set())
            hit.source = (
                "hybrid_rrf"
                if len(srcs) > 1
                else (next(iter(srcs)) if srcs else hit.source)
            )
            results.append(hit)
        if filters.is_temporal_order():
            return _order_temporally(results, filters.order, limit)
        return results[:limit]


class ProjectReader:
    """Read/query facade over per-project stores.

    Backs CLI and MCP tools.
    """

    def __init__(self, cfg: AppConfig) -> None:
        """Store config and build the hybrid retriever."""
        self.cfg = cfg
        self.retriever = HybridRetriever(cfg)

    def resolve_project(
        self, target: str, *, include_stats: bool = False
    ) -> dict[str, Any]:
        """Resolve a target to project metadata, optionally including stats."""
        with _read_catalogs(self.cfg) as lookup:
            return self._resolve_project(
                target, lookup, include_stats=include_stats
            )

    def _resolve_project(
        self,
        target: str,
        catalog_for: CatalogLookup,
        *,
        include_stats: bool = False,
    ) -> dict[str, Any]:
        registry_context = (
            RegistryStore(self.cfg.store_dir, read_only=True)
            if (self.cfg.store_dir / "registry.sqlite").is_file()
            else nullcontext()
        )
        with registry_context as registry:
            mappings = registry.existing_slugs_by_root() if registry else {}
            pinfo = ProjectResolver(
                self.cfg.projects, mappings
            ).resolve_slug_or_path(target)
            reg_entry = (
                registry.get_project(pinfo.project_slug) if registry else None
            )

        proj_dir = self.cfg.project_dir(pinfo.project_slug)
        catalog = catalog_for(pinfo.project_slug)
        return {
            "project_slug": pinfo.project_slug,
            "project_root": pinfo.project_root
            or (reg_entry["project_root"] if reg_entry else ""),
            "project_name": pinfo.project_name,
            "raw_workspace_path": pinfo.raw_workspace_path,
            "worktree": pinfo.worktree,
            "store_exists": catalog is not None,
            "project_dir": str(proj_dir),
            "exports_dir": str(proj_dir / "exports"),
            "aliases": reg_entry["aliases"] if reg_entry else [],
            "stats": catalog.stats() if catalog and include_stats else None,
        }

    def search_history(
        self,
        project_target: str,
        query: str,
        harnesses: list[str] | None = None,
        record_kinds: list[str] | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int = 8,
        include_global: bool = False,
        include_subagents: bool = False,
        mode: str | None = None,
        order: str = "relevance",
        level: str = "chunk",
        branches: list[str] | None = None,
        models: list[str] | None = None,
        profiles: list[str] | None = None,
        agent_roles: list[str] | None = None,
        roles: list[str] | None = None,
        tools: list[str] | None = None,
        has_tools: bool | None = None,
        exclude_sessions: list[str] | None = None,
        expand_graph: bool | None = None,
    ) -> tuple[dict[str, Any], list[SearchHit] | list[SummaryHit]]:
        """Search project history and return hits with metadata."""
        filters = SearchFilters(
            harnesses=harnesses,
            record_kinds=record_kinds,
            since=since,
            until=until,
            order=order,
            include_global=include_global,
            include_subagents=include_subagents,
            branches=branches,
            models=models,
            profiles=profiles,
            agent_roles=agent_roles,
            roles=roles,
            tools=tools,
            has_tools=has_tools,
            exclude_sessions=exclude_sessions,
        )
        with _read_catalogs(self.cfg) as lookup:
            resolved = self._resolve_project(project_target, lookup)
            hits = self.retriever.search(
                resolved["project_slug"],
                query,
                filters,
                limit=limit,
                mode=mode,
                level=level,
                expand_graph=expand_graph,
                catalog_for=lookup,
            )
        return resolved, hits

    def list_sessions(
        self,
        project_target: str,
        harnesses: list[str] | None = None,
        include_subagents: bool = False,
        branches: list[str] | None = None,
        include_summaries: bool = False,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """List sessions with optional filters and summaries."""
        resolved = self.resolve_project(project_target)
        proj_dir = self.cfg.project_dir(resolved["project_slug"])
        if not (proj_dir / "catalog.sqlite").is_file():
            return resolved, []

        clauses: list[str] = []
        params: list[Any] = []
        if harnesses:
            ph = ",".join("?" for _ in harnesses)
            clauses.append(f"harness IN ({ph})")
            params.extend(harnesses)
        if branches:
            ph = ",".join("?" for _ in branches)
            clauses.append(f"git_branch IN ({ph})")
            params.extend(branches)
        if not include_subagents:
            clauses.append("is_subagent = 0")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])

        with ProjectCatalog(
            proj_dir, resolved["project_slug"], read_only=True
        ) as cat:
            rows = cat.con.execute(
                """
                SELECT session_uid, harness, profile, session_id,"""
                """ record_kind,
                       parent_session_id, is_subagent, agent_role,"""
                """ title, git_branch,
                       worktree, model, started_at, ended_at, turn_count,"""
                f""" agf_summaries_json
                FROM sessions
                {where}
                ORDER BY COALESCE(ended_at, started_at) DESC
                LIMIT ? OFFSET ?
                """,
                params,
            ).fetchall()

        sessions: list[dict[str, Any]] = []
        for r in rows:
            raw_summaries = json.loads(r["agf_summaries_json"] or "[]")
            sessions.append(
                {
                    "session_uid": r["session_uid"],
                    "uri": session_turns_uri(
                        resolved["project_slug"], r["session_uid"]
                    ),
                    "harness": r["harness"],
                    "profile": r["profile"],
                    "session_id": r["session_id"],
                    "record_kind": r["record_kind"],
                    "parent_session_id": r["parent_session_id"],
                    "is_subagent": bool(r["is_subagent"]),
                    "agent_role": r["agent_role"],
                    "title": r["title"],
                    "git_branch": r["git_branch"],
                    "worktree": r["worktree"],
                    "model": r["model"],
                    "started_at": r["started_at"],
                    "ended_at": r["ended_at"],
                    "turn_count": int(r["turn_count"]),
                    "agf_summary_count": len(raw_summaries),
                    "agf_summaries": raw_summaries if include_summaries else [],
                }
            )
        return resolved, sessions

    def get_session_turns(
        self,
        project_target: str,
        session_uid_or_id: str,
        turn_start: int | None = None,
        turn_end: int | None = None,
        max_turns: int | None = None,
        max_chars: int | None = None,
    ) -> dict[str, Any] | None:
        """Fetch session turns within optional bounds."""
        resolved = self.resolve_project(project_target)
        proj_dir = self.cfg.project_dir(resolved["project_slug"])
        if not (proj_dir / "catalog.sqlite").is_file():
            return None

        with ProjectCatalog(
            proj_dir, resolved["project_slug"], read_only=True
        ) as cat:
            srow = cat.con.execute(
                "SELECT * FROM sessions WHERE session_uid = ?"
                " OR session_id = ? LIMIT 1",
                (session_uid_or_id, session_uid_or_id),
            ).fetchone()
            if srow is None:
                return None

            clauses = ["session_uid = ?"]
            params: list[Any] = [srow["session_uid"]]
            if turn_start is not None:
                clauses.append("turn_index >= ?")
                params.append(turn_start)
            if turn_end is not None:
                clauses.append("turn_index <= ?")
                params.append(turn_end)

            limit_sql = ""
            if max_turns is not None:
                limit_sql = " LIMIT ?"
                params.append(max_turns + 1)

            trows = cat.con.execute(
                f"SELECT * FROM turns WHERE {' AND '.join(clauses)}"
                f" ORDER BY turn_index ASC{limit_sql}",
                params,
            ).fetchall()

        truncated = False
        if max_turns is not None and len(trows) > max_turns:
            trows = trows[:max_turns]
            truncated = True

        turns_out: list[dict[str, Any]] = []
        used_chars = 0
        for tr in trows:
            text_val = str(tr["text"] or "")
            thinking_val = str(tr["thinking"]) if tr["thinking"] else None
            if max_chars is not None:
                remaining = max_chars - used_chars
                if remaining <= 0:
                    truncated = True
                    break
                if len(text_val) > remaining:
                    text_val = text_val[:remaining]
                    thinking_val = None
                    truncated = True
                used_chars += len(text_val)
                if thinking_val:
                    rem_th = max_chars - used_chars
                    if rem_th <= 0:
                        thinking_val = None
                        truncated = True
                    elif len(thinking_val) > rem_th:
                        thinking_val = thinking_val[:rem_th]
                        truncated = True
                    if thinking_val:
                        used_chars += len(thinking_val)
            turns_out.append(
                {
                    "turn_index": int(tr["turn_index"]),
                    "role": tr["role"],
                    "timestamp": tr["timestamp"],
                    "model": tr["model"],
                    "text": text_val,
                    "thinking": thinking_val,
                    "tool_calls": json.loads(tr["tool_calls_json"] or "[]"),
                }
            )

        if turn_start is not None and turn_end is not None:
            turns_uri = session_turns_uri(
                resolved["project_slug"],
                srow["session_uid"],
                turn_start,
                turn_end,
            )
        else:
            turns_uri = session_turns_uri(
                resolved["project_slug"], srow["session_uid"]
            )
        return {
            "project_slug": resolved["project_slug"],
            "uri": turns_uri,
            "session": {
                "session_uid": srow["session_uid"],
                "harness": srow["harness"],
                "session_id": srow["session_id"],
                "title": srow["title"],
                "git_branch": srow["git_branch"],
                "model": srow["model"],
                "started_at": srow["started_at"],
                "ended_at": srow["ended_at"],
                "turn_count": int(srow["turn_count"]),
            },
            "truncated": truncated,
            "returned_turns": len(turns_out),
            "turns": turns_out,
        }

    def list_artifacts(
        self,
        project_target: str,
        kinds: list[str] | None = None,
        include_full_summary: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """List artifacts with optional kind filters."""
        resolved = self.resolve_project(project_target)
        proj_dir = self.cfg.project_dir(resolved["project_slug"])
        if not (proj_dir / "catalog.sqlite").is_file():
            return resolved, []

        clauses: list[str] = []
        params: list[Any] = []
        if kinds:
            ph = ",".join("?" for _ in kinds)
            clauses.append(f"record_kind IN ({ph})")
            params.extend(kinds)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])

        with ProjectCatalog(
            proj_dir, resolved["project_slug"], read_only=True
        ) as cat:
            rows = cat.con.execute(
                """
                SELECT artifact_uid, harness, profile, record_kind,"""
                """ artifact_name,
                       session_id, title, summary, updated_at,"""
                f""" LENGTH(content) AS content_chars
                FROM artifacts
                {where}
                ORDER BY updated_at DESC, artifact_name ASC
                LIMIT ? OFFSET ?
                """,
                params,
            ).fetchall()

        max_summary_chars = 200
        artifacts: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["uri"] = artifact_uri(
                resolved["project_slug"], r["artifact_uid"]
            )
            raw_summary = item.get("summary")
            if (
                isinstance(raw_summary, str)
                and not include_full_summary
                and len(raw_summary) > max_summary_chars
            ):
                cut = max_summary_chars
                ws = raw_summary.rfind(" ", max_summary_chars // 2, cut)
                if ws != -1:
                    cut = ws
                item["summary"] = raw_summary[:cut].rstrip() + "…"
                item["summary_truncated"] = True
            else:
                item["summary_truncated"] = False
            artifacts.append(item)
        return resolved, artifacts

    def get_artifact(
        self,
        project_target: str,
        artifact_uid: str,
        max_chars: int = 12000,
    ) -> dict[str, Any] | None:
        """Fetch one artifact with truncated content."""
        resolved = self.resolve_project(project_target)
        proj_dir = self.cfg.project_dir(resolved["project_slug"])
        if not (proj_dir / "catalog.sqlite").is_file():
            return None

        with ProjectCatalog(
            proj_dir, resolved["project_slug"], read_only=True
        ) as cat:
            row = cat.con.execute(
                "SELECT * FROM artifacts WHERE artifact_uid = ?"
                " OR artifact_name = ? LIMIT 1",
                (artifact_uid, artifact_uid),
            ).fetchone()
            if row is None:
                return None

        content = str(row["content"])
        truncated = len(content) > max_chars
        return {
            "project_slug": resolved["project_slug"],
            "uri": artifact_uri(resolved["project_slug"], row["artifact_uid"]),
            "artifact_uid": row["artifact_uid"],
            "harness": row["harness"],
            "record_kind": row["record_kind"],
            "artifact_name": row["artifact_name"],
            "session_id": row["session_id"],
            "title": row["title"],
            "summary": row["summary"],
            "updated_at": row["updated_at"],
            "truncated": truncated,
            "content": content[:max_chars],
        }

    def get_chunk(
        self,
        project_target: str,
        chunk_id: str,
    ) -> dict[str, Any] | None:
        """Fetch one chunk by its identifier."""
        resolved = self.resolve_project(project_target)
        proj_dir = self.cfg.project_dir(resolved["project_slug"])
        if not (proj_dir / "catalog.sqlite").is_file():
            return None

        with ProjectCatalog(
            proj_dir, resolved["project_slug"], read_only=True
        ) as cat:
            row = cat.con.execute(
                "SELECT * FROM chunks WHERE chunk_id = ? LIMIT 1",
                (chunk_id,),
            ).fetchone()
            if row is None:
                return None

        return {
            "project_slug": resolved["project_slug"],
            "uri": chunk_uri(resolved["project_slug"], row["chunk_id"]),
            "chunk_id": row["chunk_id"],
            "content_hash": row["content_hash"],
            "session_uid": row["session_uid"],
            "artifact_uid": row["artifact_uid"],
            "record_kind": row["record_kind"],
            "harness": row["harness"],
            "title": row["title"],
            "turn_start": row["turn_start"],
            "turn_end": row["turn_end"],
            "timestamp_start": row["timestamp_start"],
            "timestamp_end": row["timestamp_end"],
            "token_count": int(row["token_count"]),
            "text": str(row["text"]),
        }

    def read_evidence_uri(
        self,
        uri: str,
        max_turns: int = 20,
        max_chars: int = 24000,
        artifact_chars: int = 12000,
    ) -> dict[str, Any] | None:
        """Resolve an evidence URI to its payload."""
        ref = parse_evidence_uri(uri)
        if ref.kind == "session_turns" and ref.session_uid:
            return self.get_session_turns(
                project_target=ref.project_slug,
                session_uid_or_id=ref.session_uid,
                turn_start=ref.turn_start,
                turn_end=ref.turn_end,
                max_turns=max_turns,
                max_chars=max_chars,
            )
        if ref.kind == "chunk" and ref.chunk_id:
            return self.get_chunk(
                project_target=ref.project_slug,
                chunk_id=ref.chunk_id,
            )
        if ref.kind == "artifact" and ref.artifact_uid:
            return self.get_artifact(
                project_target=ref.project_slug,
                artifact_uid=ref.artifact_uid,
                max_chars=artifact_chars,
            )
        if ref.kind == "topic" and ref.branch:
            return self.get_topic(
                project_target=ref.project_slug,
                branch=ref.branch,
            )
        if ref.kind == "entity" and ref.entity_id:
            return self.get_entity(
                project_target=ref.project_slug,
                entity_id=ref.entity_id,
            )
        return None

    def search_claims(
        self,
        project_target: str,
        query: str,
        claim_types: list[str] | None = None,
        session_uid: str | None = None,
        limit: int = 8,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Search extracted claims with optional filters."""
        resolved = self.resolve_project(project_target)
        proj_dir = self.cfg.project_dir(resolved["project_slug"])
        if not (proj_dir / "catalog.sqlite").is_file():
            return resolved, []
        fts_expr = build_fts_query(query)
        if not fts_expr:
            return resolved, []
        clauses = ["claims_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if claim_types:
            ph = ",".join("?" for _ in claim_types)
            clauses.append(f"c.claim_type IN ({ph})")
            params.extend(claim_types)
        if session_uid:
            clauses.append("c.session_uid = ?")
            params.append(session_uid)
        params.append(limit)
        with ProjectCatalog(
            proj_dir, resolved["project_slug"], read_only=True
        ) as cat:
            rows = cat.con.execute(
                f"""
                SELECT
                    c.*,
                    bm25(claims_fts) AS rank_score,
                    snippet(claims_fts, 1, '[', ']', ' … ', 24) AS match_snippet
                FROM claims_fts
                JOIN claims c ON c.claim_id = claims_fts.claim_id
                WHERE {" AND ".join(clauses)}
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
            claim_ids = [str(r["claim_id"]) for r in rows]
            relations: dict[str, list[dict[str, Any]]] = {
                cid: [] for cid in claim_ids
            }
            if claim_ids:
                ph = ",".join("?" for _ in claim_ids)
                for rel in cat.con.execute(
                    f"""
                    SELECT * FROM claim_relations
                    WHERE source_claim_id IN ({ph}) OR target_claim_id IN ({ph})
                    """,
                    [*claim_ids, *claim_ids],
                ).fetchall():
                    relations.setdefault(
                        str(rel["source_claim_id"]), []
                    ).append(
                        {
                            "direction": "out",
                            "relation": str(rel["relation"]),
                            "claim_id": str(rel["target_claim_id"]),
                            "confidence": rel["confidence"],
                        }
                    )
                    relations.setdefault(
                        str(rel["target_claim_id"]), []
                    ).append(
                        {
                            "direction": "in",
                            "relation": str(rel["relation"]),
                            "claim_id": str(rel["source_claim_id"]),
                            "confidence": rel["confidence"],
                        }
                    )
        out: list[dict[str, Any]] = []
        for r in rows:
            raw_rank = float(r["rank_score"])
            score = (
                -raw_rank / (1.0 - raw_rank)
                if raw_rank < 0
                else 1.0 / (1.0 + raw_rank)
            )
            item = {
                "claim_id": str(r["claim_id"]),
                "score": round(score, 6),
                "uri": chunk_uri(resolved["project_slug"], str(r["chunk_id"])),
                "claim_type": str(r["claim_type"]),
                "statement": str(r["statement"]),
                "snippet": str(r["match_snippet"] or r["statement"]),
                "speaker_role": r["speaker_role"],
                "session_uid": r["session_uid"],
                "artifact_uid": r["artifact_uid"],
                "turn_start": r["turn_start"],
                "turn_end": r["turn_end"],
                "recorded_start": r["recorded_start"],
                "recorded_end": r["recorded_end"],
                "event_at": r["event_at"],
                "confidence": r["confidence"],
                "extractor_version": r["extractor_version"],
                "relations": relations.get(str(r["claim_id"]), []),
            }
            if (
                r["session_uid"]
                and r["turn_start"] is not None
                and r["turn_end"] is not None
            ):
                item["turns_uri"] = session_turns_uri(
                    resolved["project_slug"],
                    str(r["session_uid"]),
                    int(r["turn_start"]),
                    int(r["turn_end"]),
                )
            out.append(item)
        return resolved, out

    def get_topic(
        self,
        project_target: str,
        branch: str,
    ) -> dict[str, Any] | None:
        """Fetch one topic with its member sessions."""
        resolved = self.resolve_project(project_target)
        proj_dir = self.cfg.project_dir(resolved["project_slug"])
        if not (proj_dir / "catalog.sqlite").is_file():
            return None

        with ProjectCatalog(
            proj_dir, resolved["project_slug"], read_only=True
        ) as cat:
            row = cat.con.execute(
                "SELECT * FROM topics WHERE branch = ? LIMIT 1",
                (branch,),
            ).fetchone()
            if row is None:
                return None
            members = cat.con.execute(
                """
                SELECT s.session_uid, s.title, s.harness,"""
                """ s.started_at, s.ended_at
                FROM topic_members m JOIN sessions s"""
                """ ON s.session_uid = m.session_uid
                WHERE m.topic_id = ?
                ORDER BY s.session_uid ASC
                """,
                (str(row["topic_id"]),),
            ).fetchall()

        return {
            "project_slug": resolved["project_slug"],
            "uri": topics_uri(resolved["project_slug"], str(row["branch"])),
            "topic_id": str(row["topic_id"]),
            "branch": str(row["branch"]),
            "title": str(row["title"]),
            "text": str(row["text"]),
            "token_count": int(row["token_count"]),
            "timestamp_start": row["timestamp_start"],
            "timestamp_end": row["timestamp_end"],
            "recipe_version": str(row["recipe_version"]),
            "member_count": int(row["member_count"]),
            "members": [
                {
                    "session_uid": str(m["session_uid"]),
                    "uri": session_turns_uri(
                        resolved["project_slug"], str(m["session_uid"])
                    ),
                    "title": m["title"],
                    "harness": m["harness"],
                    "started_at": m["started_at"],
                    "ended_at": m["ended_at"],
                }
                for m in members
            ],
        }

    def search_entities(
        self,
        project_target: str,
        query: str,
        entity_types: list[str] | None = None,
        limit: int = 8,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Search extracted entities with optional filters."""
        resolved = self.resolve_project(project_target)
        proj_dir = self.cfg.project_dir(resolved["project_slug"])
        if not (proj_dir / "catalog.sqlite").is_file():
            return resolved, []
        fts_expr = build_fts_query(query)
        if not fts_expr:
            return resolved, []
        clauses = ["entities_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if entity_types:
            ph = ",".join("?" for _ in entity_types)
            clauses.append(f"e.entity_type IN ({ph})")
            params.extend(entity_types)
        params.append(limit)
        with ProjectCatalog(
            proj_dir, resolved["project_slug"], read_only=True
        ) as cat:
            rows = cat.con.execute(
                """
                SELECT
                    e.*,
                    bm25(entities_fts) AS rank_score,
                    snippet(entities_fts, 2, '[', ']',"""
                f""" ' … ', 24) AS match_snippet
                FROM entities_fts
                JOIN entities e ON e.entity_id = entities_fts.entity_id
                WHERE {" AND ".join(clauses)}
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
            entity_ids = [str(r["entity_id"]) for r in rows]
            mentions: dict[str, list[str]] = {eid: [] for eid in entity_ids}
            relations: dict[str, list[dict[str, Any]]] = {
                eid: [] for eid in entity_ids
            }
            if entity_ids:
                ph = ",".join("?" for _ in entity_ids)
                for row in cat.con.execute(
                    f"""
                    SELECT entity_id, chunk_id FROM entity_mentions
                    WHERE entity_id IN ({ph})
                    ORDER BY entity_id ASC, chunk_id ASC
                    """,
                    entity_ids,
                ).fetchall():
                    if len(mentions[str(row["entity_id"])]) < 5:
                        mentions[str(row["entity_id"])].append(
                            str(row["chunk_id"])
                        )
                for rel in cat.con.execute(
                    f"""
                    SELECT * FROM entity_relations
                    WHERE source_entity_id IN ({ph})"""
                    f""" OR target_entity_id IN ({ph})
                    """,
                    [*entity_ids, *entity_ids],
                ).fetchall():
                    relations.setdefault(
                        str(rel["source_entity_id"]), []
                    ).append(
                        {
                            "direction": "out",
                            "relation": str(rel["relation"]),
                            "entity_id": str(rel["target_entity_id"]),
                            "strength": rel["strength"],
                        }
                    )
                    relations.setdefault(
                        str(rel["target_entity_id"]), []
                    ).append(
                        {
                            "direction": "in",
                            "relation": str(rel["relation"]),
                            "entity_id": str(rel["source_entity_id"]),
                            "strength": rel["strength"],
                        }
                    )
        out: list[dict[str, Any]] = []
        for r in rows:
            raw_rank = float(r["rank_score"])
            score = (
                -raw_rank / (1.0 - raw_rank)
                if raw_rank < 0
                else 1.0 / (1.0 + raw_rank)
            )
            eid = str(r["entity_id"])
            out.append(
                {
                    "entity_id": eid,
                    "uri": entities_uri(resolved["project_slug"], eid),
                    "score": round(score, 6),
                    "entity_type": str(r["entity_type"]),
                    "name": str(r["name"]),
                    "description": str(r["description"]),
                    "snippet": str(
                        r["match_snippet"] or r["description"] or r["name"]
                    ),
                    "mention_count": int(r["mention_count"]),
                    "mention_uris": [
                        chunk_uri(resolved["project_slug"], cid)
                        for cid in mentions.get(eid, [])
                    ],
                    "relations": relations.get(eid, []),
                    "extractor_version": r["extractor_version"],
                }
            )
        return resolved, out

    def get_entity(
        self,
        project_target: str,
        entity_id: str,
    ) -> dict[str, Any] | None:
        """Fetch one entity with mentions and relations."""
        resolved = self.resolve_project(project_target)
        proj_dir = self.cfg.project_dir(resolved["project_slug"])
        if not (proj_dir / "catalog.sqlite").is_file():
            return None
        with ProjectCatalog(
            proj_dir, resolved["project_slug"], read_only=True
        ) as cat:
            row = cat.con.execute(
                "SELECT * FROM entities WHERE entity_id = ? LIMIT 1",
                (entity_id,),
            ).fetchone()
            if row is None:
                return None
            mention_rows = cat.con.execute(
                """
                SELECT chunk_id FROM entity_mentions
                WHERE entity_id = ?
                ORDER BY chunk_id ASC
                """,
                (entity_id,),
            ).fetchall()
            rel_rows = cat.con.execute(
                """
                SELECT * FROM entity_relations
                WHERE source_entity_id = ? OR target_entity_id = ?
                ORDER BY relation_id ASC
                """,
                (entity_id, entity_id),
            ).fetchall()
        relations: list[dict[str, Any]] = []
        for rel in rel_rows:
            if str(rel["source_entity_id"]) == entity_id:
                relations.append(
                    {
                        "direction": "out",
                        "relation": str(rel["relation"]),
                        "entity_id": str(rel["target_entity_id"]),
                        "strength": rel["strength"],
                    }
                )
            else:
                relations.append(
                    {
                        "direction": "in",
                        "relation": str(rel["relation"]),
                        "entity_id": str(rel["source_entity_id"]),
                        "strength": rel["strength"],
                    }
                )
        return {
            "project_slug": resolved["project_slug"],
            "uri": entities_uri(resolved["project_slug"], entity_id),
            "entity_id": entity_id,
            "entity_type": str(row["entity_type"]),
            "name": str(row["name"]),
            "description": str(row["description"]),
            "mention_count": int(row["mention_count"]),
            "mention_uris": [
                chunk_uri(resolved["project_slug"], str(m["chunk_id"]))
                for m in mention_rows
            ],
            "relations": relations,
            "extractor_version": row["extractor_version"],
        }

    def get_export_status(self, project_target: str) -> dict[str, Any]:
        """Report export, manifest, and embedding status."""
        resolved = self.resolve_project(project_target, include_stats=True)
        proj_dir = self.cfg.project_dir(resolved["project_slug"])
        export_dir = proj_dir / "exports"
        manifest_path = export_dir / "manifest.json"
        manifest = None
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = None
        embedding_status = None
        if resolved["store_exists"]:
            with ProjectCatalog(
                proj_dir, resolved["project_slug"], read_only=True
            ) as cat:
                embedding_status = read_project_embedding_status(cat, self.cfg)
        return {
            "project_slug": resolved["project_slug"],
            "project_root": resolved["project_root"],
            "store_exists": resolved["store_exists"],
            "catalog_path": str(proj_dir / "catalog.sqlite"),
            "jsonl_path": str(export_dir / "chunks.jsonl"),
            "parquet_path": str(export_dir / "chunks.parquet"),
            "manifest_path": str(manifest_path),
            "manifest": manifest,
            "stats": resolved["stats"],
            "embedding_status": embedding_status,
        }
