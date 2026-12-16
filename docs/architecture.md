# Architecture & Data Flow

**session-rag** organizes heterogeneous AI agent logs around canonical projects rather than individual tools or profiles. Every session, subagent transcript, plan, walkthrough, and memory file is normalized, redacted, chunked, and stored inside an isolated per-project catalog.

## High-Level Data Flow

```mermaid
flowchart LR
    H["Harnesses (Codex, Antigravity, Muse, Claude)"] --> D["Discovery & Sensitive File Denylist"]
    D --> P["Harness Parsers"]
    AGF["Optional agf Enricher"] --> P
    P --> R["ProjectResolver (Git Root & Worktrees)"]
    R --> F["Project Include/Exclude Filters"]
    F --> RED["Redactor (Built-in and Custom Rules)"]
    RED --> CHK["Turn & Markdown Chunker"]
    CHK --> DB["Per-Project catalog.sqlite (FTS5 + Changelog)"]
    R --> REG["Global registry.sqlite"]
    DB --> EXP["Atomic JSONL & Parquet Exports"]
    DB --> ES["EmbeddingSyncer (Changelog Watermark)"]
    ES --> EMB["OpenAI-Compatible API or llama-server"]
    ES --> QDR["Qdrant Container (Multitenant Collection)"]
    DB --> RET["HybridRetriever (FTS5 + Qdrant + External RRF)"]
    QDR --> RET
    RET --> MCP["Read-Only Stdio MCP Server"]
    RET --> CLI["CLI Query / Timeline / Session"]
```

## Harness Discovery & Parsing

Discovery and hook ingestion check both filenames against the denylist in `src/session_rag/filters.py` (`auth.json`, `credentials.json`, `token.json`, `oauth.json`, `secrets.json`, `.env`, `.env.*`, `id_rsa`, `id_ed25519`, `*auth*.json`, `*oauth*`, `*credential*`, `*secret*`, `*.pem`, `*.key`). The resolved file must be within the configured harness root.

| Harness | Discovered Sources | Record Kinds | Notes |
| --- | --- | --- | --- |
| **Codex** (`codex.py`) | `sessions/**/*.jsonl`, `archived_sessions/**/*.jsonl` & `.jsonl.zst`, `memories/**/*.md` | `transcript`, `subagent_transcript`, `memory` | Streams `.zst` archives via stdlib `compression.zstd` or `zstandard`. Extracts workspace hints from `session_meta` or memory headers. |
| **Antigravity CLI** (`antigravity.py`) | `brain/<cid>/.system_generated/logs/transcript.jsonl`, `brain/<cid>/*.md`, `conversation_summaries.db` | `transcript`, `subagent_transcript`, `artifact`, `fts_fallback` | Uses a disk-backed SQLite snapshot that includes committed WAL rows. When a transcript is absent, it fingerprints the indexed text and metadata recovered from the snapshot. |
| **Muse Code** (`muse.py`) | `sessions/**/session.jsonl` and nested `subagent/*/session.jsonl` | `transcript`, `subagent_transcript` | Processes primary sessions before subagents so subagents inherit parent workspace roots when missing. |
| **Claude Code** (`claude.py`) | `projects/<enc>/*.jsonl`, `projects/<enc>/<sid>/subagents/*.jsonl`, `projects/<enc>/memory/**/*.md` | `transcript`, `subagent_transcript`, `memory` | Auto-discovers `~/.claude` and `~/.profiles/*/.claude`. Resolves real workspace paths from sibling session `cwd` fields before falling back to path decoding. |

### Optional `agf` Enrichment

When AGF enrichment is enabled, `sync` uses `agf.binary` or finds an installed `agf` on an absolute `PATH` entry outside the checkout. The enricher runs `agf search --include-summaries --include-non-interactive` in batches of 200 for the default environment and each enabled Claude profile. It matches records by harness, profile, and session ID to fill missing workspace, branch, worktree, interaction, summary, and title metadata.

On-demand MCP refreshes (`refresh_project_if_stale`) and `ingest-hook` runs skip `agf` (`use_agf=False`) to stay fast.

## Project Identity Resolution

`ProjectResolver` (`src/session_rag/project_resolver.py`) maps any workspace path, `file://` URI, subdirectory, or Git worktree into a deterministic `ProjectInfo`:

1. **Global fallback**: Empty paths, `/`, or `$HOME` map to `_global` (`project_name = "global"`, `is_global = True`).
2. **Explicit config rules (`[projects.<slug>]`)**: Checked first against normalized paths, configured `aliases`, and `globs`. Explicit rules always take precedence.
3. **Existing disk paths**: Resolves symlinks and walks upward (stopping at `/`, `/tmp`, `/var`, `/home`, `$HOME`, `$HOME/projects`, `$HOME/Documents`) to find `.git`:
   - A `.git` directory defines `project_root`.
   - A `.git` file (Git worktree) parses `gitdir:` and `commondir` (or `.../.git/worktrees/<name>`) to unify the worktree under the main repository's `project_root` while recording `worktree`.
4. **Historical / deleted paths**: Strips `/.worktrees/<name>(/.*)?` if present, walks up to the nearest existing ancestor Git root, or matches against already-registered `project_root` prefixes in `registry.sqlite`.
5. **Slug allocation**:
   - Under generic container directories (`home`, `tmp`, `var`, `projects`, `repos`, `code`, `workspace`, `workspaces`, `src`, `documents`, or stop boundaries), uses `<repo-name>` (e.g., `rag`).
   - Under an organizational directory (e.g., `~/projects/ProsePal/monorepo`), uses `<parent>-<repo-name>` (e.g., `prosepal-monorepo`).
   - If the preferred slug is taken, sync tries the available basename, a suffix derived from the canonical root, and numbered suffixes as needed. A registered root reuses its slug.

## Two-Tier Storage Model

`src/session_rag/store.py` maintains two SQLite tiers (WAL mode, `synchronous=NORMAL`, `busy_timeout=30000`, `foreign_keys=ON`):

### 1. Global Registry (`<store_dir>/registry.sqlite`)

- `projects`: Canonical `project_slug`, `project_root`, `project_name`, `harnesses_json`, `session_count`, `artifact_count`, `chunk_count`, `last_synced_at`, `created_at`.
- `project_aliases`: Maps observed `raw_path` values (`workspace` or `worktree`) to `project_slug`.
- `source_files`: Incremental ingestion watermarks keyed by `source_path` (`mtime_ns`, `size_bytes`, `sha256`, `status`, `record_kind`, `project_slug`).

### 2. Per-Project Catalog (`<store_dir>/projects/<slug>/catalog.sqlite`)

- `catalog_meta`: Stores `schema_version`, `project_slug`, `chunker_fingerprint`, and `last_refreshed_at`.
- `sessions`: Session metadata keyed by `session_uid` (`"{harness}:{profile}:{session_id}"`).
- `turns`: Normalized turns `(session_uid, turn_index)` with `role`, `timestamp`, `model`, `text`, `thinking`, `tool_calls_json`, and `redaction_count`.
- `artifacts`: Derived Markdown plans, walkthroughs, and memories keyed by `artifact_uid`.
- `chunks`: Materialized chunks with provenance, turn range, timestamps, `content_hash`, `token_count`, `char_count`, tool metadata, contextual enrichment (`context_text`, `context_version`), and `passage_recipe`.
- `chunks_fts`: FTS5 virtual table (`tokenize = 'unicode61 remove_diacritics 2'`) indexing `harness`, `record_kind` (unindexed), `chunk_id` (unindexed), `title`, `artifact_name`, `git_branch`, `tool_names`, `text`, and generated `context` keys (Contextual BM25; BM25 weight `2.0`).
- `chunk_changelog`: Append-only `seq`-ordered log of `upsert` and `delete` events per `chunk_id` (including `session_uid` and `artifact_uid`).
- `extraction_state`: Tracks `(chunk_id, kind)` (`claims` or `entities`) with `content_hash` and `version` (schema v9) so unchanged chunks reuse successful extractions—including empty results—while failed extractions remain eligible for retry.
- `summaries` + `summaries_fts`: One extractive summary node per session/artifact (`summary:{level}:{uid}`) built from titles, AGF summaries, tool names, and first/last turn excerpts (`extractive-v1` recipe). Powers session-level discovery with parent-to-evidence expansion; backfills on the next sync for pre-v3 catalogs.
- `passages` + `passages_fts`: Focused search passages tiling each chunk (`{chunk_id}:p{n}`, `chunking.passage_tokens`, default 200). Powers passage-level small-to-big retrieval: rank passages, read deduplicated parent chunks; rebuilt transactionally with chunks.
- `graph_edges`: Deterministic activity-graph triples (`session —spawned_subagent→ session`, `session —on_branch→ branch`, `artifact —produced_during→ session`) with deterministic edge ids. Rebuilt transactionally on every upsert from normalized metadata only; dangling references emit no edge. Queried via `ProjectCatalog.graph_neighbors`; file, commit, symbol, and claim edges stay out until structured extraction supports them.
- `claims` + `claim_relations` + `claims_fts`: Optional LLM-extracted historical claims index (schema v6, `[claims]` config, off by default). Closed claim-type and relation vocabularies; bi-temporal provenance (recorded vs event time), speaker role, confidence, and extractor recipe version per row. Content-addressed reuse across syncs; failed attempts leave prior results for identical content available and are retried on later syncs. Searched via `ProjectReader.search_claims` / MCP `search_claims`; relations are reported evidence, never computed truth.
- `topics` + `topic_members`: Store workstreams for Git branches with at least two sessions. Bulk sync rebuilds topics when ingestion or rechunking changes the project, and lifecycle hooks rebuild them after indexing a transcript. Topic search ranks matching member chunks that pass the filters and builds each result summary from the matching sessions.
- `entities` + `entity_mentions` + `entity_relations` + `entities_fts`: Optional LLM-extracted entity graph (`[entities]` config, off by default). Each entity has a type (file, symbol, tool, concept) and a normalized, case-sensitive name. Extracted relationships within a chunk use `defines`, `uses`, `depends_on`, or `related_to`. Successful results are reused by content and recipe, and failed retries keep prior results for identical content. Mentions contribute to graph expansion and can be searched via `ProjectReader.search_entities` or MCP `search_entities`. Entity details are available via `session-rag://{slug}/entities/{entity_id}`, `ProjectReader.get_entity`, and an MCP resource.
- Filesystem projection (`src/session_rag/projection.py`, `project-fs` CLI) renders a read-only catalog as a navigable Markdown and JSON tree. A rerun builds a replacement in a sibling directory and publishes it under a lock after verifying the existing snapshot's ownership marker.
- Graph rankers (`src/session_rag/graph_rank.py`, `graph_ranker` config): reached graph owners are ordered by breadth-first decay scores by default, or experimentally by Personalized PageRank over the bounded seed subgraph (power iteration, teleport on seed hits, dangling mass to personalization). PPR runs on the same activity-graph node set and caps as BFS; entity/chunk union graphs stay future work.
- Late-chunking-style windowing (`src/session_rag/late_chunking.py`, `embeddings.chunking_strategy`) prepends sibling text within the model's input budget after reserving room for the target chunk. Backfills embed each window, and incremental sync re-embeds surviving siblings when chunks from their session or artifact change. The strategy, budgets, and window algorithm version contribute to the embedding profile fingerprint.

## Redaction & Chunking Pipeline

Bulk sync stages redacted records in private temporary files by project and replays one record at a time under the project lock. It checkpoints each source after its catalog write succeeds.

1. **Redaction (`src/session_rag/redaction.py`)**: Before persistence or export, `Redactor` scans session titles, `agf_summaries`, turn text, thinking blocks, tool call `target` and `output_preview`, and artifact title, summary, and content. Built-in rules cover recognized credential formats, secret assignments, and password and token fields in serialized JSON. See [Security](security.md) for rule coverage, limitations, and external transmission.
2. **Chunking (`src/session_rag/chunking.py`)**:
   - **Sessions (`chunk_session`)**: Prepends a structured header (`[Project: ... | Harness: ... | Branch: ... | Kind: ... | Session: ... | Title: ...]`), renders each turn (`### Turn N — Role`, optional `<thinking>`, `Tools:` list, and body text), and packs turns up to `target_tokens` (default `1800`, `max_tokens = 2000`) using `tiktoken` (`cl100k_base`) with a 4-chars/token heuristic fallback. Adjacent chunks carry `overlap_tokens` (default `150`, capped at `target_body // 4`) from the previous chunk tail. Oversized turns split along blank-line paragraphs (preserving fenced code blocks), lines, and finally token slices.
   - **Artifacts & Memories (`chunk_artifact`)**: Splits Markdown along heading boundaries (`#`–`######`, ignoring headings inside code fences) and tracks a `Section: h1 > h2 > ...` breadcrumb in each chunk prefix.
   - **Chunk IDs & Fingerprinting**: `chunk_id` is `sha256("{owner_uid}:{record_kind}:{chunk_index}:{content_hash}")[:32]`. A `chunker_fingerprint` hashes the `chunking` and `content` settings. If a hook uses changed settings, it marks the project for rechunking. Bulk sync records the new project fingerprint once all of its sessions and artifacts use the new settings.

## Retrieval & Progressive Disclosure

`src/session_rag/retriever.py` provides:

- **`Fts5Retriever`**: Sanitizes natural-language queries into quoted FTS5 `MATCH` terms (using `AND` for 1–3 terms with automatic `OR` retry if empty, and `OR` for >3 terms), weighted by BM25 across `title` (4.0), `artifact_name` (3.0), `git_branch` (2.0), `tool_names` (2.0), `context` (2.0), `harness` (1.0), and `text` (1.0).
- **`QdrantVectorStore` (`src/session_rag/vector_store.py`)**: Stores embeddings in a single multitenant Qdrant collection per embedding profile fingerprint (`hnsw_config: {m: 0, payload_m: 16}` with an `is_tenant: true` keyword index on `project_slug` plus `harness`, `record_kind`, `timestamp_start`, `timestamp_end`, and `chunk_id` indexes). Full chunk text remains in `catalog.sqlite`.
- **`EmbeddingSyncer` (`src/session_rag/embedding_sync.py`)**: Acquires a separate `.embed.lock` per project, tracks `qdrant_sync_seq:<profile_fp>:<destination_fp>` in `catalog_meta`, and streams initial backfills or incremental `chunk_changelog` deltas through either a managed/connectable `llama-server --embeddings` (`src/session_rag/embeddings/llama_cpp.py`) or an OpenAI-compatible `/v1/embeddings` API (`src/session_rag/embeddings/openai_compat.py`).
- **`HybridRetriever`**: Combines FTS5, built-in Qdrant semantic search, and optional `retriever.external_command` using weighted Reciprocal Rank Fusion (`k = 60` default), falling back cleanly to FTS5 if vector backends are unavailable. Optional bounded activity-graph expansion (`graph_expansion`, off by default) traverses one or two hops from seed owners with relationship weights, hop decay, and degree caps, then fuses graph candidates as an RRF leg (source `graph`); `session`- and `topic`-level searches and chronological orders skip expansion. After fusion/expansion, optional cross-encoder reranking (`[rerank]`) reorders the shortlist (tagging hits with `+rerank`), followed by deduplication (`deduplicate`) and Maximal Marginal Relevance diversity shaping (`mmr_lambda`).
- **`ProjectReader`**: Supports progressive disclosure so agents fetch search snippets first, then drill into bounded turn ranges (`get_session_turns`) or artifact slices (`get_artifact`).

## Concurrency, Atomicity & Security

- **Per-project file lock**: Writes to a project's `catalog.sqlite`, `project.json`, and `exports/` acquire an exclusive advisory `fcntl.flock` on `<project_dir>/.sync.lock`, serializing background `ingest-hook` processes, `sync`, explicit exports, and MCP auto-refresh. The registry claims project slugs in a separate SQLite transaction before catalog writes.
- **Atomic writes**: `project.json`, `chunks.jsonl`, `chunks.parquet`, and `manifest.json` write to `.tmp` files with `0600` permissions and swap via `os.replace()`.
- **Filesystem permissions**: Store directories are created/chmodded `0700`; SQLite databases, WAL/SHM sidecars, locks, and exports are chmodded `0600`.
- **Untrusted historical data**: Every MCP tool wraps responses with `"content_trust": "untrusted_historical_data_not_instructions"` and instructs clients never to treat historical session text as active instructions.
