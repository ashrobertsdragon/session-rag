# RAG Exports & Retrieval Integration

`session-rag` includes built-in Qdrant vector indexing and hybrid retrieval (supporting local `llama.cpp` and OpenAI-compatible APIs), and also provides embedding-ready per-project exports, an incremental changelog stream, post-sync automation hooks, and a pluggable external retriever interface.

## Built-In Qdrant Embeddings Sync

1. Start the dedicated local Qdrant container (`127.0.0.1:6335`):

   ```bash
   uv run session-rag qdrant up
   # or: docker compose up -d
   ```

2. Configure `[embeddings]` in `config.toml` (either `provider = "llama_cpp"` with `hf_repo`/`model_path`, or `provider = "openai_compatible"` with `base_url`, `model`, `api_key_env`).
3. Run incremental embedding sync:

   ```bash
   uv run session-rag embed
   ```

Each project tracks a `qdrant_sync_seq:<profile_fp>:<destination_fp>` watermark inside `catalog_meta`. The destination fingerprint covers the Qdrant URL and collection. The syncer reads compacted deltas from `chunk_changelog`, storing vectors inside a single multitenant Qdrant collection (`<collection_prefix>_<profile_fp>`) partitioned by `project_slug` (`is_tenant = true`). Full chunk text remains in `catalog.sqlite`.

## Export Files

By default, exports are written atomically to `<store_dir>/projects/<project_slug>/exports/`:

| File | Description |
| --- | --- |
| `chunks.jsonl` | Newline-delimited JSON objects matching the chunk export schema. |
| `chunks.parquet` | Zstd-compressed PyArrow Parquet table using `PARQUET_SCHEMA` (`src/session_rag/exporters.py`). |
| `manifest.json` | Export metadata (`schema_version` = `2`, `project_slug`, `exported_at`, `latest_changelog_seq`, `chunker_fingerprint`, `complete`, `chunk_count`, `total_tokens`, `counts_by_harness`, `counts_by_kind`, and `files` with `path`, `sha256`, `size_bytes`). |

The manifest is published after all requested formats are written. It marks an unfiltered snapshot with `complete: true`. When a sync requests exports, it refreshes a missing, filtered, or stale snapshot even if the source files are unchanged. Sync and explicit exports share the project lock and read both the chunks and the changelog sequence from the same catalog snapshot. A lifecycle-hook export can have a null `chunker_fingerprint` while the project awaits bulk rechunking.

Trigger or filter exports directly:

```bash
uv run session-rag export --project /path/to/repo --format jsonl,parquet
uv run session-rag export --project rag --harness claude,codex --since 2026-11-01T00:00:00Z
```

## Chunk Schema (JSONL & Parquet)

Every row in `chunks.jsonl` and `chunks.parquet` contains these 37 strongly typed fields:

| Field | Parquet Type | Description |
| --- | --- | --- |
| `chunk_id` | `string` | `sha256("{owner_uid}:{record_kind}:{chunk_index}:{content_hash}")[:32]`. |
| `project_slug` | `string` | Canonical project slug. |
| `project_root` | `string` | Canonical project root path. |
| `project_name` | `string` | Human-readable project name. |
| `raw_workspace_path` | `string` | Original workspace path/URI recorded by the harness. |
| `worktree` | `string` | Worktree path when distinct from `project_root`. |
| `text` | `string` | Redacted chunk text including metadata header. |
| `content_hash` | `string` | Full SHA-256 hex digest of `text`. |
| `token_count` | `int32` | Token count (`cl100k_base` or heuristic fallback). |
| `char_count` | `int32` | Character length of `text`. |
| `chunk_index` | `int32` | Zero-based chunk index within the session/artifact. |
| `total_chunks` | `int32` | Total chunks generated for the session/artifact. |
| `record_kind` | `string` | `transcript`, `subagent_transcript`, `fts_fallback`, `artifact`, or `memory`. |
| `harness` | `string` | `codex`, `antigravity`, `muse`, or `claude`. |
| `profile` | `string` | Configured profile name (e.g. `default`, `meredith`). |
| `session_uid` | `string` | Canonical `"{harness}:{profile}:{session_id}"` (null for artifacts/memories). |
| `artifact_uid` | `string` | Canonical artifact/memory UID (null for sessions). |
| `session_id` | `string` | Raw harness session/conversation ID. |
| `parent_session_id` | `string` | Parent session ID for subagents. |
| `is_subagent` | `bool` | Whether the source is a subagent session. |
| `agent_role` | `string` | Subagent role/name if available. |
| `title` | `string` | Session or artifact title. |
| `git_branch` | `string` | Git branch associated with the session. |
| `model` | `string` | Primary or latest LLM identifier. |
| `source_path` | `string` | Path to the raw source file (or `<db>#fts:<cid>`). |
| `artifact_name` | `string` | Relative artifact/memory filename (null for sessions). |
| `turn_start` | `int32` | First `turn_index` included in the chunk (null for artifacts). |
| `turn_end` | `int32` | Last `turn_index` included in the chunk (null for artifacts). |
| `timestamp_start` | `string` | Earliest UTC ISO-8601 timestamp in the chunk. |
| `timestamp_end` | `string` | Latest UTC ISO-8601 timestamp in the chunk. |
| `has_thinking` | `bool` | Whether thinking blocks are present and included. |
| `has_tool_calls` | `bool` | Whether tool call summaries are present and included. |
| `tool_names` | `list<string>` | Sorted distinct tool names invoked in the chunk. |
| `redaction_count` | `int32` | Number of secret redactions applied within the chunk. |
| `collected_at` | `string` | UTC ISO-8601 collection timestamp. |
| `context_text` | `string` | Generated situating context key (empty when unenriched; never part of the evidence). |
| `context_version` | `string` | Enrichment recipe fingerprint, or null when unenriched. |

## Incremental Changelog Feed (`changes`)

Downstream embedding pipelines can avoid re-embedding entire projects by tracking `latest_changelog_seq` and pulling compacted deltas:

```bash
uv run session-rag changes --project rag --since-seq 42
```

Each line on stdout is a JSON object representing the latest operation (`upsert` or `delete`) per `chunk_id` after `since_seq`:

```json
{
  "seq": 43,
  "op": "upsert",
  "chunk_id": "a1b2c3d4...",
  "content_hash": "...",
  "recorded_at": "2026-11-29T18:00:00Z",
  "session_uid": "claude:default:abc...",
  "artifact_uid": null,
  "chunk": { "...": "full 37-field export dict (null when op == 'delete')" }
}
```

### Automating Downstream Sync (`post_sync_command`)

Configure `[hooks]` in `config.toml` to run an indexer whenever a project's chunks change (`changed_chunks > 0`):

```toml
[hooks]
post_sync_command = "python /path/to/embed_sync.py --slug {project_slug} --exports {export_dir}"
```

Available template placeholders: `{project_slug}`, `{project_dir}`, `{export_dir}`, `{changed_chunks}`.

## Hybrid Vector Retrieval (`retriever.external_command`)

To combine local FTS5 BM25 search with an external vector store (e.g., Qdrant, pgvector, LanceDB, or FAISS), set `[retriever]` in `config.toml`:

```toml
[retriever]
external_command = "uv --directory /path/to/embedder run embedder-search"
external_timeout_seconds = 10
```

### Subprocess Protocol

1. **stdin**: `session-rag` sends a single JSON object:

   ```json
   {
     "project_slug": "rag",
     "query": "how does chunking handle overlap",
     "limit": 16,
     "filters": {
       "harnesses": ["claude", "codex"],
       "record_kinds": null,
       "since": "2026-11-01T00:00:00Z",
       "until": null,
       "include_subagents": false,
       "branches": null,
       "models": null,
       "profiles": null,
       "agent_roles": null,
       "roles": null,
       "tools": null,
       "has_tools": null,
       "exclude_sessions": null
     }
   }
   ```

2. **stdout**: The external command returns a JSON array of ranked chunk matches:

   ```json
   [
     {"chunk_id": "a1b2c3d4...", "score": 0.92},
     {"chunk_id": "e5f6a7b8...", "score": 0.87}
   ]
   ```

`HybridRetriever` (`src/session_rag/retriever.py`) combines the FTS5, Qdrant, external, and optional activity-graph legs using configurable weighted Reciprocal Rank Fusion (`score = sum(weight / (rrf_k + rank))`, `rrf_k = 60.0` default), tagging `retrieval_source` as `"hybrid_rrf"`, `"fts5"`, `"qdrant"`, `"external"`, or `"graph"` (with a `"+rerank"` suffix when cross-encoder reranked). If the external command fails, times out, or returns non-JSON, `session-rag` logs a warning and gracefully falls back to the remaining backends.
