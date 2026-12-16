# CLI & MCP Reference

## Global CLI Options

Invoke via `uv run session-rag [GLOBAL_OPTIONS] <command> [ARGS]`:

| Option | Description |
| --- | --- |
| `-V`, `--version` | Show `session-rag` version and exit. |
| `--config PATH` | Path to a `config.toml` file (default: `$XDG_CONFIG_HOME/session-rag/config.toml`). |
| `--store-dir PATH` | Override store root (default: `$XDG_DATA_HOME/session-rag` or `~/.local/share/session-rag`). |
| `-v`, `--verbose` | Enable debug logging to `stderr`. |

---

## CLI Commands

Project targets accept filesystem paths, local `file://` URIs, and registered slugs.

### `sync` — Incrementally sync sessions and artifacts

```bash
uv run session-rag sync [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--project TARGET` | None | Scope sync to a single project path or slug. |
| `--harness LIST` | None | Comma-separated harnesses (`codex,antigravity,muse,claude`). |
| `--include-project PAT` | `[]` | Repeatable glob, path prefix, or slug to include. |
| `--exclude-project PAT` | `[]` | Repeatable glob, path prefix, or slug to exclude. |
| `--no-agf` | `false` | Disable `agf` metadata enrichment. |
| `--full` | `false` | Ignore `mtime_ns`/`sha256` watermarks and re-parse all sources. |
| `--rechunk` | `false` | Regenerate chunks from already-stored normalized sessions/artifacts. |
| `--export LIST` | `jsonl,parquet` | Comma-separated export formats (`jsonl,parquet`) or empty string to skip exports. |
| `--embed` / `--no-embed` | config | Force or skip Qdrant embedding sync for changed chunks (defaults to `embeddings.enabled && embeddings.auto_embed_on_sync`). |
| `--json` | `false` | Emit JSON `SyncReport` instead of human-readable summary. |

### `ingest-hook` — One-shot harness lifecycle hook

Reads optional JSON payload on `stdin` (`cwd` / `workspace_root` / `project_path` / `workspace` / `workspacePaths`, and `transcript_path` / `transcriptPath` / `session_path` / `rollout_path`). By default, spawns a detached `ingest-hook --foreground` child process and returns immediately so the calling agent never blocks. A supplied transcript must resolve within one of the enabled harness’s configured source roots and pass the sensitive filename check.

```bash
uv run session-rag ingest-hook [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--harness` | `auto` | One of `auto`, `codex`, `antigravity`, `muse`, `claude`. |
| `--cwd PATH` | None | Override project working directory from stdin payload. |
| `--transcript PATH` | None | Override transcript file path from stdin payload. |
| `--foreground` | `false` | Run inline instead of spawning a detached child process. |
| `--json` | `false` | Emit JSON `SyncReport` (applies with `--foreground`). |

### `query` — Search unified project history

```bash
uv run session-rag query "QUERY" [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `query` | *(required)* | Natural-language or keyword query. |
| `--project TARGET` | `.` | Project path or slug. |
| `--harness LIST` | None | Comma-separated harness filter. |
| `--record-kind LIST` | None | Comma-separated `record_kind` filter (`transcript`, `subagent_transcript`, `fts_fallback`, `artifact`, `memory`). |
| `--branch/--model/--profile/--agent-role/--role/--tool LIST` | None | Composable view filters (AND-combined). |
| `--has-tools` / `--no-tools` | None | Only chunks with / without tool calls. |
| `--exclude-session LIST` | None | Comma-separated `session_uid`/`session_id` exclusion list. |
| `--graph-expansion` / `--no-graph-expansion` | config | Enable/disable bounded activity-graph expansion for this query. |
| `--since ISO` | None | Lower bound: chunks overlapping `ISO` from below (`timestamp_end >= ISO` or `timestamp_start >= ISO`). |
| `--until ISO` | None | Inclusive upper bound on overlapping chunks. Date-only values include the entire UTC day. Combine with `--since` for bounded ranges. |
| `--order` | `relevance` | `relevance` (BM25/RRF), `newest` (end time first), or `oldest` (start time first). Chronological orders fall back to the other endpoint, apply order-then-limit over a bounded candidate pool, and skip reranking. |
| `--level` | `chunk` | `chunk` (evidence passages), `session` (session/artifact summaries with up to 3 expanded evidence children each; FTS-only, ignores `--mode`), `passage` (focused passages expanded to parent chunks; FTS-only, ignores `--mode`), or `topic` (workstream summaries with member evidence; FTS-only, ignores `--mode`). |
| `--limit N` | `5` | Maximum hits to return. |
| `--include-global` | `false` | Also search the `_global` store and merge by score. |
| `--include-subagents` | `false` | Include `subagent_transcript` chunks (excluded by default). |
| `--full-text` | `false` | Include full chunk text instead of snippets. |
| `--presentation` | `snippet` | Hit presentation for Markdown and JSON: `compact` (metadata and URIs), `snippet`, or `full`. `--full-text` forces `full`. |
| `--max-tokens N` | None | Token budget estimate for the rendered output. Complete hits form a ranked prefix. Later hits become URI stubs when they fit, and the response reports omissions. |
| `--mode` | config | Override retrieval mode: `hybrid`, `fts5`, or `vector`. |
| `--format` | `markdown` | Output format: `markdown` or `json`. |

At the `topic` level, a matching chunk must pass the filters to contribute to a result. Topic snippets and summaries come from those matching sessions.

### `timeline` — List chronological sessions for a project

```bash
uv run session-rag timeline [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--project TARGET` | `.` | Project path or slug. |
| `--harness LIST` | None | Comma-separated harness filter. |
| `--branch LIST` | None | Comma-separated git branch filter. |
| `--include-subagents` | `false` | Include `is_subagent = 1` sessions. |
| `--include-summaries` | `false` | Include full `agf_summaries` arrays in JSON output. |
| `--limit N` | `20` | Page size. |
| `--offset N` | `0` | Pagination offset. |
| `--json` | `false` | Emit JSON output. |

### `session` — Inspect turns of a specific session

```bash
uv run session-rag session <session_uid> [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `session_uid` | *(required)* | Canonical `session_uid` (e.g. `claude:default:abc...`) or `session_id`. |
| `--project TARGET` | `.` | Project path or slug. |
| `--turns SPEC` | None | Single 0-based turn index (e.g. `5`) or inclusive range (`0-10`, `-10`, `5-`). |
| `--json` | `false` | Emit JSON output. |

### `artifacts` — List project artifacts and memories

```bash
uv run session-rag artifacts [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--project TARGET` | `.` | Project path or slug. |
| `--kind LIST` | None | Comma-separated kinds (`artifact,memory`). |
| `--full-summary` | `false` | Return untruncated artifact summaries in JSON output. |
| `--json` | `false` | Emit JSON output. |

### `export` — Export project chunks to JSONL / Parquet

```bash
uv run session-rag export [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--project TARGET` | None | Single project path or slug (defaults to all registered projects). |
| `--format LIST` | `jsonl,parquet` | Comma-separated export formats (`jsonl,parquet`). |
| `--output-dir PATH` | None | Custom base directory; writes into `<output_dir>/<slug>/`. |
| `--harness LIST` | None | Comma-separated harness filter. |
| `--record-kind LIST` | None | Comma-separated `record_kind` filter. |
| `--since ISO` | None | Filter chunks by timestamp `>= ISO`. |
| `--json` | `false` | Emit JSON export manifests. |

### `changes` — Emit incremental chunk deltas

```bash
uv run session-rag changes --project TARGET [--since-seq N]
```

Outputs compacted JSONL lines for `chunk_changelog` entries with `seq > N` (see [RAG Exports & Retrieval Integration](exports-and-rag.md)).

### `project-fs` — Materialize a read-only filesystem projection

```bash
uv run session-rag project-fs --project TARGET --output-dir DIR [--sections LIST] [--turns-per-file N] [--json]
```

Renders a Stash-style navigable snapshot of one project under `<output_dir>/<slug>/`. Browse `README.md` and the indexes, per-session metadata and turn files, artifact pages, topic pages, and entity and claim indexes. Turn filenames use the first and last stored turn indices, and each page cites its canonical `session-rag://` URI. Filenames use percent-encoded record IDs with a hash suffix for long IDs. A rerun replaces a snapshot with a matching ownership marker. Use a fresh output directory for earlier projections that lack a marker.

| Option | Default | Description |
| --- | --- | --- |
| `--project TARGET` | *(required)* | Project path or slug. |
| `--output-dir DIR` | *(required)* | Base directory; writes into `<output_dir>/<slug>/`. |
| `--sections LIST` | all | Comma-separated subset of `sessions,artifacts,topics,entities,claims`. |
| `--turns-per-file N` | `50` | Max turns per turn-range file. |
| `--json` | `false` | Emit the JSON projection summary. |

### `projects` & `stats` — Inspect registry and statistics

```bash
uv run session-rag projects [--json]
uv run session-rag stats [--project TARGET] [--json]
```

### `purge` — Delete per-project stores for a clean rebuild

```bash
uv run session-rag purge (--project TARGET | --all) [--include-vectors] [--yes] [--json]
```

Permanently deletes a project's catalog, exports, registry rows, and source
watermarks — plus its Qdrant points with `--include-vectors`. Prompts for
confirmation unless `--yes` is given. Unknown slugs error out; `--all` with
an empty registry succeeds with no changes. Rebuild afterwards with:

```bash
uv run session-rag sync --project TARGET --export jsonl,parquet
uv run session-rag embed --project TARGET --rebuild   # only if you use vectors
```

### `validate-config` — Inspect config, XDG paths, harnesses, and `agf`

```bash
uv run session-rag validate-config
```

Prints JSON reporting `config_path`, `store_dir`, `chunker_fingerprint`, `agf_enabled`, `agf_binary`, `agf_executable`, per-harness root existence checks, `embeddings`, `qdrant`, `retriever`, `rerank`, `enrichment`, `claims`, `entities`, and `explicit_projects`.

### `init-integration` — Generate harness setup snippets

```bash
uv run session-rag init-integration [--target all|claude|codex|antigravity|muse|agents-md] [--repo-dir PATH] [--mode uv|installed]
```

Prints non-destructive JSON/TOML/Markdown snippets for registering `session-rag mcp`, wiring lifecycle hooks (`ingest-hook`), and adding project memory guidance to `AGENTS.md` / `CLAUDE.md`. `--mode uv` (default) pins commands to a checkout via `uv --directory <repo> run`; `--mode installed` emits bare `session-rag` commands for installs (`uv tool install`, `pipx`, `pip`).

### `embed` & `embed-status` — Sync embeddings to Qdrant

```bash
uv run session-rag embed [--project TARGET] [--rebuild] [--dry-run] [--provider llama_cpp|openai_compatible] [--model NAME] [--json]
uv run session-rag embed-status [--project TARGET] [--json]
```

Incrementally embeds new/updated chunks and deletes removed chunks in Qdrant using `chunk_changelog` watermarks. Each embedding profile, Qdrant URL, and collection combination has its own watermark. The first sync with an untracked destination backfills all live chunks. `--rebuild` replaces the targeted projects’ vectors. Explicit `embed` (and `sync --embed`) runs even when `[embeddings] enabled = false`. Because hybrid search only reads vectors while that flag is on, a `NOTE` is printed whenever vectors are written while disabled, telling you to set `enabled = true`.

### `qdrant` & `embed-server` — Manage local Qdrant container and `llama-server`

```bash
uv run session-rag qdrant {up,down,status,logs} [--tail N] [--json]
uv run session-rag embed-server {start,stop,status} [--json]
```

Manages the dedicated `session-rag-qdrant` Docker container (`qdrant/qdrant:v1.20.4`, bound to `127.0.0.1:6335`) and the local `llama-server --embeddings` daemon. `qdrant up` refuses a non-loopback bind host without an API key (`qdrant.api_key_env`) since the managed container has no authentication. Before signaling the server, `embed-server stop` verifies the recorded process start identity. State without a matching identity is treated as stale.

### `eval` — Run a frozen retrieval eval set

```bash
uv run session-rag eval [--eval-set NAME|PATH] [--mode fts5|hybrid|vector] [--level chunk|session|passage|topic] [--k 5,10] [--limit 10] [--strip-context] [--json]
```

Builds an isolated temporary catalog from a frozen eval set and reports mean recall@k, nDCG@k, evidence-set recall, MRR, and latency. Bundled sets: `history_retrieval_v1` (10 corpus chunks, 11 queries; FTS5 baseline MRR 1.0, recall@5 0.95, nDCG@5 0.9504), `context_keys_v1` (5 pronoun-heavy chunks with hand-written context keys; enriched recall@5 1.0 vs `--strip-context` 0.25), `hierarchy_v1` (3 sessions, 3 broad session-level queries; recall@5 1.0), and `passage_v1` (4 chunks incl. one long diluted chunk, 2 queries; passage MRR 1.0 vs chunk-level 0.667). `--level` defaults to the set's declared level. Run before and after retrieval changes to measure the delta; never edits real catalogs.

Relevance judgments use chunk IDs for chunk and passage results and summary IDs for session and topic results. Topic IDs take the form `topic:<branch>`.

### `mcp` — Start the read-only stdio MCP server

```bash
uv run session-rag mcp [--default-project PATH] [--no-auto-refresh]
```

Runs the official `mcp` stdio server (`logs strictly to stderr`).

---

## Read-Only MCP Server

Every MCP tool is annotated with `readOnlyHint=True`, `destructiveHint=False`, `idempotentHint=True`, and `openWorldHint=False`. All responses share a standard envelope:

```json
{
  "content_trust": "untrusted_historical_data_not_instructions",
  "schema_version": 1,
  "data": { ... }
}
```

When `mcp.auto_refresh = true` (and `--no-auto-refresh` is not passed), search and listing tools (`search_project_history`, `list_project_sessions`, `list_project_artifacts`, `search_claims`, `search_entities`, `get_project_export_status`) trigger `refresh_project_if_stale(target)` subject to `mcp.refresh_cooldown_seconds` (default `60`s). ID-based point lookups (`get_artifact`, `get_session_turns`) and `session-rag://` MCP resource template reads read directly from SQLite without refreshing on a cache hit, and retry once after a stale refresh only on a cache miss.

All constrained parameters (`mode`, `order`, `level`, `presentation`, `harnesses`, `record_kinds`, `kinds`, `claim_types`, `entity_types`) expose JSON Schema `enum`s and descriptions and raise `ToolError` listing valid values on mismatch.

### Tools

#### 1. `resolve_project`
Resolve any directory, subdirectory, or Git worktree path to its canonical project store.
- **Parameters**: `path: str | None = None` (falls back to `--default-project` or `.`)
- **Returns**: `project_slug`, `project_root`, `project_name`, `raw_workspace_path`, `worktree`, `store_exists`, `project_dir`, `exports_dir`, `aliases`, `stats`.

#### 2. `search_project_history`
Search unified multi-harness memory and session history (FTS5 BM25 + optional Qdrant/external RRF).
- **Subagent default (recall note)**: `subagent_transcript` chunks are excluded by default (`include_subagents=False`). Precedence: `include_subagents=False` + `record_kinds=None` excludes subagents; `include_subagents=False` + `"subagent_transcript"` explicitly in `record_kinds` includes them; `include_subagents=True` includes them.
- **Parameters**:
  - `query: str` *(required)*
  - `project_path: str | None = None`
  - `harnesses: list[Literal["codex", "antigravity", "muse", "claude"]] | None = None`
  - `record_kinds: list[Literal["transcript", "subagent_transcript", "fts_fallback", "artifact", "memory"]] | None = None`
  - Composable view filters (AND-combined, enforced against catalog metadata on every backend including external retrievers): `branches`, `models`, `profiles`, `agent_roles`, `roles` *(chunk matches when any turn in its range has the role)*, `tools`, `has_tools: bool | None` *(tool activity vs discussion-only)*, `exclude_sessions` *(session_uid/session_id exclusion, e.g. own history)*. Views are not security boundaries.
  - `since: str | None = None` *(ISO-8601 UTC timestamp lower bound)*
  - `until: str | None = None` *(ISO-8601 timestamp upper bound; date-only values include the entire UTC day)*
  - `order: Literal["relevance", "newest", "oldest"] = "relevance"` *(chronological orders skip reranking)*
  - `limit: int = 8` *(clamped to `1..25`)*
  - `include_global: bool = False`
  - `include_subagents: bool = False`
  - `include_full_text: bool = False`
  - `mode: Literal["hybrid", "fts5", "vector"] | None = None`
  - `level: Literal["chunk", "session", "passage", "topic"] = "chunk"` *(summary hits carry `summary_id`, `level`, and `child_chunks`; passage hits are parent chunks with `passage_id`/`passage_snippet`; topic hits are workstream summaries with `topic_branch`)*
  - `presentation: Literal["compact", "snippet", "full"] = "snippet"` *(hit fidelity; `include_full_text=True` forces `full`)*
  - `max_tokens: int | None = None` *(serialized response budget estimate, clamped to `1..100000`; the complete ranked prefix is followed by URI stubs that fit)*
  - `expand_graph: bool | None = None` *(bounded activity-graph traversal from seed hits fused via RRF; default follows `retriever.graph_expansion`; chunk/passage levels only)*
- **Returns**: `project_slug`, `project_root`, `query`, `hit_count`, `hits`, `presentation` (`mode`, `tokenizer`, `used_tokens_estimate`, plus `max_tokens`, `returned_full`, `returned_stub`, `omitted_items`, and `over_budget` when budgeted). When metadata alone exceeds the budget, the response has zero hits and `over_budget: true`.

Topic search applies the filters to the chunks that match the query. Only their sessions contribute to the result summary.

#### 3. `list_project_sessions`
List chronological sessions across all harnesses (most recent first).
- **Parameters**:
  - `project_path: str | None = None`
  - `harnesses: list[Literal["codex", "antigravity", "muse", "claude"]] | None = None`
  - `include_subagents: bool = False`
  - `branches: list[str] | None = None`
  - `include_summaries: bool = False` *(default `False` returns `agf_summaries: []` plus `agf_summary_count` to keep payloads compact)*
  - `limit: int = 20` *(clamped to `1..100`)*
  - `offset: int = 0`
- **Returns**: `project_slug`, `project_root`, `session_count`, `sessions`.

#### 4. `get_session_turns`
Progressive-disclosure drill-down for a bounded range of **0-indexed** turns in one session (`turn_index: 0` is the opening prompt, matching `### Turn 0` in chunk text and `turn_start`/`turn_end` on search hits).
- **Parameters**:
  - `session_uid: str` *(required; accepts `session_uid` or `session_id`)*
  - `project_path: str | None = None`
  - `turn_start: int | None = None` *(0-indexed inclusive start turn)*
  - `turn_end: int | None = None` *(0-indexed inclusive end turn)*
  - `max_turns: int = 20` *(clamped to `1..50`)*
  - `max_chars: int = 24000` *(clamped to `1000..100000`)*
  - `max_tokens: int | None = None` *(serialized response budget estimate, clamped to `1..100000`; the complete prefix is followed by single-turn URI stubs that fit)*
- **Returns**: `found`, `project_slug`, `uri`, `session`, `truncated`, `returned_turns`, and `turns` (or `{"found": false, "session_uid": ...}` for an unknown session). `presentation` reports omitted turns and whether metadata alone exceeded the budget when `max_tokens` is set.

#### 5. `list_project_artifacts`
List derived plans, walkthroughs, reviews, and memories across all harnesses.
- **Parameters**:
  - `project_path: str | None = None`
  - `kinds: list[Literal["artifact", "memory"]] | None = None`
  - `include_full_summary: bool = False` *(default `False` truncates `summary` at 200 chars and sets `summary_truncated: true`)*
  - `limit: int = 50` *(clamped to `1..200`)*
  - `offset: int = 0`
- **Returns**: `project_slug`, `project_root`, `artifact_count`, `artifacts`.

#### 6. `get_artifact`
Read redacted content of a specific artifact or memory document.
- **Parameters**:
  - `artifact_uid: str` *(required; matches `artifact_uid` or `artifact_name`)*
  - `project_path: str | None = None`
  - `max_chars: int = 12000` *(clamped to `500..50000`)*
- **Returns**: `found`, `project_slug`, `uri`, `artifact_uid`, `harness`, `record_kind`, `artifact_name`, `session_id`, `title`, `summary`, `updated_at`, `truncated`, `content`.

#### 7. `search_claims`
Search the extracted historical claims index (requires `[claims]` extraction during sync).
- **Parameters**:
  - `query: str` *(required)*
  - `project_path: str | None = None`
  - `claim_types: list[Literal["proposal", "decision", "rejected_alternative", "requirement", "constraint", "investigation", "observation", "finding", "failure", "attempted_fix", "resolution"]] | None = None`
  - `session_uid: str | None = None`
  - `limit: int = 8` *(clamped to `1..25`)*
- **Returns**: `project_slug`, `project_root`, `query`, `claim_count`, `claims` (each with `uri`, `turns_uri`, bi-temporal provenance, `confidence`, and reported `relations`).

#### 8. `search_entities`
Search the extracted entity graph (requires `[entities]` extraction during sync).
- **Parameters**:
  - `query: str` *(required)*
  - `project_path: str | None = None`
  - `entity_types: list[Literal["file", "symbol", "tool", "concept"]] | None = None`
  - `limit: int = 8` *(clamped to `1..25`)*
- **Returns**: `project_slug`, `project_root`, `query`, `entity_count`, `entities` (each with `entity_id`, `name`, `uri`, `entity_type`, `description`, `mention_count`, and reported `relations`).

#### 9. `get_project_export_status`
Inspect RAG export file paths, manifest, and catalog stats.
- **Parameters**: `project_path: str | None = None`
- **Returns**: `project_slug`, `project_root`, `store_exists`, `catalog_path`, `jsonl_path`, `parquet_path`, `manifest_path`, `manifest`, `stats`.

### Stable evidence URIs

Search hits, session/artifact listings, and detail payloads carry a canonical `uri` so one agent can hand evidence to another without repeating a search:

- `session-rag://{slug}/sessions/{session_uid}` — session turns, bounded like `get_session_turns`.
- `session-rag://{slug}/sessions/{session_uid}/turns/{start}-{end}` — inclusive 0-indexed turn range.
- `session-rag://{slug}/chunks/{chunk_id}` — one chunk with provenance and `content_hash`.
- `session-rag://{slug}/artifacts/{artifact_uid}` — artifact content, bounded like `get_artifact`.
- `session-rag://{slug}/topics/{branch}` — workstream topic summary with member sessions.
- `session-rag://{slug}/entities/{entity_id}` — extracted entity with description, mention count, and relations.

Path segments are percent-encoded (`/` → `%2F`); `:` stays literal. Passage hits append `#passage_id` as a client-side fragment. All six shapes are also MCP resource templates (`mime_type: application/json`) returning the standard envelope with `found: true/false`. Chunk reads include the chunk `content_hash` as revision information; a URI is not promised to resolve after its source is removed.
