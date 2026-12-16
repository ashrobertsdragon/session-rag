# Configuration Guide

`session-rag` works out of the box with XDG defaults and zero configuration. To customize harness paths, chunking, redaction, hooks, or explicit project groupings, create a TOML configuration file.

## Config & Store Locations

- **Default config path**: `$XDG_CONFIG_HOME/session-rag/config.toml` (defaults to `~/.config/session-rag/config.toml`)
- **Default store directory**: `$XDG_DATA_HOME/session-rag` (defaults to `~/.local/share/session-rag`)

Override either per invocation with `--config <path>` or `--store-dir <path>`. Check resolved paths and discovered roots anytime with:

```bash
uv run session-rag validate-config
```

See [config.example.toml](../config.example.toml) for a ready-to-copy template.

## Top-Level Settings

```toml
store_dir = "~/.local/share/session-rag"
```

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `store_dir` | string (path) | `$XDG_DATA_HOME/session-rag` | Root directory holding `registry.sqlite` and `projects/<slug>/`. Overridden by `--store-dir`. |

## `[harnesses]` and Multi-Profile Roots

Enable or disable individual harnesses and declare named profile root directories.

```toml
[harnesses]
codex = true
antigravity = true
muse = true
claude = true

[harnesses.codex_roots]
default = "~/.codex"
# calvin = "~/.profiles/calvin/.codex"

[harnesses.antigravity_roots]
default = "~/.gemini/antigravity-cli"

[harnesses.muse_roots]
default = "~/.local/share/muse"

[harnesses.claude_roots]
# Omit this table to auto-discover ~/.claude and ~/.profiles/*/.claude.
# Defining it replaces auto-discovery with the explicit map below.
# default = "~/.claude"
# meredith = "~/.profiles/meredith/.claude"
```

| Key | Default | Description |
| --- | --- | --- |
| `codex`, `antigravity`, `muse`, `claude` | `true` | Toggle discovery/sync for each harness. |
| `codex_roots` | `{"default": "~/.codex"}` | Profile-name to Codex directory mapping. |
| `antigravity_roots` | `{"default": "~/.gemini/antigravity-cli"}` | Profile-name to Antigravity CLI directory mapping. |
| `muse_roots` | `{"default": "~/.local/share/muse"}` | Profile-name to Muse Code data directory mapping. |
| `claude_roots` | Auto-discovered | When omitted, discovers `~/.claude` as `"default"` and each `~/.profiles/<name>/.claude` as `<name>`. When specified, uses only the specified entries. |

## `[collection]`

Controls which secondary record types are collected during syncs and hook ingestions.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `include_subagents` | bool | `true` | Collect subagent transcripts (`*/subagents/*.jsonl`, `subagent/*/session.jsonl`, nested Antigravity/Codex subagents). |
| `include_artifacts` | bool | `true` | Collect Antigravity `brain/<cid>/*.md` artifacts (plans, walkthroughs, reviews). |
| `include_memories` | bool | `true` | Collect Codex `memories/**/*.md` and Claude `projects/<enc>/memory/**/*.md`. |
| `include_codex_archives` | bool | `true` | Collect Codex `archived_sessions/**/*.jsonl` and `.jsonl.zst`. |
| `include_antigravity_fts_fallback` | bool | `true` | Fall back to `conversation_summaries.db` (`conversations_fts`) when `transcript.jsonl` is absent. |
| `exclude_empty_sessions` | bool | `true` | Skip sessions that produce zero normalized turns. |

## `[agf]`

Controls optional metadata enrichment via the external `agf` binary (`src/session_rag/agf_enricher.py`).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `true` | Enable `agf` enrichment for `sync`. MCP auto-refresh and `ingest-hook` skip this enrichment. |
| `binary` | string (path) or unset | Installed `agf` on an absolute `PATH` entry outside the checkout | Set `agf.binary` explicitly to use an executable from the checkout. |
| `timeout_seconds` | int | `30` | Subprocess timeout per paginated `agf search` call. |

## `[content]`

Controls how turns, reasoning blocks, and tool calls are formatted before chunking. Changes to `[content]` or `[chunking]` trigger rechunking on the next bulk sync that includes the project, even if its sources are unchanged. A lifecycle hook can index one transcript with the new settings before that sync completes the project-wide rechunk.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `include_thinking` | bool | `true` | Include `<thinking>` blocks in rendered turns. |
| `include_tool_summaries` | bool | `true` | Include concise `Tools:` target/status/preview lines in rendered turns. |
| `max_tool_arg_chars` | int | `200` | Maximum characters kept for extracted tool targets. |
| `max_tool_output_chars` | int | `300` | Maximum characters kept for tool error/output previews. |
| `max_thinking_chars` | int | `4000` | Truncation ceiling per turn's thinking block. |

## `[chunking]`

Controls token budgets for `chunk_session` and `chunk_artifact` (counted with `tiktoken` `cl100k_base` when available, falling back to `~4` chars/token).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `target_tokens` | int | `1800` | Target chunk size (including the chunk metadata header). |
| `max_tokens` | int | `2000` | Maximum body + overlap threshold before splitting. |
| `min_tokens` | int | `200` | Configured minimum chunk size parameter stored in the chunker config/fingerprint. |
| `overlap_tokens` | int | `150` | Tail overlap carried between consecutive session chunks (capped at 25% of target body budget). |
| `passage_tokens` | int | `200` | Search passage tile size; each chunk is split into non-overlapping passages for `passage`-level retrieval. Part of the chunker fingerprint (changes trigger rechunking). |

## `[filters]`

Restrict which resolved projects are indexed.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `include_projects` | list of strings | `[]` | Allowlist of slugs, project names, path prefixes, or globs. Empty means allow all. |
| `exclude_projects` | list of strings | `[]` | Denylist evaluated after `include_projects`. |

CLI flags `--include-project` and `--exclude-project` on `session-rag sync` append to these lists.

## `[redaction]`

Controls secret/credential scrubbing prior to persistence and export (`src/session_rag/redaction.py`).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `true` | Enable built-in + custom secret redaction. |
| `extra_patterns` | list of regex strings | `[]` | Additional Python regular expressions replaced with `[REDACTED:CUSTOM]`. |

Built-in rules include `PEM_PRIVATE_KEY`, `ANTHROPIC_KEY`, `OPENAI_KEY`, `GITHUB_TOKEN`, `AWS_ACCESS_KEY`, `GCP_API_KEY`, `SLACK_TOKEN`, `HUGGINGFACE_TOKEN`, `STRIPE_KEY`, `JWT`, `AUTH_HEADER`, `DB_URI_CREDENTIALS` (`[REDACTED:DB_PASSWORD]`), `JSON_SECRET`, and `ENV_SECRET`.

In serialized JSON, `JSON_SECRET` replaces nonempty strings and numbers under recognized credential keys. These include `user_token`, `session_token`, `csrf_token`, `secret`, `passwd`, and `pwd`. Object, array, boolean, and null values fall outside this field-name rule. Use `sync --full` to apply current redaction rules to previously indexed sources that are still available.

## `[mcp]`

Controls on-read auto-refresh behavior in `session-rag mcp`.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `auto_refresh` | bool | `true` | Refresh the queried project's store on read when stale (bypassed by `--no-auto-refresh`). |
| `refresh_cooldown_seconds` | int | `60` | Minimum seconds between on-demand refreshes of the same project. |

## `[hooks]`

Run a downstream command whenever a project sync or `ingest-hook` produces `changed_chunks > 0`.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `post_sync_command` | string or unset | `None` | Shell-split command template (`shlex.split`, `shell=False`, 120s timeout). Supported placeholders: `{project_slug}`, `{project_dir}`, `{export_dir}`, `{changed_chunks}`. |

## `[embeddings]` & `[embeddings.llama_cpp]`

Configure semantic embeddings using either a local `llama.cpp` server (`llama-server --embeddings`) or an OpenAI-compatible `/v1/embeddings` API (OpenAI, OpenRouter, Mistral, Ollama, vLLM, etc.).

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Enable built-in Qdrant vector search during `query` / MCP search. Explicit `embed` / `sync --embed` writes vectors even while `false`, and then prints a reminder to flip this flag. |
| `provider` | string | `"llama_cpp"` | `"llama_cpp"` or `"openai_compatible"`. |
| `auto_embed_on_sync` | bool | `false` | Automatically embed changed chunks after `sync` / `ingest-hook`. |
| `model` | string | `"nomic-embed-text-v1.5"` | Model identifier sent in `/v1/embeddings` requests. |
| `dimensions` | int or unset | `None` | Optional output dimension count passed to endpoints that support it. |
| `base_url` | string or unset | Auto | Defaults to `http://<llama_cpp.host>:<llama_cpp.port>/v1` for `llama_cpp`, or `https://api.openai.com/v1` for `openai_compatible`. |
| `api_key_env` | string or unset | `"OPENAI_API_KEY"` | Environment variable holding the bearer API key. |
| `api_key` | string or unset | `None` | Optional inline key fallback (prefer `api_key_env`). |
| `batch_size` | int | `32` | Texts per `/v1/embeddings` batch. |
| `max_input_tokens` | int | `2048` | Client-side truncation ceiling before embedding. |
| `query_prefix` / `document_prefix` | string | `""` | Optional asymmetric prefixes (e.g., `"search_query: "` / `"search_document: "`). |
| `normalize` | bool | `true` | L2-normalize returned vectors client-side. |
| `timeout_seconds` / `query_timeout_seconds` | float | `60.0` / `5.0` | Batch indexing timeout vs interactive search timeout. |
| `max_retries` | int | `3` | Retry attempts on HTTP 429/5xx or transport errors during indexing. |
| `chunking_strategy` | string | `"per_chunk"` | `"per_chunk"` embeds each chunk alone; `"late_window"` (experimental) prepends a truncated window of sibling chunk text so pooled embeddings carry document context. |
| `late_context_tokens` | int | `512` | Upper limit for sibling context in `late_window`. The effective budget also reserves model input tokens for the target chunk, labels, and document prefix. Set `0` to disable sibling context. |

`[embeddings.llama_cpp]` settings:

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `binary` | string or unset | `~/.llama-cpp/llama-server` or `PATH` | Path to `llama-server` executable. |
| `model_path` | path or unset | `None` | Local `.gguf` embedding model path (`-m`). |
| `hf_repo` | string or unset | `None` | Hugging Face GGUF repository (`-hf`, e.g., `"nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0"`). |
| `host` / `port` | string / int | `"127.0.0.1"` / `8087` | Local `llama-server` bind address. |
| `auto_start` | bool | `true` | Automatically spawn `llama-server` when unreachable. |
| `keep_alive` | bool | `false` | Leave an auto-started `llama-server` running after `embed` exits. |
| `ctx_size` / `batch_size` / `ubatch_size` | int | `4096` / `4096` / `2048` | Context and physical/logical batch limits (`ubatch_size` must cover `max_input_tokens` for non-causal models). |
| `pooling` / `gpu_layers` / `threads` | optional | `None` | Optional `--pooling`, `-ngl`, and `-t` flags. |
| `extra_args` | list of strings | `[]` | Extra CLI arguments forwarded to `llama-server`. |
| `startup_timeout_seconds` | float | `60.0` | Startup `/health` polling timeout. |

## `[qdrant]`

Controls the dedicated local Qdrant container (`qdrant/qdrant:v1.20.4`) and vector collection naming.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `url` | string | `"http://127.0.0.1:6335"` | Qdrant REST base URL (uses `6335` by default to avoid conflicting with `6333`). |
| `grpc_port` | int | `6336` | Host gRPC port bound by `session-rag qdrant up`. |
| `api_key_env` | string or unset | `None` | Env var for Qdrant `api-key` header. Required (with `QDRANT__SERVICE__API_KEY` on the server) before `qdrant up` will bind a non-loopback host; the managed container has no auth by default. |
| `collection_prefix` | string | `"session_rag"` | Prefix for auto-generated per-profile collection names (`<prefix>_<profile_fp>`). |
| `collection_name` | string or unset | `None` | Optional explicit collection name override. |
| `timeout_seconds` / `query_timeout_seconds` | float | `30.0` / `5.0` | Batch upsert timeout vs interactive query timeout. |
| `upsert_batch_size` | int | `64` | Points per Qdrant upsert/delete request. |
| `container_name` / `image` | string | `"session-rag-qdrant"` / `"qdrant/qdrant:v1.20.4"` | Docker container name and image. |
| `storage_dir` | path or unset | `<store_dir>/qdrant/storage` | Persistent host directory mounted to `/qdrant/storage`. |

## `[retriever]`

Controls built-in FTS5 + Qdrant Reciprocal Rank Fusion and optional external semantic retrievers. See [RAG Exports & Retrieval Integration](exports-and-rag.md) for the external stdin/stdout JSON contract.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | string | `"hybrid"` | Default search mode: `"hybrid"`, `"fts5"`, or `"vector"`. |
| `rrf_k` | float | `60.0` | Reciprocal Rank Fusion smoothing constant. |
| `fts_weight` / `vector_weight` | float | `1.0` / `1.0` | Relative weights applied to FTS5 vs vector ranks during RRF. |
| `vector_score_threshold` | float or unset | `None` | Optional minimum Qdrant cosine similarity score filter. |
| `candidate_multiplier` | int | `2` | Candidate pool multiplier (`max(limit * multiplier, 16)`) fetched per backend before fusion. |
| `deduplicate` | bool | `true` | Collapse hits with identical normalized text, keeping the highest-ranked copy. |
| `mmr_lambda` | float | `1.0` | Maximal Marginal Relevance tradeoff in `[0, 1]`; `1.0` is pure relevance, lower values diversify. |
| `graph_expansion` | bool | `false` | Expand seed hits via bounded activity-graph traversal, fused with RRF (chunk/passage levels; skipped for chronological orders). |
| `graph_max_hops` | int | `1` | Traversal depth (`1` or `2`). |
| `graph_max_seeds` | int | `10` | Seed hits mapped to graph owners. |
| `graph_max_neighbors` | int | `25` | Per-node neighbor cap (hub control). |
| `graph_max_nodes` | int | `200` | Total visited-node budget per search. |
| `graph_hop_decay` | float | `0.5` | Per-hop score decay in `[0, 1]`. |
| `graph_weight` | float | `0.5` | RRF leg weight for graph candidates. |
| `graph_relation_weights` | table | `{spawned_subagent = 1.0, produced_during = 0.8, on_branch = 0.3}` | Per-relation traversal weights (partial tables merge over defaults). |
| `graph_ranker` | string | `"bfs"` | Reached-owner scorer: `"bfs"` (breadth-first decay) or `"ppr"` (experimental Personalized PageRank over the seed subgraph). |
| `graph_ppr_damping` | float | `0.85` | PPR damping factor in `(0, 1)`; higher follows graph structure further from the seeds. |
| `external_command` | string or unset | `None` | Command invoked via `shlex.split` on each search. |
| `external_timeout_seconds` | int | `10` | Subprocess timeout in seconds for the external retriever. |

## `[rerank]`

Optional cross-encoder reranking refines relevance-ordered chunk and passage shortlists with at least two candidates. It is disabled by default. A setup or scoring failure preserves the original ranking. Reranked hits carry a `+rerank` source suffix and the cross-encoder score.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Turn reranking on. |
| `provider` | string | `"llama_cpp"` | `"llama_cpp"` (local `llama-server --reranking`) or `"cohere_compatible"` (`POST /rerank`). |
| `model` | string or unset | `None` | Model id sent to the endpoint (required for `cohere_compatible`). |
| `base_url` | string or unset | `None` | Endpoint override; defaults to `http://127.0.0.1:8080` (`llama_cpp`) or `https://api.cohere.com/v2` (`cohere_compatible`). |
| `api_key_env` / `api_key` | string or unset | `"COHERE_API_KEY"` / `None` | Credential resolution (env first); required for non-localhost endpoints. |
| `max_candidates` | int | `20` | Shortlist size sent to the reranker (top `limit` returned after reordering). |
| `max_input_tokens` | int | `512` | Per-passage truncation budget before scoring. |
| `timeout_seconds` | float | `15.0` | Per-request HTTP timeout. |
| `max_retries` | int | `1` | Retries on connection errors, timeouts, and 429/5xx responses, with `Retry-After` support. |

The `llama_cpp` provider expects a `llama-server` started with `--reranking` and a GGUF rerank model (e.g. `Qwen3-Reranker-0.6B`); note this is a different model — and usually a different port — than the `[embeddings.llama_cpp]` embedding server.

## `[enrichment]`

Optional contextual indexing keys (Contextual Retrieval): each fresh chunk gets a short LLM-generated situating description stored in `chunks.context_text` (with a `context_version` recipe fingerprint), indexed as its own FTS5 column (Contextual BM25) and prepended before embedding (Contextual Embeddings). Evidence text is never modified. Disabled by default; unchanged chunks reuse stored contexts across syncs, and generation failures leave chunks unenriched with a sync warning instead of failing. Enrichment runs on the `sync` path only — lifecycle hooks stay fast and backfill on the next sync.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Turn contextual enrichment on. |
| `model` | string or unset | `None` | Chat model id (required when enabled). |
| `base_url` | string or unset | `None` | OpenAI-compatible `/chat/completions` endpoint; defaults to `https://api.openai.com/v1` (a `llama-server` chat endpoint works too). |
| `api_key_env` / `api_key` | string or unset | `"OPENAI_API_KEY"` / `None` | Credential resolution (env first); required for non-localhost endpoints. |
| `max_context_tokens` | int | `150` | Token budget for the generated key (also sent as `max_tokens`). |
| `neighbor_chars` | int | `1500` | Previous/next chunk characters included as prompt context. |
| `timeout_seconds` | float | `30.0` | Per-request HTTP timeout. |
| `max_retries` | int | `1` | Retries on connection errors, timeouts, and 429/5xx responses, with `Retry-After` support. |

## `[claims]`

Optional historical claims index (Graphiti-style bi-temporal provenance): each chunk can have up to `max_claims_per_chunk` LLM-extracted claims (closed type vocabulary: proposal, decision, rejected_alternative, requirement, constraint, investigation, observation, finding, failure, attempted_fix, resolution) plus intra-chunk relations (challenges, contradicts, confirms, supersedes, implements, evaluates). Every claim stores its source session, turn range, speaker role, recorded timestamps, optional event timestamp, confidence, and extractor recipe version. Recording time and event time are stored separately. Relations capture reported evidence with confidence. Claim extraction is off by default and runs on explicit sync. Successful results are reused by content and recipe, including empty results. Failed attempts leave previous results for the same content available and are retried on later syncs.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Turn claim extraction on. |
| `model` | string or unset | `None` | Chat model id (required when enabled). |
| `base_url` | string or unset | `None` | OpenAI-compatible `/chat/completions` endpoint; defaults to `https://api.openai.com/v1`. |
| `api_key_env` / `api_key` | string or unset | `"OPENAI_API_KEY"` / `None` | Credential resolution (env first); required for non-localhost endpoints. |
| `max_claims_per_chunk` | int | `5` | Maximum claims extracted per chunk (part of the recipe fingerprint). |
| `max_tokens` | int | `600` | Token budget for the extraction response. |
| `timeout_seconds` | float | `30.0` | Per-request HTTP timeout. |
| `max_retries` | int | `1` | Retries on connection errors, timeouts, and 429/5xx responses, with `Retry-After` support. |

## `[entities]`

Optional LLM entity graph. The extractor identifies files, symbols, tools, and concepts in each chunk and reports relationships within that chunk (`defines`, `uses`, `depends_on`, `related_to`). Entity identity uses the type and normalized, case-sensitive name. Mentions contribute to graph expansion, and `search_entities` returns entities with descriptions, mention counts, and relationships. Extraction leaves chunk evidence as stored.

Entity extraction is off by default and runs on explicit sync. Unchanged chunks reuse successful results, including empty results. Missing or outdated results are eligible for extraction on the next sync even when their source files are unchanged. A failed attempt leaves prior results for the same content available for retrieval and is eligible for retry.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Turn entity extraction on. |
| `model` | string or unset | `None` | Chat model id (required when enabled). |
| `base_url` | string or unset | `None` | OpenAI-compatible `/chat/completions` endpoint; defaults to `https://api.openai.com/v1`. |
| `api_key_env` / `api_key` | string or unset | `"OPENAI_API_KEY"` / `None` | Credential resolution (env first); required for non-localhost endpoints. |
| `max_entities_per_chunk` | int | `8` | Maximum entities extracted per chunk (part of the recipe fingerprint). |
| `max_relations_per_chunk` | int | `10` | Maximum intra-chunk relationships extracted per chunk (part of the recipe fingerprint). |
| `max_tokens` | int | `800` | Token budget for the extraction response. |
| `timeout_seconds` | float | `30.0` | Per-request HTTP timeout. |
| `max_retries` | int | `1` | Retries on connection errors, timeouts, and 429/5xx responses, with `Retry-After` support. |

## `[projects.<slug>]` (Explicit Project Mappings)

Explicit mappings always take precedence over automatic Git/path resolution. Use them to unify non-Git directories, renamed repos, or extra paths under a single slug:

```toml
[projects.prosepal-monorepo]
root = "/home/ashlynn/projects/ProsePal/monorepo"
name = "ProsePal Monorepo"
aliases = ["/home/ashlynn/ChatGPT/Lorebinders"]
globs = ["/tmp/prosepal-*"]
```

| Field | Required | Description |
| --- | --- | --- |
| `root` | Yes | Canonical root path for the project. Paths equal to or beneath `root` resolve to `<slug>`. |
| `name` | No | Human-readable display name (defaults to `Path(root).name` or `<slug>`). |
| `aliases` | No | Additional directory prefixes mapped to `<slug>` (recorded as `worktree` when distinct from `root`). |
| `globs` | No | `fnmatch` glob patterns matched against normalized workspace paths. |
