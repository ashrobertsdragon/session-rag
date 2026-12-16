# session-rag

**session-rag** is a project-first AI agent session collector, per-project SQLite/FTS5 catalog, read-only stdio MCP server, and embedding-ready JSONL/Parquet exporter.

It unifies coding-agent history across multiple harnesses into isolated per-project stores so agents and RAG pipelines can search transcripts, subagents, plans, walkthroughs, and memories across tools, subdirectories, and Git worktrees.

## Features

- **Project-first unification**: Resolves subdirectories, `file://` URIs, Git worktrees (`.git` files / `/.worktrees/<name>`), and explicit config aliases into a single canonical project slug (e.g., `prosepal-monorepo` or `rag`).
- **Four-harness multi-profile collection**:
  - **Codex** (`~/.codex`): active `sessions/**/*.jsonl`, compressed `archived_sessions/**/*.jsonl.zst`, and `memories/**/*.md`.
  - **Antigravity CLI** (`~/.gemini/antigravity-cli`): `brain/<id>/.system_generated/logs/transcript.jsonl`, `brain/<id>/*.md` artifacts, WAL-safe snapshot of `conversation_summaries.db`, and `conversations_fts` fallback.
  - **Muse Code** (`~/.local/share/muse`): `sessions/**/session.jsonl` and nested `subagent/*/session.jsonl`.
  - **Claude Code** (`~/.claude`): `projects/<encoded>/*.jsonl`, `*/subagents/*.jsonl`, and `memory/**/*.md`.
- **Incremental & lock-safe**: Skips unchanged files by `(mtime_ns, size_bytes)` and `sha256` in `registry.sqlite`, and serializes per-project catalog writes with exclusive advisory `flock` (`.sync.lock`) and SQLite `BEGIN IMMEDIATE` WAL transactions.
- **Secret redaction & sensitive-file denylist**: Checks source filenames and resolved targets before ingestion. Built-in and custom rules redact credentials, including passwords and tokens in JSON, before persistence and export.
- **Turn- and heading-aware chunking**: Formats sessions and Markdown artifacts into ~1500–2000-token chunks (`cl100k_base` via `tiktoken`, with overlap and offline fallback) and tracks exact chunk deltas in `chunk_changelog`.
- **Built-in FTS5 + Qdrant hybrid vector retrieval**: Searches locally via SQLite FTS5 BM25, built-in Qdrant semantic vector search (with local `llama.cpp` or OpenAI-compatible API embeddings), or an optional external semantic retriever via weighted Reciprocal Rank Fusion (RRF), with multi-level retrieval (`chunk`, `session`, `passage`, `topic`), composable view filters, temporal ordering, dedup/MMR diversity, optional cross-encoder reranking, and bounded activity-graph expansion (BFS or experimental PPR).
- **Managed Qdrant & incremental embedding sync**: Dedicated `qdrant/qdrant:v1.20.4` Docker container (`127.0.0.1:6335`), multitenant per-profile collections (`project_slug` tenant index), and watermarked `chunk_changelog` delta syncing via `session-rag embed` (with optional contextual enrichment, experimental `late_window` embedding, and opt-in claims/entity extraction).
- **Read-only MCP server & filesystem projection**: Exposes 9 read-only tools and 6 `session-rag://` resource templates over stdio (`mcp` library) with token-budgeted presentation, optional cooldown-gated on-read auto-refresh, and explicit untrusted-data framing, plus `project-fs` read-only Markdown/JSON snapshots and `eval` retrieval baselines.
- **Embedding-ready exports**: Writes atomic `chunks.jsonl`, zstd-compressed `chunks.parquet`, `manifest.json`, and an incremental `changes` JSONL changelog feed.

## Requirements

- Python `>=3.12`
- [`uv`](https://docs.astral.sh/uv/) (recommended for running and managing the environment)
- Optional: an installed `agf` for branch, worktree, and summary metadata enrichment during sync. Set `agf.binary` explicitly to use a checkout-local executable.
- Optional (for semantic vector search): Docker (`qdrant/qdrant:v1.20.4`) plus either local `llama.cpp` (`llama-server`) or an OpenAI-compatible `/v1/embeddings` API key

## Install

From a checkout (development):

```bash
uv run session-rag --version
```

Or install the wheel so `session-rag` is on `PATH` (then drop the `uv run`
prefix from every command below):

```bash
uv tool install session-rag
# or: pipx install session-rag
# or: pip install session-rag
```

## Quick Start (< 5 Minutes)

1. **Validate environment discovery and XDG paths**:

   ```bash
   uv run session-rag validate-config
   ```

2. **Sync all discovered harness sessions and export JSONL + Parquet**:

   ```bash
   uv run session-rag sync --export jsonl,parquet
   ```

   Or scope the first sync to a single repository:

   ```bash
   uv run session-rag sync --project /path/to/your/repo --export jsonl,parquet
   ```

3. **Inspect indexed projects and search the current directory's history**:

   ```bash
   uv run session-rag projects
   uv run session-rag timeline --project .
   uv run session-rag query "authentication middleware" --project .
   ```

4. **Optional: Enable Qdrant semantic embeddings + hybrid RRF search**:

   ```bash
   uv run session-rag qdrant up
   uv run session-rag embed --project .
   uv run session-rag embed-status --project .
   ```

   Then set `[embeddings] enabled = true` in `~/.config/session-rag/config.toml`
   so hybrid search actually reads the vectors (`embed` prints a reminder).

5. **Connect an AI agent via MCP and lifecycle hooks**:

   ```bash
   uv run session-rag init-integration --target all
   # installed package: session-rag init-integration --target all --mode installed
   ```

   Paste the printed snippets into your harness configuration (`~/.claude/settings.json`, `~/.codex/config.toml` & `~/.codex/hooks.json`, `~/.gemini/config/mcp_config.json` & `~/.gemini/config/hooks.json`, `~/.config/muse/settings.json`) and optionally add the `AGENTS.md` / `CLAUDE.md` snippet.

## Store Layout

By default, state lives under `$XDG_DATA_HOME/session-rag` (falling back to `~/.local/share/session-rag`), with owner-only permissions (`0700` directories, `0600` files):

```text
~/.local/share/session-rag/
├── registry.sqlite                 # Global project registry, path aliases, source watermarks
└── projects/
    └── <project_slug>/
        ├── .sync.lock              # Exclusive advisory flock for concurrent hooks/syncs
        ├── catalog.sqlite          # Normalized sessions, turns, artifacts, chunks, FTS5 indexes, summaries, passages, graph, topics, claims, entities, extraction_state, chunk_changelog
        ├── project.json            # Human-readable project manifest & stats
        └── exports/
            ├── chunks.jsonl        # Atomic JSONL chunk export
            ├── chunks.parquet      # Atomic Zstd-compressed PyArrow Parquet export
            └── manifest.json       # Export metadata, SHA-256 digests, changelog watermark
```

## Documentation

- [Architecture & Data Flow](docs/architecture.md) — System design, project identity resolution, SQLite schemas, chunking, redaction, and concurrency model.
- [Configuration Guide](docs/configuration.md) — `config.toml` reference, multi-profile harness roots, `agf` enrichment, filtering, redaction, and project mappings.
- [CLI & MCP Reference](docs/cli-and-mcp.md) — Every CLI subcommand/flag and all 9 read-only MCP tools and 6 resource templates with parameters and response structure.
- [RAG Exports & Retrieval Integration](docs/exports-and-rag.md) — `chunks.jsonl` / `chunks.parquet` schema, incremental `changes` feed, `post_sync_command`, and external vector retriever (RRF) protocol.
- [Security](docs/security.md) — Redaction coverage and limitations, external data transmission, and local exposure posture.
- [Compatibility Matrix](docs/compatibility.md) — Supported platforms, harness sources, and optional dependencies.
- [Troubleshooting & Uninstall](docs/troubleshooting.md) — Common failures, purge-and-rebuild recovery, and complete removal.

See [config.example.toml](config.example.toml) for a commented configuration template.

## Development

Run the test suite and linter with `uv`:

```bash
uv run pytest
uv run ruff check src tests
```

## License

MIT — see [LICENSE](LICENSE).
