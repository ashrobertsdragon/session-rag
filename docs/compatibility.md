# Compatibility Matrix

What session-rag runs on, what it reads, and what is optional.

## Platforms

| Platform | Status | Notes |
|---|---|---|
| Linux | Supported | CI-tested on Ubuntu; fast `/proc`-based process identity for `llama-server` management |
| macOS | Not tested or guaranteed | The implementation may work, but macOS compatibility is not part of the supported platform contract |
| Windows | Not supported | The store and embed locks use POSIX `fcntl.flock`, imported unconditionally; no Windows port exists |
| Python | `>= 3.12` required | CI tests released Python versions 3.12 through 3.15 on Linux |

Install methods: run from a checkout with `uv run session-rag …` (development),
or install the wheel with `uv tool install session-rag`, `pipx install
session-rag`, or `pip install session-rag` and use the `session-rag` command
directly (generate matching snippets with
`session-rag init-integration --mode installed`).

## Harness sources

All four harnesses are enabled by default and can be toggled in
`[harnesses]` (`codex`, `antigravity`, `muse`, `claude`). Missing roots are
skipped silently, so a fresh machine with no agent history syncs to an empty
store without errors. Multi-profile setups are supported via
`<harness>_roots` maps (Claude profiles under `~/.profiles/*/.claude` are
auto-discovered).

| Harness | Default root | Collected |
|---|---|---|
| Codex | `~/.codex` | `sessions/**/*.jsonl`, compressed `archived_sessions/**/*.jsonl.zst`, `memories/**/*.md` |
| Antigravity CLI | `~/.gemini/antigravity-cli` | `brain/<id>/.system_generated/logs/transcript.jsonl`, `brain/<id>/*.md` artifacts, WAL-safe snapshot of `conversation_summaries.db`, `conversations_fts` fallback |
| Muse Code | `~/.local/share/muse` | `sessions/**/session.jsonl`, nested `subagent/*/session.jsonl` |
| Claude Code | `~/.claude` (+ auto-discovered `~/.profiles/*/.claude`) | `projects/<encoded>/*.jsonl`, `*/subagents/*.jsonl`, `memory/**/*.md` |

Lifecycle-hook payloads accept each harness's native field names, including
Antigravity's camelCase `workspacePaths` / `transcriptPath`.

## Optional dependencies

| Dependency | Needed for | Default when absent |
|---|---|---|
| Docker | Managed Qdrant container (`qdrant up`, `embed`, vector/hybrid search) | FTS5-only search; `qdrant up` errors clearly |
| `llama-server` (llama.cpp) | Local embeddings + local reranking | OpenAI-compatible API providers, or FTS5-only |
| `agf` binary | Git branch/worktree/summary enrichment during sync | Sync proceeds without enrichment |
| API keys (`OPENAI_API_KEY`, `COHERE_API_KEY`, …) | Remote embedding/rerank/LLM features | Those features stay disabled |

The pinned Qdrant image is `qdrant/qdrant:v1.20.4` (see `DEFAULT_QDRANT_IMAGE`
in `config.py` and `docker-compose.yml`). Overrides via `qdrant.image` are
allowed but untested against other versions.
