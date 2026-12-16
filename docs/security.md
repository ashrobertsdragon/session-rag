# Security: Redaction, Local Posture & External Transmission

session-rag copies your agent transcripts into a local store. This page states
what is redacted, what is not, where bytes can leave the machine, and how the
local services are locked down.

## What redaction covers

Redaction runs during `sync` / `ingest-hook`, before records are written to
`catalog.sqlite`, so every downstream consumer (FTS5 index, JSONL/Parquet
exports, `changes` feed, `project-fs` snapshots, Qdrant vectors, MCP responses,
and LLM enrichment/claims/entities) sees only redacted text. The original
harness transcripts on disk are never modified.

Redacted fields: session titles, `agf` summaries, turn text, turn thinking,
tool-call targets and output previews, artifact titles, summaries, and content.
Per-turn and per-session hit counts are kept in `redaction_count` columns.

Built-in rules (`[REDACTED:<RULE>]`):

- `PEM_PRIVATE_KEY`, `ANTHROPIC_KEY`, `OPENAI_KEY`, `GITHUB_TOKEN`,
  `AWS_ACCESS_KEY`, `GCP_API_KEY`, `SLACK_TOKEN`, `HUGGINGFACE_TOKEN`,
  `STRIPE_KEY`, `JWT`, `AUTH_HEADER` (Bearer/Basic values only),
  `DB_URI_CREDENTIALS` (password part of postgres/mysql/mongo/redis/amqp URIs).
- `JSON_SECRET`: values of JSON keys named `token`, `secret`, `password`,
  `passwd`, `pwd`, or ending in `api_key`, `secret_key`, `access/auth/refresh/
  id/session/user/csrf_token`, `private_key`, `client_secret` (case-insensitive,
  `_`/`-` separators). String and numeric values are replaced.
- `ENV_SECRET`: values (12+ chars) assigned to `*_API_KEY`, `*_SECRET_KEY`,
  `*_ACCESS_TOKEN`, `*_AUTH_TOKEN`, `*_PRIVATE_KEY`, `*_CLIENT_SECRET`,
  `*_PASSWORD` in `KEY=value` / `KEY: value` text.

Add your own patterns with `redaction.extra_patterns` (applied as
`[REDACTED:CUSTOM]`). Source files whose names look like credential stores
(`auth.json`, `credentials.json`, `.env`, `*.pem`, `*.key`, `*secret*`, …) are
never opened at all, including through symlinks, and hook transcripts must
resolve inside a configured harness root.

## Redaction limitations

- Pattern-based only. Novel or vendor-specific secret formats that match no
  rule pass through untouched. If you use one, add an `extra_patterns` entry.
- No PII detection. Emails, IPs, hostnames, file paths, and person names are
  preserved by design so history stays searchable.
- Fragmented secrets (split across lines, chunked, or bare base64 blobs with
  no key/token marker) are not reassembled or detected.
- JSON coverage needs the known key aliases above; a differently named key
  (e.g. `"session_token"` is covered, `"sessionKey"` and `"login_ticket"`
  are not) passes through.
- `ENV_SECRET` needs a 12+ character value; short PINs in env-style text
  are left alone.
- Rules apply at ingest time. Secrets synced before a rule (or custom pattern)
  existed stay stored until the source is re-parsed: run
  `session-rag sync --full` (or `purge` + `sync`) after adding patterns.
- Redaction never touches the source transcripts. Anyone with access to
  `~/.codex`, `~/.claude`, etc. still sees the originals.

Treat the store as sensitive anyway: it holds your full agent history with
only the above patterns removed.

## External data transmission

By default everything stays on the machine (SQLite + local Docker Qdrant +
local `llama-server`). Each row below names the feature flag that sends data
off-host and what is sent:

| Feature | Destination | Data sent | Default |
|---|---|---|---|
| `embeddings.provider = "openai_compatible"` | `embeddings.base_url` + `/embeddings` | redacted chunk text (batched) | off (`llama_cpp`) |
| `rerank.provider = "cohere_compatible"` | `rerank.base_url` | query + candidate chunk texts | off |
| `enrichment.enabled` | `enrichment.base_url` `/chat/completions` | redacted chunk text + neighbors | off |
| `claims.enabled` | `claims.base_url` `/chat/completions` | redacted chunk text | off |
| `entities.enabled` | `entities.base_url` `/chat/completions` | redacted chunk text | off |
| `retriever.external_command` | local subprocess stdin | `{project_slug, query, limit, filters}` | off |
| `hooks.post_sync_command` | local subprocess | metadata placeholders only (`project_slug`, `project_dir`, `export_dir`, `changed_chunks`) — never transcript text | off |
| MCP server | the connected agent over stdio | redacted excerpts the agent asked for | on (local pipe) |
| Docker image pull | Docker Hub | no user data (image layers only) | on `qdrant up` |

Notes:

- LLM features authenticate via `api_key` (inline, discouraged) or `api_key_env`.
  Prefer the env form so keys never land in `config.toml`.
- Qdrant stores embedding vectors plus a metadata payload (`chunk_id`,
  `project_slug`, harness/profile, title, branch, timestamps, hashes) — full
  chunk text stays in `catalog.sqlite`. Vectors are computed from redacted text.
- The managed Qdrant container sets `QDRANT__TELEMETRY_DISABLED=true`.
- MCP responses leave session-rag over a local stdio pipe, but the receiving
  agent may itself be cloud-hosted: excerpts you query can reach that agent's
  provider. That hop is outside session-rag's control.

## Local exposure posture

- Store files use owner-only permissions (`0700` directories, `0600` files).
- The managed Qdrant container publishes only on the configured bind host, and
  `qdrant up` refuses a non-loopback bind without an API key
  (`qdrant.api_key_env` + `QDRANT__SERVICE__API_KEY` on the server). Keep
  `qdrant.url` on `127.0.0.1` unless you have set this up. `docker-compose.yml`
  binds `127.0.0.1` for both ports.
- The MCP server speaks stdio with no network listener and no auth; anything
  that can spawn the configured command and read its pipes can query the store.
  Only register it in harness configs you trust.
- `llama-server` (embeddings) binds `127.0.0.1:8087` by default.
