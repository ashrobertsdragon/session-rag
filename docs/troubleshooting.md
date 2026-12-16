# Troubleshooting & Uninstall

## Troubleshooting

### Qdrant won't start

```bash
session-rag qdrant status
session-rag qdrant logs --tail 50
```

- `` `docker` executable not found on PATH `` — install Docker. Without it,
  vector search is unavailable but everything else (sync, FTS5 search, MCP,
  exports) works.
- `did not become ready … within 30s` — Docker may be slow pulling
  `qdrant/qdrant:v1.20.4` on first run; check `qdrant logs` and retry.
  A port conflict on `6335`/`6336` also causes this: point `qdrant.url` and
  `qdrant.grpc_port` at free ports.
- `Refusing to publish Qdrant on non-loopback host …` — the bind host from
  `qdrant.url` is not loopback and no API key is configured. Either use a
  loopback URL (`http://127.0.0.1:6335`) or set `qdrant.api_key_env` with a
  matching `QDRANT__SERVICE__API_KEY` on the server.

### `embed` fails

- `llama-server` missing / no model — install llama.cpp and set
  `[embeddings.llama_cpp] model_path` (or `hf_repo`), or switch to
  `provider = "openai_compatible"` with `base_url` + `api_key_env`.
- Qdrant connection errors — run `session-rag qdrant up` first.
- `embed` reports upserts but search results don't change — hybrid search only
  uses vectors when `[embeddings] enabled = true`. `embed` prints a `NOTE`
  with the exact step when it writes vectors while disabled.

### MCP server doesn't show up in the agent

1. Confirm the store is healthy: `session-rag projects` should list projects.
2. Check the snippet landed in the right file (paths are printed by
   `init-integration`): `~/.claude/settings.json`,
   `~/.codex/config.toml`, `~/.gemini/config/mcp_config.json`,
   `~/.config/muse/settings.json` (plus `~/.profiles/*/` variants).
3. `uv`-mode snippets pin `--directory <repo>`: the checkout must still exist
   at that path. For installs, regenerate with `--mode installed`.
4. Restart the agent / reload its config; most harnesses only read MCP
   servers at startup.

### Lifecycle hook doesn't ingest

Test it in the foreground so errors are visible (detached hook children log
nowhere by design):

```bash
echo '{"cwd": "/path/to/repo"}' | session-rag ingest-hook --harness claude --foreground
```

Then check the hook registration (`~/.claude/settings.json` hooks,
`~/.codex/hooks.json`, `~/.gemini/config/hooks.json`, Muse stop hook) for
JSON syntax and the right `--harness` value. Note the MCP server also
auto-refreshes stale projects on read (`mcp.auto_refresh`), so search stays
fresh even without hooks.

### Sync seems stuck or slow

Concurrent syncs and hooks serialize on a per-project `.sync.lock` (`flock`)
plus a 30s SQLite busy timeout. Check for another running `sync`,
`ingest-hook`, or `embed` on the same project. Locks are kernel-held and
release automatically if a process dies — never delete `.sync.lock` to
"fix" this; wait or stop the other process.

### `Catalog schema vX is newer than this session-rag supports`

The store was written by a newer release. Upgrade session-rag (or the
checkout) instead of opening it with the old binary, which would mislabel
the schema.

### Redaction missed a secret

Add a regex to `redaction.extra_patterns`, then re-parse sources so the new
rule applies to already-stored content:

```bash
session-rag sync --project <slug> --full
```

See [Security](security.md) for what redaction can and cannot catch.

### Permission errors

The store is owner-only (`0700`/`0600`). If you ever ran commands under a
different user (e.g. `sudo`), fix ownership back (`chown -R`) rather than
loosening modes.

### Last resort: rebuild a project from scratch

```bash
session-rag purge --project <slug> --include-vectors --yes
session-rag sync --project <slug> --export jsonl,parquet
session-rag embed --project <slug> --rebuild   # only if you use vectors
```

Purge deletes the catalog, exports, registry rows, and (with
`--include-vectors`) Qdrant points; the next sync re-reads every source.
Use `purge --all` to reset the whole store.

### Unexpected tracebacks

Re-run with `-v` for debug logging and report the issue with the output of
`session-rag --version` plus the command and traceback.

## Uninstall

Run these in order (note your paths with `validate-config` *before*
removing the package):

```bash
# 1. Stop managed services (keeps data until step 3)
session-rag embed-server stop
session-rag qdrant down

# 2. Remove the package (whichever method installed it)
uv tool uninstall session-rag
# or: pipx uninstall session-rag
# or: pip uninstall session-rag

# 3. Delete the store (catalogs, registry, exports, Qdrant storage)
rm -rf ~/.local/share/session-rag
# if qdrant.storage_dir or store_dir was customized, remove those too

# 4. Delete the config file
rm -f ~/.config/session-rag/config.toml
```

Then remove the integration snippets from each harness you wired up:

| Harness | Files to edit |
|---|---|
| Claude Code | `~/.claude/settings.json` (`mcpServers` + `hooks`), same under `~/.profiles/*/.claude/` |
| Codex | `~/.codex/config.toml` (`[mcp_servers.session-rag]`), `~/.codex/hooks.json` |
| Antigravity | `~/.gemini/config/mcp_config.json`, `~/.gemini/config/hooks.json` |
| Muse Code | `~/.config/muse/settings.json` |
| Any | `AGENTS.md` / `CLAUDE.md` project-memory snippet, if added |

Verify removal:

```bash
command -v session-rag          # should print nothing
ls ~/.local/share/session-rag   # should not exist
docker ps -a | grep qdrant      # should not list session-rag-qdrant
```
