# session-rag

Project-first AI agent session collector, per-project SQLite/FTS5 catalog, read-only MCP server, and embedding-ready JSONL/Parquet exporter.

See [config.example.toml](config.example.toml) for configuration options, or run:

```bash
uv run session-rag --help
uv run session-rag validate-config
uv run session-rag sync --export jsonl,parquet
uv run session-rag init-integration --target all
```
