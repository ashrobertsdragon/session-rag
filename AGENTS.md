# Repository Guidelines

- Start with the [README quick start](README.md#quick-start--5-minutes) and [development checks](README.md#development).

## Verification Commands

- Targeted retrieval/MCP tests: `uv run pytest tests/test_retrieval_and_mcp.py`
- Full test suite: `uv run pytest`
- Source checks (run in order): `uv run ruff format`, `uv run ruff check --fix`, `uv run pyrefly check`

## Where to Make Changes

- Under `src/session_rag/`, change `parsers/` for harness formats, `pipeline.py` for ingestion, and `store.py` for catalog persistence.
- Change shared search behavior in `retriever.py` so the CLI and MCP entry points stay aligned. Keep retrieval and projection catalog connections read-only (`read_only=True`).
- Add feature tests in `tests/` and retrieval benchmarks in `src/session_rag/eval_sets/`.

## Test Fixtures & Boundaries

- Reuse `synthetic_env` from `tests/conftest.py` for multi-harness data and temporary catalogs.
- Follow the fake embedding/Qdrant patterns in `tests/test_embeddings_and_qdrant.py` (`_DeterministicEmbedder`, `_InMemoryQdrantTransport`) or `tests/test_retrieval_and_mcp.py` (`_StubEmbedder`, `_StubStore`) for deterministic tests.
- Never put real transcripts or credentials in fixtures.

## Docs, Commits & Pull Requests

- Update the relevant reference under `docs/` when CLI flags, MCP tools, configuration keys, or export schemas change.
- Use conventional commit messages.
- In pull requests, explain the behavior change and report the checks run.
