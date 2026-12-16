"""Load configuration with XDG defaults and multi-profile discovery."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_EMBEDDING_PROVIDERS = ("llama_cpp", "openai_compatible")
VALID_RERANK_PROVIDERS = ("llama_cpp", "cohere_compatible")
VALID_RETRIEVER_MODES = ("hybrid", "fts5", "vector")
VALID_HARNESSES = ("codex", "antigravity", "muse", "claude")
VALID_RECORD_KINDS = (
    "transcript",
    "subagent_transcript",
    "fts_fallback",
    "artifact",
    "memory",
)
VALID_ARTIFACT_KINDS = ("artifact", "memory")


DEFAULT_QDRANT_IMAGE = "qdrant/qdrant:v1.20.4"


def default_store_dir() -> Path:
    """Return the default session-rag data directory."""
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "session-rag"


def default_config_path() -> Path:
    """Return the default session-rag config file path."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "session-rag" / "config.toml"


def _expand_path(raw: str | Path) -> Path:
    return Path(os.path.expanduser(str(raw)))


def discover_claude_roots() -> dict[str, Path]:
    """Auto-discover ~/.claude and ~/.profiles/*/.claude profiles."""
    roots: dict[str, Path] = {}
    default_dir = Path.home() / ".claude"
    if default_dir.is_dir():
        roots["default"] = default_dir
    profiles_dir = Path.home() / ".profiles"
    if profiles_dir.is_dir():
        for entry in sorted(profiles_dir.iterdir()):
            candidate = entry / ".claude"
            if candidate.is_dir():
                roots[entry.name] = candidate
    return roots


def resolve_default_agf_binary() -> str | None:
    """Find an installed agf on absolute PATH entries outside the checkout."""
    cwd = Path.cwd()
    checkout = next(
        (p for p in (cwd, *cwd.parents) if (p / ".git").exists()), None
    )
    for entry in os.get_exec_path():
        directory = Path(entry)
        if not directory.is_absolute():
            continue
        search_dir = directory.resolve()
        if search_dir == cwd or (
            checkout is not None and search_dir.is_relative_to(checkout)
        ):
            continue
        executable = shutil.which("agf", path=entry)
        if executable is None:
            continue
        candidate = Path(executable).resolve()
        if candidate.parent == cwd or (
            checkout is not None and candidate.is_relative_to(checkout)
        ):
            continue
        return executable
    return None


def resolve_default_llama_server_binary() -> str | None:
    """Prefer ~/.llama-cpp/llama-server, else llama-server on PATH."""
    local_bin = Path.home() / ".llama-cpp" / "llama-server"
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    return shutil.which("llama-server")


@dataclass(slots=True)
class ProjectMappingConfig:
    """Project slug-to-root mapping with aliases and globs."""

    slug: str
    root: str
    name: str | None = None
    aliases: list[str] = field(default_factory=list)
    globs: list[str] = field(default_factory=list)


@dataclass(slots=True)
class HarnessConfig:
    """Harness enablement flags and per-profile source roots."""

    codex: bool = True
    antigravity: bool = True
    muse: bool = True
    claude: bool = True
    codex_roots: dict[str, Path] = field(
        default_factory=lambda: {"default": Path.home() / ".codex"}
    )
    antigravity_roots: dict[str, Path] = field(
        default_factory=lambda: {
            "default": Path.home() / ".gemini" / "antigravity-cli"
        }
    )
    muse_roots: dict[str, Path] = field(
        default_factory=lambda: {
            "default": Path.home() / ".local" / "share" / "muse"
        }
    )
    claude_roots: dict[str, Path] = field(default_factory=discover_claude_roots)

    def enabled_harnesses(self) -> set[str]:
        """Return the set of enabled harness names."""
        enabled: set[str] = set()
        if self.codex:
            enabled.add("codex")
        if self.antigravity:
            enabled.add("antigravity")
        if self.muse:
            enabled.add("muse")
        if self.claude:
            enabled.add("claude")
        return enabled


@dataclass(slots=True)
class CollectionConfig:
    """Toggles for which session materials to collect."""

    include_subagents: bool = True
    include_artifacts: bool = True
    include_memories: bool = True
    include_codex_archives: bool = True
    include_antigravity_fts_fallback: bool = True
    exclude_empty_sessions: bool = True


@dataclass(slots=True)
class AgfConfig:
    """Settings for the external agf summarization binary."""

    enabled: bool = True
    binary: str | None = field(default_factory=resolve_default_agf_binary)
    timeout_seconds: int = 30


@dataclass(slots=True)
class ContentConfig:
    """Toggles and budgets for turn content extraction."""

    include_thinking: bool = True
    include_tool_summaries: bool = True
    max_tool_arg_chars: int = 200
    max_tool_output_chars: int = 300
    max_thinking_chars: int = 4000


@dataclass(slots=True)
class ChunkingConfig:
    """Token budgets for chunking normalized turns."""

    target_tokens: int = 1800
    max_tokens: int = 2000
    min_tokens: int = 200
    overlap_tokens: int = 150
    passage_tokens: int = 200

    def fingerprint(self, content: ContentConfig) -> str:
        """Build a fingerprint of chunking and content settings."""
        payload = {
            "target_tokens": self.target_tokens,
            "max_tokens": self.max_tokens,
            "min_tokens": self.min_tokens,
            "overlap_tokens": self.overlap_tokens,
            "passage_tokens": self.passage_tokens,
            "include_thinking": content.include_thinking,
            "include_tool_summaries": content.include_tool_summaries,
            "max_tool_arg_chars": content.max_tool_arg_chars,
            "max_tool_output_chars": content.max_tool_output_chars,
            "max_thinking_chars": content.max_thinking_chars,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:16]


@dataclass(slots=True)
class FilterConfig:
    """Project include and exclude filters."""

    include_projects: list[str] = field(default_factory=list)
    exclude_projects: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RedactionConfig:
    """Secret redaction toggle and extra patterns."""

    enabled: bool = True
    extra_patterns: list[str] = field(default_factory=list)


@dataclass(slots=True)
class McpConfig:
    """MCP server refresh behavior settings."""

    auto_refresh: bool = True
    refresh_cooldown_seconds: int = 60


@dataclass(slots=True)
class HooksConfig:
    """Post-sync hook command settings."""

    post_sync_command: str | None = None


@dataclass(slots=True)
class LlamaCppConfig:
    """Settings for launching and connecting to llama-server."""

    binary: str | None = field(
        default_factory=resolve_default_llama_server_binary
    )
    model_path: Path | None = None
    hf_repo: str | None = None
    host: str = "127.0.0.1"
    port: int = 8087
    auto_start: bool = True
    keep_alive: bool = False
    ctx_size: int = 4096
    batch_size: int = 4096
    ubatch_size: int = 2048
    pooling: str | None = None
    gpu_layers: int | None = None
    threads: int | None = None
    extra_args: list[str] = field(default_factory=list)
    startup_timeout_seconds: float = 60.0


@dataclass(slots=True)
class EmbeddingsConfig:
    """Embedding provider and batching settings."""

    enabled: bool = False
    provider: str = "llama_cpp"
    auto_embed_on_sync: bool = False
    model: str = "nomic-embed-text-v1.5"
    dimensions: int | None = None
    base_url: str | None = None
    api_key_env: str | None = "OPENAI_API_KEY"
    api_key: str | None = None
    batch_size: int = 32
    max_input_tokens: int = 2048
    chunking_strategy: str = "per_chunk"
    late_context_tokens: int = 512
    query_prefix: str = ""
    document_prefix: str = ""
    normalize: bool = True
    timeout_seconds: float = 60.0
    query_timeout_seconds: float = 5.0
    max_retries: int = 3
    llama_cpp: LlamaCppConfig = field(default_factory=LlamaCppConfig)

    def effective_base_url(self) -> str:
        """Return the effective embedding API base URL."""
        if self.base_url:
            return self.base_url.rstrip("/")
        if self.provider == "llama_cpp":
            return f"http://{self.llama_cpp.host}:{self.llama_cpp.port}/v1"
        return "https://api.openai.com/v1"

    def resolve_api_key(self) -> str | None:
        """Return the embedding API key from env or config."""
        if self.api_key_env:
            env_val = os.environ.get(self.api_key_env, "").strip()
            if env_val:
                return env_val
        if self.api_key:
            stripped = self.api_key.strip()
            if stripped:
                return stripped
        return None

    def profile_fingerprint(self) -> str:
        """Build a fingerprint of the embedding profile."""
        llama_model: str | None = None
        if self.provider == "llama_cpp":
            if self.llama_cpp.hf_repo:
                llama_model = self.llama_cpp.hf_repo
            elif self.llama_cpp.model_path is not None:
                llama_model = self.llama_cpp.model_path.name
        payload = {
            "provider": self.provider,
            "model": self.model,
            "dimensions": self.dimensions,
            "query_prefix": self.query_prefix,
            "document_prefix": self.document_prefix,
            "normalize": self.normalize,
            "llama_model": llama_model,
        }
        if self.chunking_strategy != "per_chunk":
            payload["chunking_strategy"] = self.chunking_strategy
            payload["late_context_tokens"] = self.late_context_tokens
            payload["late_window_version"] = 2
            payload["max_input_tokens"] = self.max_input_tokens
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:12]


@dataclass(slots=True)
class QdrantConfig:
    """Qdrant connection and collection settings."""

    url: str = "http://127.0.0.1:6335"
    grpc_port: int = 6336
    api_key_env: str | None = None
    collection_prefix: str = "session_rag"
    collection_name: str | None = None
    timeout_seconds: float = 30.0
    query_timeout_seconds: float = 5.0
    upsert_batch_size: int = 64
    container_name: str = "session-rag-qdrant"
    image: str = DEFAULT_QDRANT_IMAGE
    storage_dir: Path | None = None

    def resolve_api_key(self) -> str | None:
        """Return the Qdrant API key from the environment."""
        if not self.api_key_env:
            return None
        val = os.environ.get(self.api_key_env, "").strip()
        return val or None


@dataclass(slots=True)
class RetrieverConfig:
    """Retrieval, fusion, and graph expansion settings."""

    external_command: str | None = None
    external_timeout_seconds: int = 10
    mode: str = "hybrid"
    rrf_k: float = 60.0
    fts_weight: float = 1.0
    vector_weight: float = 1.0
    vector_score_threshold: float | None = None
    candidate_multiplier: int = 2
    deduplicate: bool = True
    mmr_lambda: float = 1.0
    graph_expansion: bool = False
    graph_max_hops: int = 1
    graph_max_seeds: int = 10
    graph_max_neighbors: int = 25
    graph_max_nodes: int = 200
    graph_hop_decay: float = 0.5
    graph_weight: float = 0.5
    graph_ranker: str = "bfs"
    graph_ppr_damping: float = 0.85
    graph_relation_weights: dict[str, float] = field(
        default_factory=lambda: {
            "spawned_subagent": 1.0,
            "produced_during": 0.8,
            "on_branch": 0.3,
        }
    )


@dataclass(slots=True)
class EnrichmentConfig:
    """Contextual enrichment model settings."""

    enabled: bool = False
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = "OPENAI_API_KEY"
    api_key: str | None = None
    max_context_tokens: int = 150
    neighbor_chars: int = 1500
    timeout_seconds: float = 30.0
    max_retries: int = 1

    def effective_base_url(self) -> str:
        """Return the effective enrichment API base URL."""
        if self.base_url:
            return self.base_url.rstrip("/")
        return "https://api.openai.com/v1"

    def resolve_api_key(self) -> str | None:
        """Return the enrichment API key from env or config."""
        if self.api_key_env:
            env_val = os.environ.get(self.api_key_env, "").strip()
            if env_val:
                return env_val
        if self.api_key:
            stripped = self.api_key.strip()
            if stripped:
                return stripped
        return None

    def context_version(self) -> str:
        """Build the enrichment recipe fingerprint.

        Version drift triggers regeneration.
        """
        from session_rag.enrichment import CONTEXT_PROMPT_VERSION

        payload = {
            "model": self.model,
            "prompt": CONTEXT_PROMPT_VERSION,
            "max_context_tokens": self.max_context_tokens,
            "neighbor_chars": self.neighbor_chars,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:12]


@dataclass(slots=True)
class ClaimsConfig:
    """Claim extraction model settings."""

    enabled: bool = False
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = "OPENAI_API_KEY"
    api_key: str | None = None
    max_claims_per_chunk: int = 5
    max_tokens: int = 600
    timeout_seconds: float = 30.0
    max_retries: int = 1

    def effective_base_url(self) -> str:
        """Return the effective claims API base URL."""
        if self.base_url:
            return self.base_url.rstrip("/")
        return "https://api.openai.com/v1"

    def resolve_api_key(self) -> str | None:
        """Return the claims API key from env or config."""
        if self.api_key_env:
            env_val = os.environ.get(self.api_key_env, "").strip()
            if env_val:
                return env_val
        if self.api_key:
            stripped = self.api_key.strip()
            if stripped:
                return stripped
        return None

    def extractor_version(self) -> str:
        """Build the claim extraction recipe fingerprint.

        Version drift triggers regeneration.
        """
        from session_rag.claims import CLAIM_PROMPT_VERSION

        payload = {
            "model": self.model,
            "prompt": CLAIM_PROMPT_VERSION,
            "max_claims_per_chunk": self.max_claims_per_chunk,
            "max_tokens": self.max_tokens,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:12]


@dataclass(slots=True)
class EntitiesConfig:
    """Entity extraction model settings."""

    enabled: bool = False
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = "OPENAI_API_KEY"
    api_key: str | None = None
    max_entities_per_chunk: int = 8
    max_relations_per_chunk: int = 10
    max_tokens: int = 800
    timeout_seconds: float = 30.0
    max_retries: int = 1

    def effective_base_url(self) -> str:
        """Return the effective entities API base URL."""
        if self.base_url:
            return self.base_url.rstrip("/")
        return "https://api.openai.com/v1"

    def resolve_api_key(self) -> str | None:
        """Return the entities API key from env or config."""
        if self.api_key_env:
            env_val = os.environ.get(self.api_key_env, "").strip()
            if env_val:
                return env_val
        if self.api_key:
            stripped = self.api_key.strip()
            if stripped:
                return stripped
        return None

    def extractor_version(self) -> str:
        """Build the entity extraction recipe fingerprint.

        Version drift triggers regeneration.
        """
        from session_rag.entities import ENTITY_PROMPT_VERSION

        payload = {
            "model": self.model,
            "prompt": ENTITY_PROMPT_VERSION,
            "max_entities_per_chunk": self.max_entities_per_chunk,
            "max_relations_per_chunk": self.max_relations_per_chunk,
            "max_tokens": self.max_tokens,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:12]


@dataclass(slots=True)
class RerankConfig:
    """Reranker provider and candidate settings."""

    enabled: bool = False
    provider: str = "llama_cpp"
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = "COHERE_API_KEY"
    api_key: str | None = None
    max_candidates: int = 20
    max_input_tokens: int = 512
    timeout_seconds: float = 15.0
    max_retries: int = 1

    def effective_base_url(self) -> str:
        """Return the effective rerank API base URL."""
        if self.base_url:
            return self.base_url.rstrip("/")
        if self.provider == "llama_cpp":
            return "http://127.0.0.1:8080"
        return "https://api.cohere.com/v2"

    def resolve_api_key(self) -> str | None:
        """Return the rerank API key from env or config."""
        if self.api_key_env:
            env_val = os.environ.get(self.api_key_env, "").strip()
            if env_val:
                return env_val
        if self.api_key:
            stripped = self.api_key.strip()
            if stripped:
                return stripped
        return None


@dataclass(slots=True)
class AppConfig:
    """Root application configuration aggregating all sections."""

    store_dir: Path = field(default_factory=default_store_dir)
    config_path: Path | None = None
    harnesses: HarnessConfig = field(default_factory=HarnessConfig)
    collection: CollectionConfig = field(default_factory=CollectionConfig)
    agf: AgfConfig = field(default_factory=AgfConfig)
    content: ContentConfig = field(default_factory=ContentConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    redaction: RedactionConfig = field(default_factory=RedactionConfig)
    mcp: McpConfig = field(default_factory=McpConfig)
    hooks: HooksConfig = field(default_factory=HooksConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    qdrant: QdrantConfig = field(default_factory=QdrantConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    enrichment: EnrichmentConfig = field(default_factory=EnrichmentConfig)
    claims: ClaimsConfig = field(default_factory=ClaimsConfig)
    entities: EntitiesConfig = field(default_factory=EntitiesConfig)
    projects: list[ProjectMappingConfig] = field(default_factory=list)

    @property
    def registry_db_path(self) -> Path:
        """Return the registry database path."""
        return self.store_dir / "registry.sqlite"

    @property
    def projects_dir(self) -> Path:
        """Return the per-project store directory."""
        return self.store_dir / "projects"

    def project_dir(self, project_slug: str) -> Path:
        """Return the store directory for a project slug."""
        return self.projects_dir / project_slug

    def qdrant_collection_name(self) -> str:
        """Return the resolved Qdrant collection name."""
        if self.qdrant.collection_name:
            return self.qdrant.collection_name
        prefix = self.qdrant.collection_prefix
        return f"{prefix}_{self.embeddings.profile_fingerprint()}"

    def qdrant_storage_dir(self) -> Path:
        """Return the Qdrant storage directory."""
        if self.qdrant.storage_dir is not None:
            return self.qdrant.storage_dir
        return self.store_dir / "qdrant" / "storage"

    def runtime_dir(self) -> Path:
        """Return the runtime state directory."""
        return self.store_dir / "runtime"

    def chunker_fingerprint(self) -> str:
        """Build the chunker fingerprint for content settings."""
        return self.chunking.fingerprint(self.content)


def _parse_roots(
    raw: dict[str, Any] | None, default: dict[str, Path]
) -> dict[str, Path]:
    if not raw:
        return default
    return {k: _expand_path(v) for k, v in raw.items()}


def load_config(
    config_path: str | Path | None = None,
    store_dir: str | Path | None = None,
) -> AppConfig:
    """Load configuration from TOML file, applying CLI overrides."""
    resolved_cfg_path: Path | None = None
    data: dict[str, Any] = {}

    if config_path is not None:
        resolved_cfg_path = _expand_path(config_path)
        if not resolved_cfg_path.is_file():
            raise FileNotFoundError(
                f"Config file not found: {resolved_cfg_path}"
            )
        with resolved_cfg_path.open("rb") as f:
            data = tomllib.load(f)
    else:
        candidate = default_config_path()
        if candidate.is_file():
            resolved_cfg_path = candidate
            with candidate.open("rb") as f:
                data = tomllib.load(f)

    cfg = AppConfig(config_path=resolved_cfg_path)

    if "store_dir" in data and data["store_dir"]:
        cfg.store_dir = _expand_path(data["store_dir"])
    if store_dir is not None:
        cfg.store_dir = _expand_path(store_dir)

    h = data.get("harnesses") or {}
    if isinstance(h, dict):
        for key in ("codex", "antigravity", "muse", "claude"):
            if key in h:
                setattr(cfg.harnesses, key, bool(h[key]))
        cfg.harnesses.codex_roots = _parse_roots(
            h.get("codex_roots"), cfg.harnesses.codex_roots
        )
        cfg.harnesses.antigravity_roots = _parse_roots(
            h.get("antigravity_roots"), cfg.harnesses.antigravity_roots
        )
        cfg.harnesses.muse_roots = _parse_roots(
            h.get("muse_roots"), cfg.harnesses.muse_roots
        )
        if "claude_roots" in h:
            cfg.harnesses.claude_roots = _parse_roots(h.get("claude_roots"), {})

    c = data.get("collection") or {}
    if isinstance(c, dict):
        for key in (
            "include_subagents",
            "include_artifacts",
            "include_memories",
            "include_codex_archives",
            "include_antigravity_fts_fallback",
            "exclude_empty_sessions",
        ):
            if key in c:
                setattr(cfg.collection, key, bool(c[key]))

    a = data.get("agf") or {}
    if isinstance(a, dict):
        if "enabled" in a:
            cfg.agf.enabled = bool(a["enabled"])
        if "binary" in a and a["binary"]:
            cfg.agf.binary = str(_expand_path(a["binary"]))
        if "timeout_seconds" in a:
            cfg.agf.timeout_seconds = int(a["timeout_seconds"])

    ct = data.get("content") or {}
    if isinstance(ct, dict):
        for key in ("include_thinking", "include_tool_summaries"):
            if key in ct:
                setattr(cfg.content, key, bool(ct[key]))
        for key in (
            "max_tool_arg_chars",
            "max_tool_output_chars",
            "max_thinking_chars",
        ):
            if key in ct:
                setattr(cfg.content, key, int(ct[key]))

    ck = data.get("chunking") or {}
    if isinstance(ck, dict):
        for key in (
            "target_tokens",
            "max_tokens",
            "min_tokens",
            "overlap_tokens",
            "passage_tokens",
        ):
            if key in ck:
                setattr(cfg.chunking, key, int(ck[key]))

    flt = data.get("filters") or {}
    if isinstance(flt, dict):
        if "include_projects" in flt:
            cfg.filters.include_projects = [
                str(p) for p in flt["include_projects"]
            ]
        if "exclude_projects" in flt:
            cfg.filters.exclude_projects = [
                str(p) for p in flt["exclude_projects"]
            ]

    red = data.get("redaction") or {}
    if isinstance(red, dict):
        if "enabled" in red:
            cfg.redaction.enabled = bool(red["enabled"])
        if "extra_patterns" in red:
            cfg.redaction.extra_patterns = [
                str(p) for p in red["extra_patterns"]
            ]

    m = data.get("mcp") or {}
    if isinstance(m, dict):
        if "auto_refresh" in m:
            cfg.mcp.auto_refresh = bool(m["auto_refresh"])
        if "refresh_cooldown_seconds" in m:
            cfg.mcp.refresh_cooldown_seconds = int(
                m["refresh_cooldown_seconds"]
            )

    hk = data.get("hooks") or {}
    if isinstance(hk, dict) and hk.get("post_sync_command"):
        cfg.hooks.post_sync_command = str(hk["post_sync_command"])

    emb = data.get("embeddings") or {}
    if isinstance(emb, dict):
        for key in ("enabled", "auto_embed_on_sync", "normalize"):
            if key in emb:
                setattr(cfg.embeddings, key, bool(emb[key]))
        for key in ("provider", "model", "query_prefix", "document_prefix"):
            if key in emb and emb[key] is not None:
                setattr(cfg.embeddings, key, str(emb[key]))
        if "chunking_strategy" in emb and emb["chunking_strategy"] is not None:
            cfg.embeddings.chunking_strategy = str(emb["chunking_strategy"])
        if "late_context_tokens" in emb:
            cfg.embeddings.late_context_tokens = int(emb["late_context_tokens"])
        for key in ("base_url", "api_key_env", "api_key"):
            if key in emb:
                val = emb[key]
                setattr(cfg.embeddings, key, str(val) if val else None)
        if "dimensions" in emb and emb["dimensions"] is not None:
            cfg.embeddings.dimensions = int(emb["dimensions"])
        for key in ("batch_size", "max_input_tokens", "max_retries"):
            if key in emb:
                setattr(cfg.embeddings, key, int(emb[key]))
        for key in ("timeout_seconds", "query_timeout_seconds"):
            if key in emb:
                setattr(cfg.embeddings, key, float(emb[key]))

        lc = emb.get("llama_cpp") or {}
        if isinstance(lc, dict):
            if "binary" in lc and lc["binary"]:
                cfg.embeddings.llama_cpp.binary = str(
                    _expand_path(lc["binary"])
                )
            if "model_path" in lc and lc["model_path"]:
                cfg.embeddings.llama_cpp.model_path = _expand_path(
                    lc["model_path"]
                )
            if "hf_repo" in lc:
                cfg.embeddings.llama_cpp.hf_repo = (
                    str(lc["hf_repo"]) if lc["hf_repo"] else None
                )
            if "host" in lc and lc["host"]:
                cfg.embeddings.llama_cpp.host = str(lc["host"])
            if "port" in lc:
                cfg.embeddings.llama_cpp.port = int(lc["port"])
            for key in ("auto_start", "keep_alive"):
                if key in lc:
                    setattr(cfg.embeddings.llama_cpp, key, bool(lc[key]))
            for key in ("ctx_size", "batch_size", "ubatch_size"):
                if key in lc:
                    setattr(cfg.embeddings.llama_cpp, key, int(lc[key]))
            if "pooling" in lc:
                cfg.embeddings.llama_cpp.pooling = (
                    str(lc["pooling"]) if lc["pooling"] else None
                )
            if "gpu_layers" in lc and lc["gpu_layers"] is not None:
                cfg.embeddings.llama_cpp.gpu_layers = int(lc["gpu_layers"])
            if "threads" in lc and lc["threads"] is not None:
                cfg.embeddings.llama_cpp.threads = int(lc["threads"])
            if "extra_args" in lc and lc["extra_args"] is not None:
                cfg.embeddings.llama_cpp.extra_args = [
                    str(x) for x in lc["extra_args"]
                ]
            if "startup_timeout_seconds" in lc:
                cfg.embeddings.llama_cpp.startup_timeout_seconds = float(
                    lc["startup_timeout_seconds"]
                )

    qd = data.get("qdrant") or {}
    if isinstance(qd, dict):
        for key in ("url", "collection_prefix", "container_name", "image"):
            if key in qd and qd[key]:
                setattr(cfg.qdrant, key, str(qd[key]))
        for key in ("api_key_env", "collection_name"):
            if key in qd:
                setattr(cfg.qdrant, key, str(qd[key]) if qd[key] else None)
        for key in ("grpc_port", "upsert_batch_size"):
            if key in qd:
                setattr(cfg.qdrant, key, int(qd[key]))
        for key in ("timeout_seconds", "query_timeout_seconds"):
            if key in qd:
                setattr(cfg.qdrant, key, float(qd[key]))
        if "storage_dir" in qd and qd["storage_dir"]:
            cfg.qdrant.storage_dir = _expand_path(qd["storage_dir"])

    rt = data.get("retriever") or {}
    if isinstance(rt, dict):
        if rt.get("external_command"):
            cfg.retriever.external_command = str(rt["external_command"])
        if "external_timeout_seconds" in rt:
            cfg.retriever.external_timeout_seconds = int(
                rt["external_timeout_seconds"]
            )
        if "mode" in rt and rt["mode"]:
            cfg.retriever.mode = str(rt["mode"])
        for key in ("rrf_k", "fts_weight", "vector_weight"):
            if key in rt:
                setattr(cfg.retriever, key, float(rt[key]))
        if (
            "vector_score_threshold" in rt
            and rt["vector_score_threshold"] is not None
        ):
            cfg.retriever.vector_score_threshold = float(
                rt["vector_score_threshold"]
            )
        if "candidate_multiplier" in rt:
            cfg.retriever.candidate_multiplier = int(rt["candidate_multiplier"])
        if "deduplicate" in rt:
            cfg.retriever.deduplicate = bool(rt["deduplicate"])
        if "mmr_lambda" in rt:
            cfg.retriever.mmr_lambda = float(rt["mmr_lambda"])
        if "graph_expansion" in rt:
            cfg.retriever.graph_expansion = bool(rt["graph_expansion"])
        for key in (
            "graph_max_hops",
            "graph_max_seeds",
            "graph_max_neighbors",
            "graph_max_nodes",
        ):
            if key in rt:
                setattr(cfg.retriever, key, int(rt[key]))
        for key in ("graph_hop_decay", "graph_weight", "graph_ppr_damping"):
            if key in rt:
                setattr(cfg.retriever, key, float(rt[key]))
        if "graph_ranker" in rt:
            cfg.retriever.graph_ranker = str(rt["graph_ranker"])
        if "graph_relation_weights" in rt and isinstance(
            rt["graph_relation_weights"], dict
        ):
            merged = dict(cfg.retriever.graph_relation_weights)
            for rel, weight in rt["graph_relation_weights"].items():
                merged[str(rel)] = float(weight)
            cfg.retriever.graph_relation_weights = merged

    rr = data.get("rerank") or {}
    if isinstance(rr, dict):
        if "enabled" in rr:
            cfg.rerank.enabled = bool(rr["enabled"])
        if "provider" in rr and rr["provider"]:
            cfg.rerank.provider = str(rr["provider"])
        for key in ("model", "base_url", "api_key_env", "api_key"):
            if key in rr:
                setattr(cfg.rerank, key, str(rr[key]) if rr[key] else None)
        for key in ("max_candidates", "max_input_tokens", "max_retries"):
            if key in rr:
                setattr(cfg.rerank, key, int(rr[key]))
        if "timeout_seconds" in rr:
            cfg.rerank.timeout_seconds = float(rr["timeout_seconds"])

    en = data.get("enrichment") or {}
    if isinstance(en, dict):
        if "enabled" in en:
            cfg.enrichment.enabled = bool(en["enabled"])
        for key in ("model", "base_url", "api_key_env", "api_key"):
            if key in en:
                setattr(cfg.enrichment, key, str(en[key]) if en[key] else None)
        for key in ("max_context_tokens", "neighbor_chars", "max_retries"):
            if key in en:
                setattr(cfg.enrichment, key, int(en[key]))
        if "timeout_seconds" in en:
            cfg.enrichment.timeout_seconds = float(en["timeout_seconds"])

    cl = data.get("claims") or {}
    if isinstance(cl, dict):
        if "enabled" in cl:
            cfg.claims.enabled = bool(cl["enabled"])
        for key in ("model", "base_url", "api_key_env", "api_key"):
            if key in cl:
                setattr(cfg.claims, key, str(cl[key]) if cl[key] else None)
        for key in ("max_claims_per_chunk", "max_tokens", "max_retries"):
            if key in cl:
                setattr(cfg.claims, key, int(cl[key]))
        if "timeout_seconds" in cl:
            cfg.claims.timeout_seconds = float(cl["timeout_seconds"])

    nx = data.get("entities") or {}
    if isinstance(nx, dict):
        if "enabled" in nx:
            cfg.entities.enabled = bool(nx["enabled"])
        for key in ("model", "base_url", "api_key_env", "api_key"):
            if key in nx:
                setattr(cfg.entities, key, str(nx[key]) if nx[key] else None)
        for key in (
            "max_entities_per_chunk",
            "max_relations_per_chunk",
            "max_tokens",
            "max_retries",
        ):
            if key in nx:
                setattr(cfg.entities, key, int(nx[key]))
        if "timeout_seconds" in nx:
            cfg.entities.timeout_seconds = float(nx["timeout_seconds"])

    raw_projects = data.get("projects") or {}
    if isinstance(raw_projects, dict):
        for slug, pdata in raw_projects.items():
            if isinstance(pdata, dict) and pdata.get("root"):
                cfg.projects.append(
                    ProjectMappingConfig(
                        slug=str(slug),
                        root=str(_expand_path(pdata["root"])),
                        name=pdata.get("name"),
                        aliases=[
                            str(_expand_path(x))
                            for x in (pdata.get("aliases") or [])
                        ],
                        globs=[str(x) for x in (pdata.get("globs") or [])],
                    )
                )

    if cfg.embeddings.provider not in VALID_EMBEDDING_PROVIDERS:
        raise ValueError(
            f"Invalid embeddings.provider {cfg.embeddings.provider!r}; "
            f"expected one of {VALID_EMBEDDING_PROVIDERS}"
        )
    if cfg.retriever.mode not in VALID_RETRIEVER_MODES:
        raise ValueError(
            f"Invalid retriever.mode {cfg.retriever.mode!r}; "
            f"expected one of {VALID_RETRIEVER_MODES}"
        )
    if cfg.rerank.provider not in VALID_RERANK_PROVIDERS:
        raise ValueError(
            f"Invalid rerank.provider {cfg.rerank.provider!r}; "
            f"expected one of {VALID_RERANK_PROVIDERS}"
        )
    if cfg.rerank.max_candidates < 1:
        raise ValueError("rerank.max_candidates must be >= 1")
    if cfg.rerank.max_input_tokens < 1:
        raise ValueError("rerank.max_input_tokens must be >= 1")
    if cfg.enrichment.enabled and not cfg.enrichment.model:
        raise ValueError(
            "enrichment.model is required when enrichment.enabled is true"
        )
    if cfg.enrichment.max_context_tokens < 1:
        raise ValueError("enrichment.max_context_tokens must be >= 1")
    if cfg.enrichment.neighbor_chars < 0:
        raise ValueError("enrichment.neighbor_chars must be >= 0")
    if cfg.claims.enabled and not cfg.claims.model:
        raise ValueError("claims.model is required when claims.enabled is true")
    if cfg.claims.max_claims_per_chunk < 1:
        raise ValueError("claims.max_claims_per_chunk must be >= 1")
    if cfg.claims.max_tokens < 1:
        raise ValueError("claims.max_tokens must be >= 1")
    if cfg.entities.enabled and not cfg.entities.model:
        raise ValueError(
            "entities.model is required when entities.enabled is true"
        )
    if cfg.entities.max_entities_per_chunk < 1:
        raise ValueError("entities.max_entities_per_chunk must be >= 1")
    if cfg.entities.max_relations_per_chunk < 0:
        raise ValueError("entities.max_relations_per_chunk must be >= 0")
    if cfg.entities.max_tokens < 1:
        raise ValueError("entities.max_tokens must be >= 1")
    if cfg.embeddings.batch_size < 1:
        raise ValueError("embeddings.batch_size must be >= 1")
    if cfg.embeddings.max_input_tokens < 1:
        raise ValueError("embeddings.max_input_tokens must be >= 1")
    if cfg.embeddings.chunking_strategy not in ("per_chunk", "late_window"):
        raise ValueError(
            "embeddings.chunking_strategy must be 'per_chunk' or 'late_window'"
        )
    if cfg.embeddings.late_context_tokens < 0:
        raise ValueError("embeddings.late_context_tokens must be >= 0")
    if cfg.qdrant.upsert_batch_size < 1:
        raise ValueError("qdrant.upsert_batch_size must be >= 1")
    if cfg.retriever.rrf_k <= 0:
        raise ValueError("retriever.rrf_k must be > 0")
    if not 0.0 <= cfg.retriever.mmr_lambda <= 1.0:
        raise ValueError("retriever.mmr_lambda must be in [0, 1]")
    if cfg.retriever.graph_max_hops not in (1, 2):
        raise ValueError("retriever.graph_max_hops must be 1 or 2")
    for key in ("graph_max_seeds", "graph_max_neighbors", "graph_max_nodes"):
        if getattr(cfg.retriever, key) < 1:
            raise ValueError(f"retriever.{key} must be >= 1")
    if not 0.0 <= cfg.retriever.graph_hop_decay <= 1.0:
        raise ValueError("retriever.graph_hop_decay must be in [0, 1]")
    if cfg.retriever.graph_weight < 0:
        raise ValueError("retriever.graph_weight must be >= 0")
    if cfg.retriever.graph_ranker not in ("bfs", "ppr"):
        raise ValueError("retriever.graph_ranker must be 'bfs' or 'ppr'")
    if not 0.0 < cfg.retriever.graph_ppr_damping < 1.0:
        raise ValueError("retriever.graph_ppr_damping must be in (0, 1)")
    for rel, weight in cfg.retriever.graph_relation_weights.items():
        if weight < 0:
            raise ValueError(
                f"retriever.graph_relation_weights[{rel}] must be >= 0"
            )
    if cfg.chunking.passage_tokens < 1:
        raise ValueError("chunking.passage_tokens must be >= 1")

    return cfg
