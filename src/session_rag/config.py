"""Configuration loading with XDG defaults and multi-profile harness discovery."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def default_store_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "session-rag"


def default_config_path() -> Path:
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
    """Prefer ./agf in the current working directory, then agf on PATH."""
    local_agf = Path.cwd() / "agf"
    if local_agf.is_file() and os.access(local_agf, os.X_OK):
        return str(local_agf)
    on_path = shutil.which("agf")
    return on_path


@dataclass(slots=True)
class ProjectMappingConfig:
    slug: str
    root: str
    name: str | None = None
    aliases: list[str] = field(default_factory=list)
    globs: list[str] = field(default_factory=list)


@dataclass(slots=True)
class HarnessConfig:
    codex: bool = True
    antigravity: bool = True
    muse: bool = True
    claude: bool = True
    codex_roots: dict[str, Path] = field(
        default_factory=lambda: {"default": Path.home() / ".codex"}
    )
    antigravity_roots: dict[str, Path] = field(
        default_factory=lambda: {"default": Path.home() / ".gemini" / "antigravity-cli"}
    )
    muse_roots: dict[str, Path] = field(
        default_factory=lambda: {"default": Path.home() / ".local" / "share" / "muse"}
    )
    claude_roots: dict[str, Path] = field(default_factory=discover_claude_roots)

    def enabled_harnesses(self) -> set[str]:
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
    include_subagents: bool = True
    include_artifacts: bool = True
    include_memories: bool = True
    include_codex_archives: bool = True
    include_antigravity_fts_fallback: bool = True
    exclude_empty_sessions: bool = True


@dataclass(slots=True)
class AgfConfig:
    enabled: bool = True
    binary: str | None = field(default_factory=resolve_default_agf_binary)
    timeout_seconds: int = 30


@dataclass(slots=True)
class ContentConfig:
    include_thinking: bool = True
    include_tool_summaries: bool = True
    max_tool_arg_chars: int = 200
    max_tool_output_chars: int = 300
    max_thinking_chars: int = 4000


@dataclass(slots=True)
class ChunkingConfig:
    target_tokens: int = 1800
    max_tokens: int = 2000
    min_tokens: int = 200
    overlap_tokens: int = 150

    def fingerprint(self, content: ContentConfig) -> str:
        payload = {
            "target_tokens": self.target_tokens,
            "max_tokens": self.max_tokens,
            "min_tokens": self.min_tokens,
            "overlap_tokens": self.overlap_tokens,
            "include_thinking": content.include_thinking,
            "include_tool_summaries": content.include_tool_summaries,
            "max_tool_arg_chars": content.max_tool_arg_chars,
            "max_tool_output_chars": content.max_tool_output_chars,
            "max_thinking_chars": content.max_thinking_chars,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(slots=True)
class FilterConfig:
    include_projects: list[str] = field(default_factory=list)
    exclude_projects: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RedactionConfig:
    enabled: bool = True
    extra_patterns: list[str] = field(default_factory=list)


@dataclass(slots=True)
class McpConfig:
    auto_refresh: bool = True
    refresh_cooldown_seconds: int = 10


@dataclass(slots=True)
class HooksConfig:
    post_sync_command: str | None = None


@dataclass(slots=True)
class RetrieverConfig:
    external_command: str | None = None
    external_timeout_seconds: int = 10


@dataclass(slots=True)
class AppConfig:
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
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    projects: list[ProjectMappingConfig] = field(default_factory=list)

    @property
    def registry_db_path(self) -> Path:
        return self.store_dir / "registry.sqlite"

    @property
    def projects_dir(self) -> Path:
        return self.store_dir / "projects"

    def project_dir(self, project_slug: str) -> Path:
        return self.projects_dir / project_slug

    def chunker_fingerprint(self) -> str:
        return self.chunking.fingerprint(self.content)


def _parse_roots(raw: dict[str, Any] | None, default: dict[str, Path]) -> dict[str, Path]:
    if not raw:
        return default
    return {str(k): _expand_path(v) for k, v in raw.items()}


def load_config(
    config_path: str | Path | None = None,
    store_dir: str | Path | None = None,
) -> AppConfig:
    """Load configuration from TOML file (if present) and apply CLI overrides."""
    resolved_cfg_path: Path | None = None
    data: dict[str, Any] = {}

    if config_path is not None:
        resolved_cfg_path = _expand_path(config_path)
        if not resolved_cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {resolved_cfg_path}")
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
        cfg.harnesses.codex_roots = _parse_roots(h.get("codex_roots"), cfg.harnesses.codex_roots)
        cfg.harnesses.antigravity_roots = _parse_roots(
            h.get("antigravity_roots"), cfg.harnesses.antigravity_roots
        )
        cfg.harnesses.muse_roots = _parse_roots(h.get("muse_roots"), cfg.harnesses.muse_roots)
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
        for key in ("max_tool_arg_chars", "max_tool_output_chars", "max_thinking_chars"):
            if key in ct:
                setattr(cfg.content, key, int(ct[key]))

    ck = data.get("chunking") or {}
    if isinstance(ck, dict):
        for key in ("target_tokens", "max_tokens", "min_tokens", "overlap_tokens"):
            if key in ck:
                setattr(cfg.chunking, key, int(ck[key]))

    flt = data.get("filters") or {}
    if isinstance(flt, dict):
        if "include_projects" in flt:
            cfg.filters.include_projects = [str(p) for p in flt["include_projects"]]
        if "exclude_projects" in flt:
            cfg.filters.exclude_projects = [str(p) for p in flt["exclude_projects"]]

    red = data.get("redaction") or {}
    if isinstance(red, dict):
        if "enabled" in red:
            cfg.redaction.enabled = bool(red["enabled"])
        if "extra_patterns" in red:
            cfg.redaction.extra_patterns = [str(p) for p in red["extra_patterns"]]

    m = data.get("mcp") or {}
    if isinstance(m, dict):
        if "auto_refresh" in m:
            cfg.mcp.auto_refresh = bool(m["auto_refresh"])
        if "refresh_cooldown_seconds" in m:
            cfg.mcp.refresh_cooldown_seconds = int(m["refresh_cooldown_seconds"])

    hk = data.get("hooks") or {}
    if isinstance(hk, dict) and hk.get("post_sync_command"):
        cfg.hooks.post_sync_command = str(hk["post_sync_command"])

    rt = data.get("retriever") or {}
    if isinstance(rt, dict):
        if rt.get("external_command"):
            cfg.retriever.external_command = str(rt["external_command"])
        if "external_timeout_seconds" in rt:
            cfg.retriever.external_timeout_seconds = int(rt["external_timeout_seconds"])

    raw_projects = data.get("projects") or {}
    if isinstance(raw_projects, dict):
        for slug, pdata in raw_projects.items():
            if isinstance(pdata, dict) and pdata.get("root"):
                cfg.projects.append(
                    ProjectMappingConfig(
                        slug=str(slug),
                        root=str(_expand_path(pdata["root"])),
                        name=pdata.get("name"),
                        aliases=[str(_expand_path(x)) for x in (pdata.get("aliases") or [])],
                        globs=[str(x) for x in (pdata.get("globs") or [])],
                    )
                )

    return cfg
