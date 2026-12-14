"""Project path, source-file, and timestamp filtering helpers."""

from __future__ import annotations

import fnmatch
import os
import re
from collections.abc import Iterable
from datetime import UTC, datetime, time
from pathlib import Path
from urllib.parse import unquote, urlparse

from session_rag.config import FilterConfig
from session_rag.models import ProjectInfo


def parse_search_instant(
    value: str | None, *, end_of_day: bool = False
) -> datetime | None:
    """Parse a search timestamp bound into a UTC datetime."""
    if not value or not (value := value.strip()):
        return None
    try:
        instant = datetime.fromisoformat(value)
        if end_of_day and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            instant = datetime.combine(instant.date(), time.max)
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=UTC)
        return instant.astimezone(UTC)
    except (ValueError, OverflowError):
        return None


def normalize_search_bound(
    value: str | None, *, end_of_day: bool = False
) -> str | None:
    """Normalize a search timestamp bound to a UTC ISO string."""
    if not value:
        return None
    instant = parse_search_instant(value, end_of_day=end_of_day)
    if instant is None:
        raise ValueError(f"Invalid search timestamp {value!r}")
    return instant.isoformat().replace("+00:00", "Z")


def timestamp_edge(
    values: Iterable[str | None], *, latest: bool = False
) -> str | None:
    """Return the earliest or latest valid timestamp as given."""
    dated = (
        (instant, value)
        for value in values
        if (instant := parse_search_instant(value))
    )
    edge = max if latest else min
    return edge(dated, key=lambda pair: pair[0], default=(None, None))[1]


SENSITIVE_EXACT_NAMES = frozenset(
    {
        "auth.json",
        "credentials.json",
        "token.json",
        "oauth.json",
        "secrets.json",
        ".env",
        "id_rsa",
        "id_ed25519",
    }
)

SENSITIVE_GLOBS = (
    "*auth*.json",
    "*oauth*",
    "*credential*",
    "*secret*",
    ".env.*",
    "*.pem",
    "*.key",
)


def is_sensitive_filename(path: str | Path) -> bool:
    """Return True if a filename holds credentials and must stay closed."""
    name = Path(path).name.lower()
    if name in SENSITIVE_EXACT_NAMES:
        return True
    return any(fnmatch.fnmatch(name, pat) for pat in SENSITIVE_GLOBS)


def source_file_allowed(path: Path, root: Path) -> bool:
    """Check both source names and keep targets inside the harness root."""
    if is_sensitive_filename(path):
        return False
    try:
        resolved = path.resolve(strict=True)
        return (
            resolved.is_relative_to(root.resolve(strict=True))
            and not is_sensitive_filename(resolved)
            and resolved.is_file()
        )
    except (OSError, RuntimeError):
        return False


def normalize_workspace_path(raw: str | None) -> str | None:
    """Normalize a file URI or path into a canonical POSIX string."""
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    if s.startswith("file://"):
        parsed = urlparse(s)
        s = unquote(parsed.path)
    s = os.path.expanduser(s)

    norm = os.path.normpath(s)
    if norm == ".":
        return None
    return norm


def _matches_pattern(project: ProjectInfo, raw_pattern: str) -> bool:
    pat = os.path.expanduser(raw_pattern.strip())
    if not pat:
        return False
    if project.project_slug == pat or project.project_name == pat:
        return True
    candidates = [project.project_root]
    if project.raw_workspace_path:
        candidates.append(project.raw_workspace_path)
    for cand in candidates:
        if not cand:
            continue
        norm_pat = os.path.normpath(pat)
        if cand == norm_pat or cand.startswith(norm_pat.rstrip("/") + "/"):
            return True
        if fnmatch.fnmatch(cand, pat) or fnmatch.fnmatch(
            project.project_slug, pat
        ):
            return True
    return False


def project_allowed(project: ProjectInfo, filters: FilterConfig) -> bool:
    """Match include/exclude project filters against a ProjectInfo."""
    if filters.include_projects and not any(
        _matches_pattern(project, pat) for pat in filters.include_projects
    ):
        return False
    return not any(
        _matches_pattern(project, pat) for pat in filters.exclude_projects
    )
