"""Project path filtering and sensitive auth-file discovery denylist."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from urllib.parse import unquote, urlparse

from session_rag.config import FilterConfig
from session_rag.models import ProjectInfo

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
    """Return True if a filename looks like auth/credential material and must never be opened."""
    name = Path(path).name.lower()
    if name in SENSITIVE_EXACT_NAMES:
        return True
    return any(fnmatch.fnmatch(name, pat) for pat in SENSITIVE_GLOBS)


def normalize_workspace_path(raw: str | None) -> str | None:
    """Normalize a file:// URI or filesystem path into a canonical POSIX path string."""
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    if s.startswith("file://"):
        parsed = urlparse(s)
        s = unquote(parsed.path)
    s = os.path.expanduser(s)
    # Remove redundant slashes/dots without requiring path to exist on disk.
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
        if fnmatch.fnmatch(cand, pat) or fnmatch.fnmatch(project.project_slug, pat):
            return True
    return False


def project_allowed(project: ProjectInfo, filters: FilterConfig) -> bool:
    """Evaluate include_projects / exclude_projects against a resolved ProjectInfo."""
    if filters.include_projects and not any(
        _matches_pattern(project, pat) for pat in filters.include_projects
    ):
        return False
    return not any(_matches_pattern(project, pat) for pat in filters.exclude_projects)
