"""Project identity resolution with Git roots and slug registry."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from pathlib import Path

from session_rag.config import ProjectMappingConfig
from session_rag.filters import normalize_workspace_path
from session_rag.models import ProjectInfo

GLOBAL_SLUG = "_global"
GLOBAL_NAME = "global"

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_WORKTREE_SEGMENT_RE = re.compile(r"/\.worktrees/[^/]+(?:/.*)?$")
_GENERIC_PARENT_NAMES = frozenset(
    {
        "home",
        "tmp",
        "var",
        "projects",
        "repos",
        "code",
        "workspace",
        "workspaces",
        "src",
        "documents",
    }
)


def _slugify(text: str) -> str:
    cleaned = _SLUG_CLEAN_RE.sub("-", text.lower()).strip("-")
    return cleaned or "project"


def _stop_boundaries() -> set[str]:
    home = os.path.normpath(str(Path.home()))
    return {
        "/",
        "/tmp",
        "/var",
        "/home",
        home,
        os.path.join(home, "projects"),
        os.path.join(home, "Documents"),
    }


def _resolve_git_main_root(path: Path) -> tuple[Path | None, str | None]:
    """Walk up from a path to find its Git root, resolving worktrees.

    Returns (main_repo_root, worktree_root_if_worktree).
    """
    stops = _stop_boundaries()
    cur = path if path.is_dir() else path.parent

    while True:
        cur_str = os.path.normpath(str(cur))
        if cur_str in stops:
            return None, None
        dot_git = cur / ".git"
        if dot_git.is_dir():
            return cur, None
        if dot_git.is_file():
            # Git worktree: .git file holds a gitdir pointer to
            # <main>/.git/worktrees/<name>.
            try:
                line = dot_git.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
                if line.startswith("gitdir:"):
                    raw_gitdir = line.split(":", 1)[1].strip()
                    gitdir = (
                        Path(raw_gitdir)
                        if os.path.isabs(raw_gitdir)
                        else (cur / raw_gitdir)
                    ).resolve()
                    commondir_file = gitdir / "commondir"
                    if commondir_file.is_file():
                        common_rel = commondir_file.read_text(
                            encoding="utf-8", errors="replace"
                        ).strip()
                        common_dir = (gitdir / common_rel).resolve()
                        if common_dir.name == ".git":
                            return common_dir.parent, str(cur)
                    # Fallback: <main>/.git/worktrees/<name>
                    if (
                        gitdir.parent.name == "worktrees"
                        and gitdir.parent.parent.name == ".git"
                    ):
                        return gitdir.parent.parent.parent, str(cur)
            except OSError:
                pass
            return cur, None

        parent = cur.parent
        if parent == cur:
            return None, None
        cur = parent


class ProjectResolver:
    """Canonical ProjectInfo resolution for raw harness paths."""

    def __init__(
        self,
        explicit_mappings: list[ProjectMappingConfig] | None = None,
        existing_slugs_by_root: dict[str, str] | None = None,
    ) -> None:
        """Store explicit mappings and slugs already registered by root."""
        self._explicit: list[ProjectMappingConfig] = list(
            explicit_mappings or []
        )
        self._root_to_slug: dict[str, str] = dict(existing_slugs_by_root or {})
        self._slug_to_root: dict[str, str] = {
            v: k for k, v in self._root_to_slug.items()
        }
        for m in self._explicit:
            norm_root = normalize_workspace_path(m.root) or m.root
            self._root_to_slug[norm_root] = m.slug
            self._slug_to_root[m.slug] = norm_root

    def _match_explicit(self, norm_path: str) -> ProjectInfo | None:
        for m in self._explicit:
            m_root = normalize_workspace_path(m.root) or m.root
            if norm_path == m_root or norm_path.startswith(
                m_root.rstrip("/") + "/"
            ):
                wt = norm_path if "/.worktrees/" in norm_path else None
                return ProjectInfo(
                    project_slug=m.slug,
                    project_root=m_root,
                    project_name=m.name or Path(m_root).name or m.slug,
                    raw_workspace_path=norm_path,
                    worktree=wt,
                )
            for alias in m.aliases:
                a_norm = normalize_workspace_path(alias) or alias
                if norm_path == a_norm or norm_path.startswith(
                    a_norm.rstrip("/") + "/"
                ):
                    return ProjectInfo(
                        project_slug=m.slug,
                        project_root=m_root,
                        project_name=m.name or Path(m_root).name or m.slug,
                        raw_workspace_path=norm_path,
                        worktree=a_norm if a_norm != m_root else None,
                    )
            for pat in m.globs:
                if fnmatch.fnmatch(norm_path, os.path.expanduser(pat)):
                    return ProjectInfo(
                        project_slug=m.slug,
                        project_root=m_root,
                        project_name=m.name or Path(m_root).name or m.slug,
                        raw_workspace_path=norm_path,
                        worktree=norm_path if norm_path != m_root else None,
                    )
        return None

    def _allocate_slug(self, canonical_root: str) -> str:
        if canonical_root in self._root_to_slug:
            return self._root_to_slug[canonical_root]

        p = Path(canonical_root)
        base = _slugify(p.name)
        stops = _stop_boundaries()
        parent_str = os.path.normpath(str(p.parent))

        # Prefer parent-child slugs under real org dirs, but keep the
        # base slug directly under generic container dirs.
        is_generic_parent = (
            parent_str in stops
            or not p.parent.name
            or p.parent.name.lower() in _GENERIC_PARENT_NAMES
        )
        short_hash = hashlib.sha256(canonical_root.encode()).hexdigest()[:6]
        if is_generic_parent:
            candidates = [base, f"{base}-{short_hash}"]
        else:
            candidates = [
                _slugify(f"{p.parent.name}-{p.name}"),
                base,
                f"{base}-{short_hash}",
            ]

        for cand in candidates:
            if cand == GLOBAL_SLUG:
                continue
            existing_root = self._slug_to_root.get(cand)
            if existing_root is None or existing_root == canonical_root:
                self._root_to_slug[canonical_root] = cand
                self._slug_to_root[cand] = canonical_root
                return cand

        fallback = f"{base}-{short_hash}"
        self._root_to_slug[canonical_root] = fallback
        self._slug_to_root[fallback] = canonical_root
        return fallback

    def resolve(self, raw_path: str | None) -> ProjectInfo:
        """Resolve any workspace path, URI, subdir, or worktree."""
        norm = normalize_workspace_path(raw_path)
        home = os.path.normpath(str(Path.home()))
        if not norm or norm in ("/", home):
            return ProjectInfo(
                project_slug=GLOBAL_SLUG,
                project_root=home if norm == home else "",
                project_name=GLOBAL_NAME,
                raw_workspace_path=norm,
                worktree=None,
                is_global=True,
            )

        # 1. Explicit config rules always win
        explicit = self._match_explicit(norm)
        if explicit is not None:
            return explicit

        # 2. Existing path: resolve symlinks, inspect Git repo/worktree.
        path_obj = Path(norm)
        worktree: str | None = None
        canonical_root: str | None = None

        if path_obj.exists():
            resolved_existing = path_obj.resolve()
            explicit_after_symlink = self._match_explicit(
                str(resolved_existing)
            )
            if explicit_after_symlink is not None:
                return explicit_after_symlink
            git_root, wt = _resolve_git_main_root(resolved_existing)
            if git_root is not None:
                canonical_root = str(git_root)
                worktree = wt
            else:
                canonical_root = str(resolved_existing)
        else:
            # 3. Deleted path: strip /.worktrees/<name> segments or
            # walk up to an existing Git root.
            stripped = _WORKTREE_SEGMENT_RE.sub("", norm)
            if stripped != norm:
                worktree = norm
                if Path(stripped).exists():
                    git_root, _ = _resolve_git_main_root(
                        Path(stripped).resolve()
                    )
                    canonical_root = str(git_root or Path(stripped).resolve())
                else:
                    canonical_root = stripped
            else:
                stops = _stop_boundaries()
                cur = Path(norm)
                while True:
                    cur_str = os.path.normpath(str(cur))
                    if cur_str in stops:
                        break
                    if cur.exists():
                        git_root, wt = _resolve_git_main_root(cur.resolve())
                        if git_root is not None:
                            canonical_root = str(git_root)
                            worktree = wt
                        break
                    if cur.parent == cur:
                        break
                    cur = cur.parent

                if canonical_root is None:
                    # Check if norm sits beneath any already-registered root
                    for known_root in sorted(
                        self._root_to_slug, key=len, reverse=True
                    ):
                        if known_root and (
                            norm == known_root
                            or norm.startswith(known_root.rstrip("/") + "/")
                        ):
                            canonical_root = known_root
                            break
                if canonical_root is None:
                    canonical_root = norm

        # Re-check explicit mappings on the canonical root in case a
        # subdir resolved to a configured root.
        explicit_canon = self._match_explicit(canonical_root)
        if explicit_canon is not None:
            explicit_canon.raw_workspace_path = norm
            if worktree:
                explicit_canon.worktree = worktree
            return explicit_canon

        slug = self._allocate_slug(canonical_root)
        return ProjectInfo(
            project_slug=slug,
            project_root=canonical_root,
            project_name=Path(canonical_root).name or slug,
            raw_workspace_path=norm,
            worktree=worktree,
            is_global=False,
        )

    def resolve_slug_or_path(self, target: str) -> ProjectInfo:
        """Resolve a registered slug, or a filesystem path otherwise."""
        if target == GLOBAL_SLUG:
            return ProjectInfo(
                project_slug=GLOBAL_SLUG,
                project_root="",
                project_name=GLOBAL_NAME,
                is_global=True,
            )
        if target in self._slug_to_root:
            root = self._slug_to_root[target]
            return ProjectInfo(
                project_slug=target,
                project_root=root,
                project_name=Path(root).name or target,
                raw_workspace_path=root,
            )
        # If target looks like a relative path such as ".", resolve against cwd
        if target == "." or "/" in target or target.startswith("~"):
            abs_path = os.path.abspath(os.path.expanduser(target))
            return self.resolve(abs_path)
        # Otherwise treat existing cwd entries as paths, else as slugs.
        cand = Path(target)
        if cand.exists():
            return self.resolve(str(cand.resolve()))
        return ProjectInfo(
            project_slug=target,
            project_root="",
            project_name=target,
        )
