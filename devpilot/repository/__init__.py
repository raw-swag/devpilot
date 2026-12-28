"""Read-only repository discovery, search, Git inspection, and context selection."""

from __future__ import annotations

from devpilot.repository.context import RepositoryContext, RepositoryContextService
from devpilot.repository.discovery import (
    DEFAULT_LIMITS,
    DiscoveredFile,
    DiscoveryResult,
    FileExcerpt,
    RepositoryLimits,
    discover_files,
    read_source_excerpt,
)
from devpilot.repository.git_ops import GitStatusSummary, inspect_git_status
from devpilot.repository.safety import (
    RepositoryError,
    RepositoryRoot,
    is_within_root,
    resolve_repo_path,
    resolve_repository_root,
)
from devpilot.repository.search import SearchResponse, SearchResult, search_repository

__all__ = [
    "DEFAULT_LIMITS",
    "DiscoveredFile",
    "DiscoveryResult",
    "FileExcerpt",
    "GitStatusSummary",
    "RepositoryContext",
    "RepositoryContextService",
    "RepositoryError",
    "RepositoryLimits",
    "RepositoryRoot",
    "SearchResponse",
    "SearchResult",
    "discover_files",
    "inspect_git_status",
    "is_within_root",
    "read_source_excerpt",
    "resolve_repo_path",
    "resolve_repository_root",
    "search_repository",
]
