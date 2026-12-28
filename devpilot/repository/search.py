"""Bounded literal text and lightweight symbol search across eligible files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from devpilot.repository.discovery import (
    DEFAULT_LIMITS,
    DiscoveryResult,
    RepositoryLimits,
    discover_files,
)
from devpilot.repository.safety import RepositoryError, contains_private_key_material

MAX_QUERY_LENGTH = 200


@dataclass(frozen=True)
class SearchResult:
    """Single bounded search match within an eligible repository file."""

    relative_path: str
    line_number: int
    line_text: str
    context_before: list[str]
    context_after: list[str]
    is_symbol_match: bool = False


@dataclass(frozen=True)
class SearchResponse:
    """Collection of bounded repository search results."""

    query: str
    matches: list[SearchResult]
    total_matches_found: int
    searched_files: int
    truncated: bool = False


def _compile_declaration_pattern(query: str) -> re.Pattern[str]:
    """Build a safe regex matching common Python/JS/TS declarations for query."""
    escaped = re.escape(query)
    return re.compile(
        rf"^\s*(?:async\s+def|def|class|export\s+(?:default\s+)?(?:async\s+)?function|"
        rf"export\s+class|export\s+(?:const|let)|function|interface|type|const)\s+"
        rf"[A-Za-z0-9_$]*{escaped}[A-Za-z0-9_$]*\b",
        re.IGNORECASE,
    )


def search_repository(
    repo_root: Path,
    query: str,
    *,
    discovery: Optional[DiscoveryResult] = None,
    context_lines: int = 2,
    limits: RepositoryLimits = DEFAULT_LIMITS,
) -> SearchResponse:
    """Search eligible source files for a literal query string."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise RepositoryError("Search query cannot be empty.")
    if len(cleaned_query) > MAX_QUERY_LENGTH:
        raise RepositoryError(
            f"Search query exceeds maximum length of {MAX_QUERY_LENGTH} characters."
        )
    if context_lines < 0:
        raise ValueError("context_lines cannot be negative.")

    resolved_root = repo_root.resolve(strict=True)
    scan = discovery if discovery is not None else discover_files(resolved_root, limits=limits)
    query_lower = cleaned_query.lower()
    decl_pattern = _compile_declaration_pattern(cleaned_query)

    matches: list[SearchResult] = []
    total_found = 0
    searched_files = 0
    total_chars = 0
    truncated = False

    for file_info in scan.included_files:
        file_path = resolved_root / file_info.relative_path
        try:
            raw_bytes = file_path.read_bytes()
            text = raw_bytes.decode("utf-8-sig")
        except (OSError, UnicodeDecodeError):
            continue

        if contains_private_key_material(text):
            continue

        searched_files += 1
        lines = text.splitlines()
        for idx, line in enumerate(lines):
            if query_lower not in line.lower():
                continue

            total_found += 1
            if len(matches) >= limits.max_search_results:
                truncated = True
                continue

            before_start = max(0, idx - context_lines)
            after_end = min(len(lines), idx + context_lines + 1)
            before = lines[before_start:idx]
            after = lines[idx + 1 : after_end]

            snippet_chars = len(line) + sum(len(item) for item in before) + sum(
                len(item) for item in after
            )
            if total_chars + snippet_chars > limits.max_search_chars and matches:
                truncated = True
                continue

            total_chars += snippet_chars
            matches.append(
                SearchResult(
                    relative_path=file_info.relative_path,
                    line_number=idx + 1,
                    line_text=line.rstrip(),
                    context_before=[item.rstrip() for item in before],
                    context_after=[item.rstrip() for item in after],
                    is_symbol_match=bool(decl_pattern.match(line)),
                )
            )

    # Prioritize symbol declarations first while preserving path/line order within groups.
    matches.sort(key=lambda item: (not item.is_symbol_match, item.relative_path, item.line_number))

    return SearchResponse(
        query=cleaned_query,
        matches=matches,
        total_matches_found=total_found,
        searched_files=searched_files,
        truncated=truncated,
    )
