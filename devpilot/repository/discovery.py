"""Bounded file discovery and read-only source reading."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from devpilot.repository.safety import (
    RepositoryError,
    contains_private_key_material,
    has_binary_extension,
    is_binary_bytes,
    is_excluded_dir_name,
    is_sensitive_path,
    is_within_root,
    load_gitignore_rules,
    matches_gitignore,
    resolve_repo_path,
)


@dataclass(frozen=True)
class RepositoryLimits:
    """Configurable safety bounds for repository inspection."""

    max_discovered_files: int = 500
    max_file_size_bytes: int = 128 * 1024
    max_read_lines: int = 200
    max_file_chars: int = 12_000
    max_search_results: int = 25
    max_search_chars: int = 8_000
    max_total_context_chars: int = 16_000
    max_git_output_chars: int = 12_000


DEFAULT_LIMITS = RepositoryLimits()


@dataclass(frozen=True)
class DiscoveredFile:
    """Metadata for an eligible repository file."""

    relative_path: str
    size_bytes: int
    extension: str


@dataclass(frozen=True)
class DiscoveryResult:
    """Summary of repository file discovery and exclusions."""

    root: Path
    included_files: list[DiscoveredFile]
    excluded_count: int
    excluded_reasons: dict[str, int] = field(default_factory=dict)
    truncated: bool = False


@dataclass(frozen=True)
class FileExcerpt:
    """Bounded source-file excerpt with path and line metadata."""

    relative_path: str
    start_line: int
    end_line: int
    total_lines: int
    content: str
    truncated: bool = False


def _bump_reason(reasons: dict[str, int], reason: str) -> None:
    reasons[reason] = reasons.get(reason, 0) + 1


def discover_files(
    repo_root: Path,
    *,
    limits: RepositoryLimits = DEFAULT_LIMITS,
) -> DiscoveryResult:
    """Discover eligible text files under repo_root without modifying anything."""
    resolved_root = repo_root.resolve(strict=True)
    gitignore_rules = load_gitignore_rules(resolved_root)

    included: list[DiscoveredFile] = []
    reasons: dict[str, int] = {}
    excluded_count = 0
    truncated = False

    def on_walk_error(_exc: OSError) -> None:
        nonlocal excluded_count
        excluded_count += 1
        _bump_reason(reasons, "permission_error")

    for current_dir, dirnames, filenames in os.walk(
        resolved_root,
        topdown=True,
        followlinks=False,
        onerror=on_walk_error,
    ):
        current_path = Path(current_dir)
        if not is_within_root(resolved_root, current_path):
            dirnames[:] = []
            excluded_count += 1
            _bump_reason(reasons, "symlink_escape")
            continue

        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            dir_path = current_path / dirname
            rel_dir = dir_path.relative_to(resolved_root).as_posix()
            if dir_path.is_symlink() or not is_within_root(resolved_root, dir_path):
                excluded_count += 1
                _bump_reason(reasons, "symlink_escape")
                continue
            if is_excluded_dir_name(dirname):
                excluded_count += 1
                _bump_reason(reasons, "excluded_dir")
                continue
            if matches_gitignore(rel_dir, gitignore_rules, is_dir=True):
                excluded_count += 1
                _bump_reason(reasons, "gitignore")
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if len(included) >= limits.max_discovered_files:
                truncated = True
                excluded_count += 1
                _bump_reason(reasons, "file_limit")
                continue

            file_path = current_path / filename
            rel_path = file_path.relative_to(resolved_root).as_posix()

            if file_path.is_symlink() or not is_within_root(resolved_root, file_path):
                excluded_count += 1
                _bump_reason(reasons, "symlink_escape")
                continue
            if is_sensitive_path(rel_path):
                excluded_count += 1
                _bump_reason(reasons, "sensitive")
                continue
            if matches_gitignore(rel_path, gitignore_rules, is_dir=False):
                excluded_count += 1
                _bump_reason(reasons, "gitignore")
                continue
            if has_binary_extension(rel_path):
                excluded_count += 1
                _bump_reason(reasons, "binary")
                continue

            try:
                stat = file_path.stat()
            except OSError:
                excluded_count += 1
                _bump_reason(reasons, "permission_error")
                continue

            if stat.st_size > limits.max_file_size_bytes:
                excluded_count += 1
                _bump_reason(reasons, "oversized")
                continue

            try:
                with file_path.open("rb") as handle:
                    sample = handle.read(4096)
            except OSError:
                excluded_count += 1
                _bump_reason(reasons, "permission_error")
                continue

            if is_binary_bytes(sample):
                excluded_count += 1
                _bump_reason(reasons, "binary")
                continue

            included.append(
                DiscoveredFile(
                    relative_path=rel_path,
                    size_bytes=stat.st_size,
                    extension=file_path.suffix.lower(),
                )
            )

    return DiscoveryResult(
        root=resolved_root,
        included_files=included,
        excluded_count=excluded_count,
        excluded_reasons=reasons,
        truncated=truncated,
    )


def read_source_excerpt(
    repo_root: Path,
    relative_path: str | Path,
    *,
    start_line: int = 1,
    end_line: Optional[int] = None,
    limits: RepositoryLimits = DEFAULT_LIMITS,
) -> FileExcerpt:
    """Safely read a bounded line range from an eligible repository file."""
    if start_line < 1:
        raise ValueError("start_line must be >= 1.")
    if end_line is not None and end_line < start_line:
        raise ValueError("end_line must be >= start_line.")

    resolved_root = repo_root.resolve(strict=True)
    resolved_file = resolve_repo_path(resolved_root, relative_path)
    rel_posix = resolved_file.relative_to(resolved_root).as_posix()

    if not resolved_file.is_file():
        raise RepositoryError(f"Target is not a file: {rel_posix}")
    if is_sensitive_path(rel_posix):
        raise RepositoryError(f"Refusing to read sensitive file: {rel_posix}")
    if has_binary_extension(rel_posix):
        raise RepositoryError(f"Refusing to read binary or generated file: {rel_posix}")

    for part in resolved_file.relative_to(resolved_root).parts[:-1]:
        if is_excluded_dir_name(part):
            raise RepositoryError(f"Refusing to read file in excluded directory: {rel_posix}")

    try:
        size_bytes = resolved_file.stat().st_size
    except OSError as exc:
        raise RepositoryError(f"Unable to inspect file size for {rel_posix}") from exc

    if size_bytes > limits.max_file_size_bytes:
        raise RepositoryError(
            f"File '{rel_posix}' ({size_bytes} bytes) exceeds limit of "
            f"{limits.max_file_size_bytes} bytes."
        )

    try:
        raw_bytes = resolved_file.read_bytes()
    except OSError as exc:
        raise RepositoryError(f"Unable to read file '{rel_posix}'.") from exc

    if is_binary_bytes(raw_bytes[:4096]):
        raise RepositoryError(f"Refusing to read binary file: {rel_posix}")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise RepositoryError(f"File '{rel_posix}' is not valid UTF-8 text.") from exc

    if contains_private_key_material(text):
        raise RepositoryError(f"Refusing to expose private key material in '{rel_posix}'.")

    lines = text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return FileExcerpt(
            relative_path=rel_posix,
            start_line=1,
            end_line=1,
            total_lines=0,
            content="",
            truncated=False,
        )

    effective_start = min(start_line, total_lines)
    max_allowed_end = effective_start + limits.max_read_lines - 1
    requested_end = end_line if end_line is not None else total_lines
    effective_end = min(requested_end, total_lines, max_allowed_end)

    truncated = (
        effective_end < total_lines
        or (end_line is not None and effective_end < min(end_line, total_lines))
    )
    selected_lines = lines[effective_start - 1 : effective_end]
    numbered = "\n".join(
        f"{effective_start + idx}: {line}"
        for idx, line in enumerate(selected_lines)
    )

    if len(numbered) > limits.max_file_chars:
        suffix = "\n... [truncated]"
        allowed = max(0, limits.max_file_chars - len(suffix))
        numbered = numbered[:allowed].rstrip() + suffix
        truncated = True

    return FileExcerpt(
        relative_path=rel_posix,
        start_line=effective_start,
        end_line=effective_end,
        total_lines=total_lines,
        content=numbered,
        truncated=truncated,
    )
