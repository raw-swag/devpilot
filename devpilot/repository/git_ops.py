"""Read-only Git status and diff inspection using fixed allowlisted commands."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from devpilot.repository.discovery import DEFAULT_LIMITS, RepositoryLimits
from devpilot.repository.safety import (
    contains_private_key_material,
    has_binary_extension,
    is_sensitive_path,
)

DEFAULT_GIT_TIMEOUT_SECONDS = 5.0
_ANSI_ESCAPE_RE = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")


@dataclass(frozen=True)
class GitStatusSummary:
    """Read-only summary of Git repository state."""

    available: bool
    is_git_repo: bool
    branch: Optional[str] = None
    changed_files: list[str] = field(default_factory=list)
    untracked_files: list[str] = field(default_factory=list)
    excluded_diff_files: list[str] = field(default_factory=list)
    diff_stat: str = ""
    diff_excerpt: str = ""
    truncated: bool = False
    error: Optional[str] = None


def _sanitize_git_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Strip ANSI control codes, scrub private keys, and bound output length."""
    cleaned = _ANSI_ESCAPE_RE.sub("", text).strip()
    if contains_private_key_material(cleaned):
        return "[redacted: sensitive key material detected]", True
    if len(cleaned) > max_chars:
        return cleaned[:max_chars].rstrip() + "\n... [diff truncated]", True
    return cleaned, False


def _run_readonly_git(
    repo_root: Path,
    args: list[str],
    *,
    timeout: float = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> tuple[Optional[subprocess.CompletedProcess[str]], Optional[str]]:
    """Run a fixed read-only git subcommand without shell invocation."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            shell=False,
            check=False,
        )
        return proc, None
    except FileNotFoundError:
        return None, "Git executable is not installed or not available on PATH."
    except subprocess.TimeoutExpired:
        return None, f"Git command timed out after {timeout:.1f}s."
    except OSError as exc:
        return None, f"Unable to invoke Git: {exc}"


def _parse_porcelain_status(
    output: str,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Split git status --porcelain output into changed, untracked, safe diff, and excluded paths."""
    changed: list[str] = []
    untracked: list[str] = []
    safe_diff_paths: list[str] = []
    excluded_diff_paths: list[str] = []

    for raw_line in output.splitlines():
        if len(raw_line) < 4:
            continue
        code = raw_line[:2]
        path_part = raw_line[3:].strip()
        if " -> " in path_part:
            path_part = path_part.split(" -> ", 1)[1].strip()
        path_part = path_part.strip('"')

        if code == "??":
            untracked.append(path_part)
            continue

        changed.append(f"{code.strip() or 'M'} {path_part}")
        if is_sensitive_path(path_part) or has_binary_extension(path_part):
            excluded_diff_paths.append(path_part)
        else:
            safe_diff_paths.append(path_part)

    return changed, untracked, safe_diff_paths, excluded_diff_paths


def inspect_git_status(
    repo_root: Path,
    *,
    include_diff: bool = False,
    timeout: float = DEFAULT_GIT_TIMEOUT_SECONDS,
    limits: RepositoryLimits = DEFAULT_LIMITS,
) -> GitStatusSummary:
    """Gather read-only Git branch, working-tree status, and optional bounded diffs."""
    resolved_root = repo_root.resolve(strict=True)

    probe, err = _run_readonly_git(
        resolved_root,
        ["rev-parse", "--is-inside-work-tree"],
        timeout=timeout,
    )
    if err is not None:
        return GitStatusSummary(available=False, is_git_repo=False, error=err)
    assert probe is not None
    if probe.returncode != 0 or probe.stdout.strip().lower() != "true":
        return GitStatusSummary(
            available=True,
            is_git_repo=False,
            error="Directory is not a Git repository.",
        )

    branch_proc, branch_err = _run_readonly_git(
        resolved_root,
        ["rev-parse", "--abbrev-ref", "HEAD"],
        timeout=timeout,
    )
    if branch_err is not None:
        return GitStatusSummary(available=False, is_git_repo=True, error=branch_err)
    branch = branch_proc.stdout.strip() if branch_proc and branch_proc.returncode == 0 else None
    if branch == "HEAD":
        sha_proc, _ = _run_readonly_git(
            resolved_root,
            ["rev-parse", "--short", "HEAD"],
            timeout=timeout,
        )
        if sha_proc and sha_proc.returncode == 0 and sha_proc.stdout.strip():
            branch = f"detached@{sha_proc.stdout.strip()}"

    status_proc, status_err = _run_readonly_git(
        resolved_root,
        ["status", "--porcelain=v1", "-uall"],
        timeout=timeout,
    )
    if status_err is not None:
        return GitStatusSummary(available=False, is_git_repo=True, branch=branch, error=status_err)
    assert status_proc is not None
    if status_proc.returncode != 0:
        return GitStatusSummary(
            available=True,
            is_git_repo=True,
            branch=branch,
            error="Unable to read Git working-tree status.",
        )

    changed_files, untracked_files, safe_diff_paths, excluded_diff_files = _parse_porcelain_status(
        status_proc.stdout
    )

    stat_parts: list[str] = []
    for stat_args in (["diff", "--stat", "--no-color"], ["diff", "--cached", "--stat", "--no-color"]):
        stat_proc, _ = _run_readonly_git(resolved_root, stat_args, timeout=timeout)
        if stat_proc and stat_proc.returncode == 0 and stat_proc.stdout.strip():
            label = "Staged:" if "--cached" in stat_args else "Unstaged:"
            stat_parts.append(f"{label}\n{stat_proc.stdout.strip()}")

    diff_stat, stat_truncated = _sanitize_git_text(
        "\n\n".join(stat_parts),
        limits.max_git_output_chars // 2,
    )

    diff_excerpt = ""
    diff_truncated = stat_truncated
    if include_diff and safe_diff_paths:
        diff_chunks: list[str] = []
        target_paths = safe_diff_paths[:20]
        if len(safe_diff_paths) > 20:
            diff_truncated = True
        for label, base_args in (
            ("Unstaged diff:", ["diff", "--no-color"]),
            ("Staged diff:", ["diff", "--cached", "--no-color"]),
        ):
            diff_proc, _ = _run_readonly_git(
                resolved_root,
                [*base_args, "--", *target_paths],
                timeout=timeout,
            )
            if diff_proc and diff_proc.returncode == 0 and diff_proc.stdout.strip():
                diff_chunks.append(f"{label}\n{diff_proc.stdout.strip()}")
        diff_excerpt, excerpt_truncated = _sanitize_git_text(
            "\n\n".join(diff_chunks),
            limits.max_git_output_chars,
        )
        diff_truncated = diff_truncated or excerpt_truncated

    return GitStatusSummary(
        available=True,
        is_git_repo=True,
        branch=branch,
        changed_files=changed_files,
        untracked_files=untracked_files,
        excluded_diff_files=excluded_diff_files,
        diff_stat=diff_stat,
        diff_excerpt=diff_excerpt,
        truncated=diff_truncated,
    )
