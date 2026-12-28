"""Local deterministic patch validation, diff generation, and safe file application."""

from __future__ import annotations

import ast
import difflib
import hashlib
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Optional, Sequence

from devpilot.repository.discovery import DEFAULT_LIMITS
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
from devpilot.repository.search import search_repository

EDIT_ALLOWED_EXTENSIONS = frozenset(
    {
        ".py",
        ".md",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".txt",
        ".ini",
        ".cfg",
    }
)

DISALLOWED_MANIFEST_FILENAMES = frozenset(
    {
        "requirements.txt",
        "constraints.txt",
        "pipfile",
        "pipfile.lock",
        "poetry.lock",
        "uv.lock",
        "pdm.lock",
        "package.json",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "npm-shrinkwrap.json",
        "shrinkwrap.yaml",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "bun.lock",
        "bun.lockb",
        "flake.lock",
    }
)


class PatchValidationError(RepositoryError):
    """Raised when a proposed edit fails path, policy, matching, or integrity validation."""


class StaleProposalError(PatchValidationError):
    """Raised when a target file changed on disk after the proposal was created."""

    def __init__(
        self,
        message: str,
        *,
        leftover_temp_files: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.leftover_temp_files = leftover_temp_files


class PatchApplicationError(RuntimeError):
    """Raised when applying a validated patch fails on disk or post-write verification."""

    def __init__(
        self,
        message: str,
        *,
        status: str = "aborted_before_write",
        changed_files: tuple[str, ...] = (),
        restored_files: tuple[str, ...] = (),
        uncertain_files: tuple[str, ...] = (),
        leftover_temp_files: tuple[str, ...] = (),
        rollback_attempted: bool = False,
        rollback_succeeded: bool = False,
        interrupted: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.changed_files = changed_files
        self.restored_files = restored_files
        self.uncertain_files = uncertain_files
        self.leftover_temp_files = leftover_temp_files
        self.rollback_attempted = rollback_attempted
        self.rollback_succeeded = rollback_succeeded
        self.interrupted = interrupted


@dataclass(frozen=True)
class PatchLimits:
    """Strict bounds for structured edit proposals, diffs, and target files."""

    max_files_per_proposal: int = 5
    max_operations_per_file: int = 8
    max_operations_per_proposal: int = 20
    max_old_text_chars: int = 4_000
    max_new_text_chars: int = 6_000
    max_total_proposal_chars: int = 20_000
    max_file_size_bytes: int = DEFAULT_LIMITS.max_file_size_bytes
    max_aggregate_resulting_bytes: int = 512 * 1024
    max_diff_chars: int = 10_000
    max_diff_lines: int = 300
    max_model_response_chars: int = 32_000
    max_summary_chars: int = 300
    max_reason_chars: int = 300
    max_notes: int = 10
    max_note_chars: int = 300


DEFAULT_PATCH_LIMITS = PatchLimits()


@dataclass(frozen=True)
class EditOperation:
    """Single deterministic exact text replacement operation."""

    path: str
    old_text: str
    new_text: str
    reason: str


@dataclass(frozen=True)
class FileIntegrity:
    """Integrity snapshot captured when a proposal target is validated."""

    relative_path: str
    resolved_path: Path
    sha256_before: str
    size_bytes_before: int
    encoding: str
    has_bom: bool
    newline_style: str
    ended_with_newline: bool
    st_dev: Optional[int] = None
    st_ino: Optional[int] = None
    st_nlink: Optional[int] = None
    st_file_attributes: Optional[int] = None
    mode: Optional[int] = None


@dataclass(frozen=True)
class ProposedFileChange:
    """Validated in-memory file transformation and locally generated unified diff."""

    relative_path: str
    integrity: FileIntegrity
    operations: tuple[EditOperation, ...]
    original_text: str
    proposed_text: str
    proposed_bytes: bytes
    sha256_after: str
    added_lines: int
    removed_lines: int
    unified_diff: str
    diff_truncated: bool


@dataclass(frozen=True)
class SyntaxCheckResult:
    """Outcome of static Python AST syntax checking (does not execute code)."""

    checked_files: tuple[str, ...]
    skipped_files: tuple[str, ...]
    passed: bool
    message: str


@dataclass(frozen=True)
class CrossFileImpactReport:
    """Conservative bounded reference-consistency report for a change set."""

    syntax_check: SyntaxCheckResult
    referenced_unmodified_files: tuple[str, ...]
    searched_symbols: tuple[str, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class FileApplyOutcome:
    """Result for a single file modified during proposal application."""

    relative_path: str
    sha256_before: str
    sha256_after: str
    size_bytes_after: int
    added_lines: int
    removed_lines: int


@dataclass(frozen=True)
class PatchApplyResult:
    """Summary of an applied proposal after post-write hash verification."""

    proposal_id: str
    outcomes: tuple[FileApplyOutcome, ...]
    status: str = "succeeded"
    restored_files: tuple[str, ...] = ()
    uncertain_files: tuple[str, ...] = ()
    leftover_temp_files: tuple[str, ...] = ()
    rollback_attempted: bool = False
    rollback_succeeded: bool = False


def _is_reparse_or_symlink(path: Path) -> bool:
    """Return True if path is a symlink, Windows junction, or reparse point."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    if callable(is_junction):
        try:
            if is_junction():
                return True
        except OSError:
            return True
    try:
        st = os.lstat(path)
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    file_attrs = getattr(st, "st_file_attributes", 0)
    return bool(reparse_flag and (file_attrs & reparse_flag))


def normalize_relative_edit_path(raw_path: str) -> str:
    """Validate and normalize a model-supplied relative path into POSIX form."""
    if not isinstance(raw_path, str):
        raise PatchValidationError("Operation path must be a string.")
    if not raw_path or raw_path != raw_path.strip() or "\x00" in raw_path:
        raise PatchValidationError("Operation path is empty or contains invalid whitespace/null bytes.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        raise PatchValidationError("Operation path contains control characters.")

    if raw_path.startswith(("/", "\\")):
        raise PatchValidationError(f"Absolute or rooted paths are not allowed: '{raw_path}'.")

    win_path = PureWindowsPath(raw_path)
    posix_path = PurePosixPath(raw_path)
    if win_path.drive or win_path.is_absolute() or posix_path.is_absolute():
        raise PatchValidationError(f"Drive-letter or absolute paths are not allowed: '{raw_path}'.")

    unified = raw_path.replace("\\", "/")
    parts = [part for part in unified.split("/") if part and part != "."]
    if not parts:
        raise PatchValidationError(f"Invalid relative path: '{raw_path}'.")
    if any(part == ".." for part in parts):
        raise PatchValidationError(f"Path traversal is not allowed: '{raw_path}'.")

    return "/".join(parts)


def is_edit_allowed_path(relative_posix: str) -> tuple[bool, Optional[str]]:
    """Enforce the strict Task 06 write allowlist on a normalized relative path."""
    path = PurePosixPath(relative_posix)
    name_lower = path.name.lower()

    if name_lower == ".env" or name_lower.startswith(".env."):
        return False, f"Editing environment file '{relative_posix}' is prohibited."

    if is_sensitive_path(relative_posix):
        return False, f"Editing sensitive/credential file '{relative_posix}' is prohibited."

    if has_binary_extension(relative_posix):
        return False, f"Editing binary or generated file '{relative_posix}' is prohibited."

    for part in path.parts[:-1]:
        if is_excluded_dir_name(part):
            return False, f"Editing file inside excluded directory '{part}' is prohibited."

    if name_lower in DISALLOWED_MANIFEST_FILENAMES or name_lower.endswith(".lock"):
        return False, f"Editing lockfile or dependency manifest '{relative_posix}' is prohibited."

    if (
        name_lower.startswith(("requirements-", "requirements_", "constraints-", "constraints_"))
        and path.suffix.lower() == ".txt"
    ):
        return False, f"Editing dependency manifest '{relative_posix}' is prohibited."

    if "requirements" in {part.lower() for part in path.parts[:-1]} and path.suffix.lower() == ".txt":
        return False, f"Editing dependency manifest '{relative_posix}' is prohibited."

    ext = path.suffix.lower()
    if ext not in EDIT_ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(EDIT_ALLOWED_EXTENSIONS))
        return False, (
            f"File extension '{ext or '<none>'}' for '{relative_posix}' is not in the "
            f"Task 06 write allowlist ({allowed})."
        )

    return True, None


def _detect_text_metadata(raw_bytes: bytes, rel_posix: str) -> tuple[str, str, bool, str, bool]:
    """Decode UTF-8 bytes and inspect BOM and newline conventions strictly."""
    if is_binary_bytes(raw_bytes[:4096]) or b"\x00" in raw_bytes:
        raise PatchValidationError(f"Refusing to edit binary file: '{rel_posix}'.")

    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    payload = raw_bytes[3:] if has_bom else raw_bytes
    encoding = "utf-8-sig" if has_bom else "utf-8"

    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchValidationError(
            f"File '{rel_posix}' is not valid UTF-8 text; refusing to edit."
        ) from exc

    if contains_private_key_material(text):
        raise PatchValidationError(
            f"Refusing to edit file containing private key material: '{rel_posix}'."
        )

    # Reject standalone CR or mixed LF/CRLF so we never silently normalize line endings.
    text_without_crlf = text.replace("\r\n", "")
    if "\r" in text_without_crlf:
        raise PatchValidationError(
            f"File '{rel_posix}' contains unsupported standalone CR line endings."
        )

    crlf_count = text.count("\r\n")
    lf_only_count = text.count("\n") - crlf_count
    if crlf_count > 0 and lf_only_count > 0:
        raise PatchValidationError(
            f"File '{rel_posix}' has mixed LF/CRLF line endings; refusing to edit automatically."
        )

    newline_style = "\r\n" if crlf_count > 0 else "\n"
    ended_with_newline = text.endswith("\n")
    return text, encoding, has_bom, newline_style, ended_with_newline


def validate_editable_file(
    repo_root: Path,
    raw_path: str,
    *,
    limits: PatchLimits = DEFAULT_PATCH_LIMITS,
) -> tuple[FileIntegrity, str]:
    """Validate an existing regular repository file for safe editing and read its state."""
    rel_posix = normalize_relative_edit_path(raw_path)
    allowed, reason = is_edit_allowed_path(rel_posix)
    if not allowed:
        raise PatchValidationError(reason or f"Path '{rel_posix}' is not editable.")

    try:
        resolved_root = repo_root.resolve(strict=True)
    except OSError as exc:
        raise PatchValidationError(f"Repository root is inaccessible: {repo_root}") from exc

    if _is_reparse_or_symlink(repo_root):
        raise PatchValidationError("Repository root cannot be a symlink or reparse point.")

    gitignore_rules = load_gitignore_rules(resolved_root)
    if matches_gitignore(rel_posix, gitignore_rules, is_dir=False):
        raise PatchValidationError(f"Refusing to edit gitignored file: '{rel_posix}'.")

    # Verify every intermediate directory from root to parent is real and not a symlink/junction.
    current = resolved_root
    parts = PurePosixPath(rel_posix).parts
    for directory_part in parts[:-1]:
        current = current / directory_part
        if not current.exists():
            raise PatchValidationError(f"Target file does not exist (file creation disabled): '{rel_posix}'.")
        if _is_reparse_or_symlink(current):
            raise PatchValidationError(
                f"Refusing to traverse symlink or reparse-point directory: '{directory_part}'."
            )
        if not current.is_dir():
            raise PatchValidationError(f"Expected directory component '{directory_part}' in '{rel_posix}'.")

    direct_target = current / parts[-1]
    if not direct_target.exists():
        raise PatchValidationError(
            f"Target file does not exist (file creation is not supported in Task 06): '{rel_posix}'."
        )
    if _is_reparse_or_symlink(direct_target):
        raise PatchValidationError(
            f"Refusing to edit symlink or reparse-point file: '{rel_posix}'."
        )

    try:
        lstat = os.lstat(direct_target)
    except OSError as exc:
        raise PatchValidationError(f"Unable to inspect target file '{rel_posix}'.") from exc

    if not stat.S_ISREG(lstat.st_mode):
        raise PatchValidationError(f"Target path is not a regular file: '{rel_posix}'.")

    try:
        resolved_file = resolve_repo_path(resolved_root, rel_posix)
    except RepositoryError as exc:
        raise PatchValidationError(str(exc)) from exc
    if not is_within_root(resolved_root, resolved_file):
        raise PatchValidationError(f"Target '{rel_posix}' resolves outside the repository root.")

    if lstat.st_size > limits.max_file_size_bytes:
        raise PatchValidationError(
            f"File '{rel_posix}' ({lstat.st_size} bytes) exceeds limit of "
            f"{limits.max_file_size_bytes} bytes."
        )

    try:
        raw_bytes = resolved_file.read_bytes()
    except OSError as exc:
        raise PatchValidationError(f"Unable to read target file '{rel_posix}'.") from exc

    if len(raw_bytes) > limits.max_file_size_bytes:
        raise PatchValidationError(
            f"File '{rel_posix}' exceeds limit of {limits.max_file_size_bytes} bytes."
        )

    text, encoding, has_bom, newline_style, ended_with_newline = _detect_text_metadata(
        raw_bytes, rel_posix
    )
    sha256_before = hashlib.sha256(raw_bytes).hexdigest()

    integrity = FileIntegrity(
        relative_path=rel_posix,
        resolved_path=resolved_file,
        sha256_before=sha256_before,
        size_bytes_before=len(raw_bytes),
        encoding=encoding,
        has_bom=has_bom,
        newline_style=newline_style,
        ended_with_newline=ended_with_newline,
        st_dev=getattr(lstat, "st_dev", None),
        st_ino=getattr(lstat, "st_ino", None),
        st_nlink=getattr(lstat, "st_nlink", None),
        st_file_attributes=getattr(lstat, "st_file_attributes", None),
        mode=stat.S_IMODE(lstat.st_mode),
    )
    return integrity, text


def _adapt_text_newlines(text: str, target_newline: str) -> str:
    """Adapt LF/CRLF line endings of a snippet to match the validated target file."""
    normalized_lf = text.replace("\r\n", "\n")
    if target_newline == "\r\n":
        return normalized_lf.replace("\n", "\r\n")
    return normalized_lf


def _find_all_occurrences(haystack: str, needle: str) -> list[int]:
    """Return every starting index of needle in haystack (including overlaps)."""
    indices: list[int] = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        indices.append(idx)
        start = idx + 1
    return indices


def _split_for_unified_diff(text: str) -> list[str]:
    """Split text into LF-normalized lines while preserving trailing-newline presence."""
    normalized = text.replace("\r\n", "\n")
    return normalized.splitlines(keepends=True)


def generate_local_unified_diff(
    relative_path: str,
    original_text: str,
    proposed_text: str,
    *,
    limits: PatchLimits = DEFAULT_PATCH_LIMITS,
) -> tuple[str, int, int, bool]:
    """Generate a bounded unified diff locally using Python's difflib."""
    orig_lines = _split_for_unified_diff(original_text)
    prop_lines = _split_for_unified_diff(proposed_text)

    raw_diff_lines = list(
        difflib.unified_diff(
            orig_lines,
            prop_lines,
            fromfile=f"a/{relative_path}",
            tofile=f"b/{relative_path}",
            n=3,
        )
    )

    formatted_lines: list[str] = []
    added_lines = 0
    removed_lines = 0

    for line in raw_diff_lines:
        if line.startswith(("--- ", "+++ ", "@@ ")):
            formatted_lines.append(line.rstrip("\n"))
            continue

        if line.startswith("+"):
            added_lines += 1
        elif line.startswith("-"):
            removed_lines += 1

        if line.endswith("\n"):
            formatted_lines.append(line[:-1])
        else:
            formatted_lines.append(line)
            formatted_lines.append("\\ No newline at end of file")

    total_lines = len(formatted_lines)
    truncated = False
    kept_lines: list[str] = []
    char_count = 0

    for idx, line in enumerate(formatted_lines):
        if idx >= limits.max_diff_lines:
            truncated = True
            break
        next_cost = len(line) + (1 if kept_lines else 0)
        if char_count + next_cost > limits.max_diff_chars:
            truncated = True
            break
        kept_lines.append(line)
        char_count += next_cost

    if truncated:
        kept_lines.append(
            f"... [diff preview truncated; showing {len(kept_lines)} of {total_lines} diff lines]"
        )

    return "\n".join(kept_lines), added_lines, removed_lines, truncated


def build_proposed_file_change(
    repo_root: Path,
    operations: Sequence[EditOperation],
    *,
    limits: PatchLimits = DEFAULT_PATCH_LIMITS,
) -> ProposedFileChange:
    """Validate operations against a single target file and compute in-memory diff."""
    if not operations:
        raise PatchValidationError("Proposal must contain at least one edit operation.")
    per_file_cap = min(limits.max_operations_per_file, limits.max_operations_per_proposal)
    if len(operations) > per_file_cap:
        raise PatchValidationError(
            f"Target file contains {len(operations)} operations, exceeding per-file limit of "
            f"{per_file_cap}."
        )

    normalized_paths = {normalize_relative_edit_path(op.path) for op in operations}
    if len(normalized_paths) > 1:
        raise PatchValidationError(
            "Single-file change builder expects operations for one target file "
            f"(received {len(normalized_paths)} files)."
        )

    target_rel_path = next(iter(normalized_paths))
    integrity, original_text = validate_editable_file(
        repo_root,
        target_rel_path,
        limits=limits,
    )

    normalized_ops: list[EditOperation] = []
    matched_spans: list[tuple[int, int, str]] = []

    for index, op in enumerate(operations, start=1):
        if not op.old_text:
            raise PatchValidationError(f"Operation #{index} has empty old_text.")
        if len(op.old_text) > limits.max_old_text_chars:
            raise PatchValidationError(
                f"Operation #{index} old_text exceeds {limits.max_old_text_chars} characters."
            )
        if len(op.new_text) > limits.max_new_text_chars:
            raise PatchValidationError(
                f"Operation #{index} new_text exceeds {limits.max_new_text_chars} characters."
            )
        if op.old_text == op.new_text:
            raise PatchValidationError(
                f"Operation #{index} makes no change (old_text equals new_text)."
            )

        adapted_old = _adapt_text_newlines(op.old_text, integrity.newline_style)
        adapted_new = _adapt_text_newlines(op.new_text, integrity.newline_style)
        if adapted_old == adapted_new:
            raise PatchValidationError(
                f"Operation #{index} makes no change after newline alignment."
            )

        occurrences = _find_all_occurrences(original_text, adapted_old)
        if not occurrences:
            raise PatchValidationError(
                f"Operation #{index} old_text was not found in '{target_rel_path}'."
            )
        if len(occurrences) > 1:
            raise PatchValidationError(
                f"Operation #{index} old_text matched {len(occurrences)} locations in "
                f"'{target_rel_path}'; each replacement must match exactly once."
            )

        start = occurrences[0]
        end = start + len(adapted_old)
        matched_spans.append((start, end, adapted_new))
        normalized_ops.append(
            EditOperation(
                path=target_rel_path,
                old_text=op.old_text,
                new_text=op.new_text,
                reason=op.reason,
            )
        )

    # Sort deterministically by source offset and reject overlapping/conflicting spans.
    indexed_spans = sorted(enumerate(matched_spans), key=lambda item: (item[1][0], item[1][1]))
    ordered_ops: list[EditOperation] = []
    ordered_spans: list[tuple[int, int, str]] = []
    prev_end = -1
    for op_idx, span in indexed_spans:
        start, end, adapted_new = span
        if start < prev_end:
            raise PatchValidationError(
                f"Overlapping or conflicting replacement operations detected in '{target_rel_path}'."
            )
        prev_end = end
        ordered_ops.append(normalized_ops[op_idx])
        ordered_spans.append(span)

    parts: list[str] = []
    cursor = 0
    for start, end, adapted_new in ordered_spans:
        parts.append(original_text[cursor:start])
        parts.append(adapted_new)
        cursor = end
    parts.append(original_text[cursor:])
    proposed_text = "".join(parts)

    if contains_private_key_material(proposed_text):
        raise PatchValidationError(
            "Refusing proposal that would introduce private key material."
        )

    bom_prefix = b"\xef\xbb\xbf" if integrity.has_bom else b""
    proposed_bytes = bom_prefix + proposed_text.encode("utf-8")
    if len(proposed_bytes) > limits.max_file_size_bytes:
        raise PatchValidationError(
            f"Proposed file size ({len(proposed_bytes)} bytes) exceeds limit of "
            f"{limits.max_file_size_bytes} bytes."
        )

    sha256_after = hashlib.sha256(proposed_bytes).hexdigest()
    unified_diff, added_lines, removed_lines, diff_truncated = generate_local_unified_diff(
        target_rel_path,
        original_text,
        proposed_text,
        limits=limits,
    )

    change = ProposedFileChange(
        relative_path=target_rel_path,
        integrity=integrity,
        operations=tuple(ordered_ops),
        original_text=original_text,
        proposed_text=proposed_text,
        proposed_bytes=proposed_bytes,
        sha256_after=sha256_after,
        added_lines=added_lines,
        removed_lines=removed_lines,
        unified_diff=unified_diff,
        diff_truncated=diff_truncated,
    )
    if target_rel_path.endswith(".py"):
        validate_python_syntax_ast([change])
    return change


_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")


def validate_python_syntax_ast(changes: Sequence[ProposedFileChange]) -> SyntaxCheckResult:
    """Parse proposed Python file contents using ast.parse without executing any code."""
    checked: list[str] = []
    skipped: list[str] = []
    for change in changes:
        if not change.relative_path.endswith(".py"):
            skipped.append(change.relative_path)
            continue
        try:
            ast.parse(change.proposed_text, filename=change.relative_path)
        except SyntaxError as exc:
            line_info = f" at line {exc.lineno}" if exc.lineno is not None else ""
            raise PatchValidationError(
                f"Python syntax error in proposed '{change.relative_path}'{line_info}: {exc.msg}."
            ) from exc
        checked.append(change.relative_path)

    if checked:
        msg = (
            f"ast.parse syntax check passed for {len(checked)} Python file(s) "
            "(syntax only; does not verify runtime behavior)."
        )
    else:
        msg = "No Python (.py) files in change set; AST syntax check skipped."
    return SyntaxCheckResult(
        checked_files=tuple(checked),
        skipped_files=tuple(skipped),
        passed=True,
        message=msg,
    )


def _extract_top_level_python_defs(source: str, filename: str) -> set[str]:
    """Extract top-level def/async def/class names from Python source via AST."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
    return names


def analyze_cross_file_references(
    repo_root: Path,
    changes: Sequence[ProposedFileChange],
) -> CrossFileImpactReport:
    """Run conservative AST syntax check and bounded literal reference scan."""
    syntax_check = validate_python_syntax_ast(changes)
    target_set = {change.relative_path for change in changes}

    candidate_symbols: list[str] = []
    seen_symbols: set[str] = set()

    for change in changes:
        if change.relative_path.endswith(".py"):
            old_defs = _extract_top_level_python_defs(change.original_text, change.relative_path)
            new_defs = _extract_top_level_python_defs(change.proposed_text, change.relative_path)
            for sym in sorted((old_defs - new_defs) | (new_defs - old_defs)):
                if len(sym) >= 3 and sym not in seen_symbols:
                    seen_symbols.add(sym)
                    candidate_symbols.append(sym)
        for op in change.operations:
            for token in _IDENT_RE.findall(op.old_text):
                if token not in seen_symbols and token not in {
                    "def", "class", "return", "import", "from", "self", "None", "True", "False"
                }:
                    seen_symbols.add(token)
                    candidate_symbols.append(token)
                if len(candidate_symbols) >= 6:
                    break

    referenced_files: list[str] = []
    seen_files: set[str] = set()
    limitations: list[str] = [
        "Bounded literal/AST reference inspection only; not a complete project-wide dependency graph.",
    ]

    searched_symbols = tuple(candidate_symbols[:4])
    for sym in searched_symbols:
        try:
            search_res = search_repository(repo_root, sym, context_lines=0)
        except RepositoryError:
            continue
        for match in search_res.matches:
            if match.relative_path in target_set or match.relative_path in seen_files:
                continue
            seen_files.add(match.relative_path)
            referenced_files.append(match.relative_path)
        if search_res.truncated:
            limitations.append(
                f"Reference search for '{sym}' reached bounded output limits; additional matches may exist."
            )

    return CrossFileImpactReport(
        syntax_check=syntax_check,
        referenced_unmodified_files=tuple(sorted(referenced_files)[:20]),
        searched_symbols=searched_symbols,
        limitations=tuple(limitations),
    )


def build_changeset_changes(
    repo_root: Path,
    operations: Sequence[EditOperation],
    *,
    limits: PatchLimits = DEFAULT_PATCH_LIMITS,
) -> tuple[ProposedFileChange, ...]:
    """Validate a multi-file change set, grouping operations per unique target file."""
    if not operations:
        raise PatchValidationError("Proposal must contain at least one edit operation.")
    if len(operations) > limits.max_operations_per_proposal:
        raise PatchValidationError(
            f"Proposal contains {len(operations)} operations, exceeding limit of "
            f"{limits.max_operations_per_proposal}."
        )

    grouped: dict[str, list[EditOperation]] = {}
    seen_op_keys: set[tuple[str, str]] = set()

    for op in operations:
        norm_path = normalize_relative_edit_path(op.path)
        op_key = (norm_path, op.old_text)
        if op_key in seen_op_keys:
            raise PatchValidationError(
                f"Duplicate operation targeting identical old_text in '{norm_path}'."
            )
        seen_op_keys.add(op_key)
        grouped.setdefault(norm_path, []).append(op)

    if len(grouped) > limits.max_files_per_proposal:
        raise PatchValidationError(
            f"Proposal targets {len(grouped)} files, exceeding maximum of "
            f"{limits.max_files_per_proposal} files per proposal."
        )

    changes: list[ProposedFileChange] = []
    aggregate_bytes = 0
    for file_path, file_ops in grouped.items():
        if len(file_ops) > limits.max_operations_per_file:
            raise PatchValidationError(
                f"Target '{file_path}' has {len(file_ops)} operations, exceeding per-file limit of "
                f"{limits.max_operations_per_file}."
            )
        change = build_proposed_file_change(repo_root, file_ops, limits=limits)
        aggregate_bytes += len(change.proposed_bytes)
        if aggregate_bytes > limits.max_aggregate_resulting_bytes:
            raise PatchValidationError(
                f"Aggregate proposed file size ({aggregate_bytes} bytes) exceeds limit of "
                f"{limits.max_aggregate_resulting_bytes} bytes."
            )
        changes.append(change)

    validate_python_syntax_ast(changes)
    return tuple(changes)


def format_changeset_diff(
    changes: Sequence[ProposedFileChange],
    *,
    limits: PatchLimits = DEFAULT_PATCH_LIMITS,
) -> tuple[str, bool, tuple[str, ...]]:
    """Combine per-file unified diffs under strict aggregate line and character limits."""
    kept_lines: list[str] = []
    truncated_or_omitted: list[str] = []
    truncated = False
    char_count = 0

    for idx, change in enumerate(changes):
        if change.diff_truncated and change.relative_path not in truncated_or_omitted:
            truncated = True
            truncated_or_omitted.append(change.relative_path)

        file_lines = change.unified_diff.splitlines() if change.unified_diff else []
        if not file_lines:
            continue

        if truncated:
            truncated_or_omitted.append(change.relative_path)
            continue

        section_lines = ([""] if idx > 0 and kept_lines else []) + file_lines
        for line in section_lines:
            if len(kept_lines) >= limits.max_diff_lines:
                truncated = True
                if change.relative_path not in truncated_or_omitted:
                    truncated_or_omitted.append(change.relative_path)
                break
            next_cost = len(line) + (1 if kept_lines else 0)
            if char_count + next_cost > limits.max_diff_chars:
                truncated = True
                if change.relative_path not in truncated_or_omitted:
                    truncated_or_omitted.append(change.relative_path)
                break
            kept_lines.append(line)
            char_count += next_cost

    if truncated:
        omitted_info = ", ".join(dict.fromkeys(truncated_or_omitted)) or "later sections"
        kept_lines.append(
            f"... [combined diff preview truncated at {len(kept_lines)} lines / {char_count} chars; "
            f"affected/omitted files: {omitted_info}]"
        )

    return "\n".join(kept_lines), truncated, tuple(dict.fromkeys(truncated_or_omitted))


def _verify_file_identity(current: FileIntegrity, expected: FileIntegrity) -> None:
    """Verify platform file identity, attributes, and permissions have not unexpectedly changed."""
    if expected.st_dev is not None and current.st_dev != expected.st_dev:
        raise StaleProposalError(
            f"Target file '{expected.relative_path}' device ID changed since proposal creation."
        )
    if expected.st_ino is not None and current.st_ino != expected.st_ino:
        raise StaleProposalError(
            f"Target file '{expected.relative_path}' inode/file ID changed since proposal creation."
        )
    if expected.st_nlink is not None and current.st_nlink != expected.st_nlink:
        raise StaleProposalError(
            f"Target file '{expected.relative_path}' hard-link count changed since proposal creation."
        )
    if (
        expected.st_file_attributes is not None
        and current.st_file_attributes != expected.st_file_attributes
    ):
        raise StaleProposalError(
            f"Target file '{expected.relative_path}' attributes changed since proposal creation."
        )
    if expected.mode is not None and current.mode != expected.mode:
        raise StaleProposalError(
            f"Target file '{expected.relative_path}' permissions/mode changed since proposal creation."
        )


def revalidate_proposed_change(
    repo_root: Path,
    change: ProposedFileChange,
    *,
    limits: PatchLimits = DEFAULT_PATCH_LIMITS,
) -> tuple[bytes, int]:
    """Revalidate target file integrity, identity, staleness, and recomputed hash before write."""
    current_integrity, _ = validate_editable_file(
        repo_root,
        change.relative_path,
        limits=limits,
    )

    if current_integrity.resolved_path != change.integrity.resolved_path:
        raise StaleProposalError(
            f"Target path '{change.relative_path}' resolved to a different location than when proposed."
        )

    _verify_file_identity(current_integrity, change.integrity)

    if (
        current_integrity.sha256_before != change.integrity.sha256_before
        or current_integrity.size_bytes_before != change.integrity.size_bytes_before
    ):
        raise StaleProposalError(
            f"Target file '{change.relative_path}' changed on disk since the proposal was created."
        )

    if (
        current_integrity.encoding != change.integrity.encoding
        or current_integrity.has_bom != change.integrity.has_bom
        or current_integrity.newline_style != change.integrity.newline_style
        or current_integrity.ended_with_newline != change.integrity.ended_with_newline
    ):
        raise StaleProposalError(
            f"Target file '{change.relative_path}' encoding or newline style changed since proposal."
        )

    recomputed = build_proposed_file_change(
        repo_root,
        change.operations,
        limits=limits,
    )
    if recomputed.sha256_after != change.sha256_after:
        raise StaleProposalError(
            f"Recomputed patch hash for '{change.relative_path}' no longer matches the reviewed proposal."
        )

    try:
        original_bytes = current_integrity.resolved_path.read_bytes()
        mode = stat.S_IMODE(os.lstat(current_integrity.resolved_path).st_mode)
    except OSError as exc:
        raise PatchValidationError(
            f"Unable to capture original bytes/mode for '{change.relative_path}'."
        ) from exc

    if hashlib.sha256(original_bytes).hexdigest() != change.integrity.sha256_before:
        raise StaleProposalError(
            f"Target file '{change.relative_path}' changed during pre-apply validation."
        )

    return original_bytes, mode


def _create_verified_temp_file(
    target_path: Path,
    payload: bytes,
    expected_sha256: str,
    mode: int,
    *,
    temp_tracker: Optional[list[Optional[Path]]] = None,
) -> Path:
    """Write payload to a unique same-directory temp file, fsync, chmod, and verify its hash."""
    parent_dir = target_path.parent
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(parent_dir),
            prefix=".devpilot_tmp_",
            suffix=".patch",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            if temp_tracker is not None:
                temp_tracker.append(tmp_path)
            handle.write(payload)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass

        try:
            os.chmod(tmp_path, mode)
        except OSError:
            pass

        written = tmp_path.read_bytes()
        if hashlib.sha256(written).hexdigest() != expected_sha256:
            raise OSError(f"Prepared temporary file hash mismatch for '{target_path.name}'.")

        verified_path = tmp_path
        tmp_path = None
        return verified_path
    finally:
        if temp_tracker is None and tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _cleanup_temp_paths(temp_paths: Sequence[Optional[Path]]) -> tuple[str, ...]:
    """Remove any leftover temporary files on all exit paths and report any that remain."""
    leftover: list[str] = []
    seen: set[str] = set()
    for tmp_path in temp_paths:
        if tmp_path is None:
            continue
        key = str(tmp_path)
        if key in seen:
            continue
        seen.add(key)
        if not tmp_path.exists():
            continue
        try:
            tmp_path.unlink()
        except OSError:
            if tmp_path.exists():
                leftover.append(key)
    return tuple(leftover)


def _atomic_write_same_dir(
    target_path: Path,
    payload: bytes,
    mode: int,
) -> None:
    """Write payload to a same-directory temp file and replace target_path atomically."""
    expected_sha = hashlib.sha256(payload).hexdigest()
    tmp_path: Optional[Path] = None
    try:
        tmp_path = _create_verified_temp_file(target_path, payload, expected_sha, mode)
        if _is_reparse_or_symlink(target_path):
            raise PatchValidationError(
                f"Target '{target_path.name}' became a symlink or reparse point before replace."
            )
        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        leftover = _cleanup_temp_paths([tmp_path])
        if leftover:
            raise OSError(f"Unable to remove temporary file(s): {', '.join(leftover)}")


def _dedupe_paths(*groups: Sequence[str]) -> tuple[str, ...]:
    """Combine path sequences while preserving order and removing duplicates."""
    seen: set[str] = set()
    ordered: list[str] = []
    for group in groups:
        for item in group:
            if item and item not in seen:
                seen.add(item)
                ordered.append(item)
    return tuple(ordered)


def _verify_target_before_replace(repo_root: Path, change: ProposedFileChange) -> None:
    """Revalidate canonical path, type, platform identity, and original SHA-256 before replace."""
    target_path = change.integrity.resolved_path
    try:
        resolved_root = repo_root.resolve(strict=True)
        resolved_target = resolve_repo_path(resolved_root, change.relative_path)
    except (OSError, RepositoryError) as exc:
        raise StaleProposalError(
            f"Target path '{change.relative_path}' could not be safely resolved: {exc}"
        ) from exc

    if resolved_target != target_path:
        raise StaleProposalError(
            f"Target path '{change.relative_path}' resolved to a different location than when proposed."
        )
    if _is_reparse_or_symlink(target_path):
        raise StaleProposalError(
            f"Target '{change.relative_path}' became a symlink or reparse point."
        )
    lstat = os.lstat(target_path)
    if not stat.S_ISREG(lstat.st_mode):
        raise StaleProposalError(
            f"Target '{change.relative_path}' is no longer a regular file."
        )
    current_identity = FileIntegrity(
        relative_path=change.relative_path,
        resolved_path=target_path,
        sha256_before=change.integrity.sha256_before,
        size_bytes_before=lstat.st_size,
        encoding=change.integrity.encoding,
        has_bom=change.integrity.has_bom,
        newline_style=change.integrity.newline_style,
        ended_with_newline=change.integrity.ended_with_newline,
        st_dev=getattr(lstat, "st_dev", None),
        st_ino=getattr(lstat, "st_ino", None),
        st_nlink=getattr(lstat, "st_nlink", None),
        st_file_attributes=getattr(lstat, "st_file_attributes", None),
        mode=stat.S_IMODE(lstat.st_mode),
    )
    _verify_file_identity(current_identity, change.integrity)
    if lstat.st_size != change.integrity.size_bytes_before:
        raise StaleProposalError(
            f"Target file '{change.relative_path}' size changed before replacement."
        )
    current_bytes = target_path.read_bytes()
    if hashlib.sha256(current_bytes).hexdigest() != change.integrity.sha256_before:
        raise StaleProposalError(
            f"Target file '{change.relative_path}' changed immediately before replacement."
        )


def _restore_single_target_safely(
    repo_root: Path,
    change: ProposedFileChange,
    original_bytes: bytes,
    mode: int,
    leftover_tracker: list[str],
) -> bool:
    """Safely prepare, recheck target proposed hash, restore original, and verify original hash."""
    target_path = change.integrity.resolved_path
    rb_temps: list[Optional[Path]] = []
    try:
        _create_verified_temp_file(
            target_path,
            original_bytes,
            change.integrity.sha256_before,
            mode,
            temp_tracker=rb_temps,
        )
        rb_tmp = rb_temps[0]
        assert rb_tmp is not None

        # Best-effort last-moment recheck immediately before rollback os.replace:
        # confirm path confinement, non-symlink/regular file, and proposed SHA-256.
        resolved_root = repo_root.resolve(strict=True)
        resolved_target = resolve_repo_path(resolved_root, change.relative_path)
        if resolved_target != target_path or _is_reparse_or_symlink(target_path):
            return False
        lstat = os.lstat(target_path)
        if not stat.S_ISREG(lstat.st_mode):
            return False
        pre_replace_sha = hashlib.sha256(target_path.read_bytes()).hexdigest()
        if pre_replace_sha != change.sha256_after:
            return False

        os.replace(rb_tmp, target_path)
        rb_temps[0] = None

        verify_bytes = target_path.read_bytes()
        return hashlib.sha256(verify_bytes).hexdigest() == change.integrity.sha256_before
    except (Exception, KeyboardInterrupt):
        return False
    finally:
        leftover_tracker.extend(_cleanup_temp_paths(rb_temps))


def _recover_transaction_targets(
    repo_root: Path,
    candidate_entries: Sequence[tuple[ProposedFileChange, bytes, int]],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Hash-aware reverse-order recovery shared by ordinary failures and KeyboardInterrupt.

    Policy per target:
    - current SHA-256 == sha256_before: original content intact; leave untouched.
    - current SHA-256 == sha256_after: this proposal's replacement is present; prepare rollback
      temp, recheck current hash immediately before os.replace, restore, and verify sha256_before.
    - current SHA-256 matches neither, target is symlink/non-regular, or unreadable: mark
      uncertain and never overwrite.
    """
    identified_changed: list[str] = []
    restored: list[str] = []
    uncertain: list[str] = []
    leftover_tracker: list[str] = []

    for change, original_bytes, mode in reversed(candidate_entries):
        target_path = change.integrity.resolved_path
        try:
            resolved_root = repo_root.resolve(strict=True)
            resolved_target = resolve_repo_path(resolved_root, change.relative_path)
            if resolved_target != target_path or _is_reparse_or_symlink(target_path):
                uncertain.append(change.relative_path)
                continue
            lstat = os.lstat(target_path)
            if not stat.S_ISREG(lstat.st_mode):
                uncertain.append(change.relative_path)
                continue
            current_bytes = target_path.read_bytes()
            current_sha = hashlib.sha256(current_bytes).hexdigest()
        except (Exception, KeyboardInterrupt):
            uncertain.append(change.relative_path)
            continue

        if current_sha == change.integrity.sha256_before:
            continue

        if current_sha != change.sha256_after:
            uncertain.append(change.relative_path)
            continue

        identified_changed.append(change.relative_path)
        if _restore_single_target_safely(
            repo_root,
            change,
            original_bytes,
            mode,
            leftover_tracker,
        ):
            restored.append(change.relative_path)
        else:
            uncertain.append(change.relative_path)

    changed_forward = tuple(
        c.relative_path
        for c, _, _ in candidate_entries
        if c.relative_path in set(identified_changed)
    )
    return changed_forward, tuple(restored), tuple(uncertain), _dedupe_paths(leftover_tracker)


def apply_proposed_changes(
    repo_root: Path,
    proposal_id: str,
    changes: Sequence[ProposedFileChange],
    *,
    limits: PatchLimits = DEFAULT_PATCH_LIMITS,
) -> PatchApplyResult:
    """Execute bounded multi-file prepare, revalidate, replace, verify, and recovery sequence.

    Note: Standard filesystems do not provide an indivisible multi-file commit across
    separate files. This routine prepares and verifies every temporary file before
    replacing any original, revalidates each target immediately before its own replace,
    verifies each resulting file hash, and applies unified hash-aware reverse-order
    recovery on failure or KeyboardInterrupt, but cannot prevent partial state on abrupt
    process termination (e.g. SIGKILL), power loss, or concurrent writes between the final
    check and os.replace.
    """
    if not changes:
        raise PatchValidationError("Cannot apply an empty proposal.")
    if len(changes) > limits.max_files_per_proposal:
        raise PatchValidationError(
            f"Proposal targets {len(changes)} files, exceeding maximum of "
            f"{limits.max_files_per_proposal} files."
        )

    seen_paths = [change.relative_path for change in changes]
    if len(set(seen_paths)) != len(seen_paths):
        raise PatchValidationError("Cannot apply proposal with duplicate target paths.")

    aggregate_bytes = sum(len(change.proposed_bytes) for change in changes)
    if aggregate_bytes > limits.max_aggregate_resulting_bytes:
        raise PatchValidationError(
            f"Aggregate proposed file size ({aggregate_bytes} bytes) exceeds limit of "
            f"{limits.max_aggregate_resulting_bytes} bytes."
        )

    # PREPARE PHASE 1: Revalidate every target and capture original bytes/metadata in memory.
    validated_entries: list[tuple[ProposedFileChange, bytes, int]] = []
    try:
        for change in changes:
            original_bytes, mode = revalidate_proposed_change(
                repo_root,
                change,
                limits=limits,
            )
            validated_entries.append((change, original_bytes, mode))
    except KeyboardInterrupt as exc:
        raise PatchApplicationError(
            "Operation interrupted during pre-apply validation before any files were modified.",
            status="interrupted_before_write",
            changed_files=(),
            restored_files=(),
            uncertain_files=(),
            leftover_temp_files=(),
            rollback_attempted=False,
            rollback_succeeded=False,
            interrupted=True,
        ) from exc

    # PREPARE PHASE 2: Write, fsync, chmod, and verify all same-directory temp files.
    prepared_temp_paths: list[Optional[Path]] = []
    try:
        for change, _, mode in validated_entries:
            _create_verified_temp_file(
                change.integrity.resolved_path,
                change.proposed_bytes,
                change.sha256_after,
                mode,
                temp_tracker=prepared_temp_paths,
            )
    except KeyboardInterrupt as exc:
        leftovers = _cleanup_temp_paths(prepared_temp_paths)
        raise PatchApplicationError(
            "Operation interrupted during preparation before modifying any original files.",
            status="interrupted_before_write",
            changed_files=(),
            restored_files=(),
            uncertain_files=(),
            leftover_temp_files=leftovers,
            rollback_attempted=False,
            rollback_succeeded=False,
            interrupted=True,
        ) from exc
    except Exception as exc:
        leftovers = _cleanup_temp_paths(prepared_temp_paths)
        raise PatchApplicationError(
            f"Preparation failed before modifying any files: {exc}",
            status="aborted_before_write",
            changed_files=(),
            restored_files=(),
            uncertain_files=(),
            leftover_temp_files=leftovers,
            rollback_attempted=False,
            rollback_succeeded=False,
        ) from exc

    # FINAL PRE-REPLACE REVALIDATION: Confirm all original files did not change during prep.
    try:
        for change, _, _ in validated_entries:
            _verify_target_before_replace(repo_root, change)
    except KeyboardInterrupt as exc:
        leftovers = _cleanup_temp_paths(prepared_temp_paths)
        raise PatchApplicationError(
            "Operation interrupted during final pre-replacement validation before modifying any files.",
            status="interrupted_before_write",
            changed_files=(),
            restored_files=(),
            uncertain_files=(),
            leftover_temp_files=leftovers,
            rollback_attempted=False,
            rollback_succeeded=False,
            interrupted=True,
        ) from exc
    except StaleProposalError as exc:
        leftovers = _cleanup_temp_paths(prepared_temp_paths)
        if leftovers:
            raise StaleProposalError(
                f"{exc} Leftover temporary file(s) could not be removed: {', '.join(leftovers)}.",
                leftover_temp_files=leftovers,
            ) from exc
        raise
    except Exception as exc:
        leftovers = _cleanup_temp_paths(prepared_temp_paths)
        raise PatchApplicationError(
            f"Final pre-replacement check failed before modifying any files: {exc}",
            status="aborted_before_write",
            changed_files=(),
            restored_files=(),
            uncertain_files=(),
            leftover_temp_files=leftovers,
            rollback_attempted=False,
            rollback_succeeded=False,
        ) from exc

    # REPLACEMENT PHASE: Per-target revalidation, replace in deterministic order, verify SHA-256.
    applied_records: list[tuple[ProposedFileChange, bytes, int]] = []
    outcomes: list[FileApplyOutcome] = []

    try:
        for idx, (change, original_bytes, mode) in enumerate(validated_entries):
            target_path = change.integrity.resolved_path
            tmp_path = prepared_temp_paths[idx]
            assert tmp_path is not None

            try:
                _verify_target_before_replace(repo_root, change)
                os.replace(tmp_path, target_path)
                prepared_temp_paths[idx] = None
            except KeyboardInterrupt as exc:
                prep_leftovers = _cleanup_temp_paths(prepared_temp_paths)
                changed, restored, uncertain, rb_leftovers = _recover_transaction_targets(
                    repo_root,
                    validated_entries[: idx + 1],
                )
                all_leftovers = _dedupe_paths(prep_leftovers, rb_leftovers)
                if not changed and not uncertain:
                    raise PatchApplicationError(
                        f"Operation interrupted before replacing '{change.relative_path}'; no original files were modified.",
                        status="interrupted_before_write",
                        changed_files=(),
                        restored_files=(),
                        uncertain_files=(),
                        leftover_temp_files=all_leftovers,
                        rollback_attempted=False,
                        rollback_succeeded=False,
                        interrupted=True,
                    ) from exc

                rb_ok = bool(changed) and not uncertain and len(restored) == len(changed)
                raise PatchApplicationError(
                    f"Operation interrupted during replacement of '{change.relative_path}'.",
                    status="interrupted_rolled_back" if rb_ok else "interrupted_rollback_incomplete",
                    changed_files=changed,
                    restored_files=restored,
                    uncertain_files=uncertain,
                    leftover_temp_files=all_leftovers,
                    rollback_attempted=bool(changed),
                    rollback_succeeded=rb_ok,
                    interrupted=True,
                ) from exc
            except StaleProposalError as exc:
                prep_leftovers = _cleanup_temp_paths(prepared_temp_paths)
                if not applied_records:
                    if prep_leftovers:
                        raise StaleProposalError(
                            f"{exc} Leftover temporary file(s) could not be removed: {', '.join(prep_leftovers)}.",
                            leftover_temp_files=prep_leftovers,
                        ) from exc
                    raise

                changed, restored, uncertain, rb_leftovers = _recover_transaction_targets(
                    repo_root,
                    validated_entries[:idx],
                )
                # Preserve the externally modified target without overwriting it, and report it uncertain.
                combined_uncertain = _dedupe_paths(uncertain, (change.relative_path,))
                all_leftovers = _dedupe_paths(prep_leftovers, rb_leftovers)
                raise PatchApplicationError(
                    f"Target '{change.relative_path}' changed externally before replacement and was left untouched: {exc}",
                    status="failed_rollback_incomplete",
                    changed_files=changed,
                    restored_files=restored,
                    uncertain_files=combined_uncertain,
                    leftover_temp_files=all_leftovers,
                    rollback_attempted=bool(changed),
                    rollback_succeeded=False,
                ) from exc
            except Exception as exc:
                prep_leftovers = _cleanup_temp_paths(prepared_temp_paths)
                if not applied_records:
                    # Check whether the target itself remained untouched or was modified before error.
                    changed, restored, uncertain, rb_leftovers = _recover_transaction_targets(
                        repo_root,
                        validated_entries[: idx + 1],
                    )
                    all_leftovers = _dedupe_paths(prep_leftovers, rb_leftovers)
                    if not changed and not uncertain:
                        raise PatchApplicationError(
                            f"Failed to replace '{change.relative_path}' before any originals changed: {exc}",
                            status="aborted_before_write",
                            changed_files=(),
                            restored_files=(),
                            uncertain_files=(),
                            leftover_temp_files=all_leftovers,
                            rollback_attempted=False,
                            rollback_succeeded=False,
                        ) from exc
                    rb_ok = bool(changed) and not uncertain and len(restored) == len(changed)
                    raise PatchApplicationError(
                        f"Failed during replacement of '{change.relative_path}': {exc}",
                        status="failed_rolled_back" if rb_ok else "failed_rollback_incomplete",
                        changed_files=changed,
                        restored_files=restored,
                        uncertain_files=uncertain,
                        leftover_temp_files=all_leftovers,
                        rollback_attempted=bool(changed),
                        rollback_succeeded=rb_ok,
                    ) from exc

                changed, restored, uncertain, rb_leftovers = _recover_transaction_targets(
                    repo_root,
                    validated_entries[: idx + 1],
                )
                all_leftovers = _dedupe_paths(prep_leftovers, rb_leftovers)
                rb_ok = bool(changed) and not uncertain and len(restored) == len(changed)
                raise PatchApplicationError(
                    f"Failed to replace '{change.relative_path}': {exc}",
                    status="failed_rolled_back" if rb_ok else "failed_rollback_incomplete",
                    changed_files=changed,
                    restored_files=restored,
                    uncertain_files=uncertain,
                    leftover_temp_files=all_leftovers,
                    rollback_attempted=bool(changed),
                    rollback_succeeded=rb_ok,
                ) from exc

            applied_records.append((change, original_bytes, mode))

            try:
                if _is_reparse_or_symlink(target_path):
                    raise OSError("Target became a symlink or reparse point after write.")
                written_bytes = target_path.read_bytes()
                actual_sha = hashlib.sha256(written_bytes).hexdigest()
            except KeyboardInterrupt as exc:
                prep_leftovers = _cleanup_temp_paths(prepared_temp_paths)
                changed, restored, uncertain, rb_leftovers = _recover_transaction_targets(
                    repo_root,
                    validated_entries[: idx + 1],
                )
                all_leftovers = _dedupe_paths(prep_leftovers, rb_leftovers)
                rb_ok = bool(changed) and not uncertain and len(restored) == len(changed)
                raise PatchApplicationError(
                    f"Operation interrupted while verifying '{change.relative_path}'.",
                    status="interrupted_rolled_back" if rb_ok else "interrupted_rollback_incomplete",
                    changed_files=changed,
                    restored_files=restored,
                    uncertain_files=uncertain,
                    leftover_temp_files=all_leftovers,
                    rollback_attempted=bool(changed),
                    rollback_succeeded=rb_ok,
                    interrupted=True,
                ) from exc
            except OSError as exc:
                prep_leftovers = _cleanup_temp_paths(prepared_temp_paths)
                changed, restored, uncertain, rb_leftovers = _recover_transaction_targets(
                    repo_root,
                    validated_entries[: idx + 1],
                )
                all_leftovers = _dedupe_paths(prep_leftovers, rb_leftovers)
                rb_ok = bool(changed) and not uncertain and len(restored) == len(changed)
                raise PatchApplicationError(
                    f"Post-write read verification failed for '{change.relative_path}': {exc}",
                    status="failed_rolled_back" if rb_ok else "failed_rollback_incomplete",
                    changed_files=changed,
                    restored_files=restored,
                    uncertain_files=uncertain,
                    leftover_temp_files=all_leftovers,
                    rollback_attempted=bool(changed),
                    rollback_succeeded=rb_ok,
                ) from exc

            if actual_sha != change.sha256_after:
                prep_leftovers = _cleanup_temp_paths(prepared_temp_paths)
                changed, restored, uncertain, rb_leftovers = _recover_transaction_targets(
                    repo_root,
                    validated_entries[: idx + 1],
                )
                all_leftovers = _dedupe_paths(prep_leftovers, rb_leftovers)
                rb_ok = bool(changed) and not uncertain and len(restored) == len(changed)
                raise PatchApplicationError(
                    f"Post-write SHA-256 mismatch for '{change.relative_path}' "
                    f"(expected {change.sha256_after[:12]}, got {actual_sha[:12]}).",
                    status="failed_rolled_back" if rb_ok else "failed_rollback_incomplete",
                    changed_files=changed,
                    restored_files=restored,
                    uncertain_files=uncertain,
                    leftover_temp_files=all_leftovers,
                    rollback_attempted=bool(changed),
                    rollback_succeeded=rb_ok,
                )

            outcomes.append(
                FileApplyOutcome(
                    relative_path=change.relative_path,
                    sha256_before=change.integrity.sha256_before,
                    sha256_after=actual_sha,
                    size_bytes_after=len(written_bytes),
                    added_lines=change.added_lines,
                    removed_lines=change.removed_lines,
                )
            )
    except KeyboardInterrupt as exc:
        prep_leftovers = _cleanup_temp_paths(prepared_temp_paths)
        changed, restored, uncertain, rb_leftovers = _recover_transaction_targets(
            repo_root,
            validated_entries,
        )
        all_leftovers = _dedupe_paths(prep_leftovers, rb_leftovers)
        if not changed and not uncertain:
            raise PatchApplicationError(
                "Operation interrupted during replacement before any original files were modified.",
                status="interrupted_before_write",
                changed_files=(),
                restored_files=(),
                uncertain_files=(),
                leftover_temp_files=all_leftovers,
                rollback_attempted=False,
                rollback_succeeded=False,
                interrupted=True,
            ) from exc
        rb_ok = bool(changed) and not uncertain and len(restored) == len(changed)
        raise PatchApplicationError(
            "Operation interrupted during multi-file replacement.",
            status="interrupted_rolled_back" if rb_ok else "interrupted_rollback_incomplete",
            changed_files=changed,
            restored_files=restored,
            uncertain_files=uncertain,
            leftover_temp_files=all_leftovers,
            rollback_attempted=bool(changed),
            rollback_succeeded=rb_ok,
            interrupted=True,
        ) from exc
    finally:
        final_leftovers = _cleanup_temp_paths(prepared_temp_paths)

    return PatchApplyResult(
        proposal_id=proposal_id,
        outcomes=tuple(outcomes),
        status="succeeded",
        leftover_temp_files=final_leftovers,
    )
