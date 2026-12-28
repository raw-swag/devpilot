"""Local deterministic patch validation, diff generation, and safe file application."""

from __future__ import annotations

import difflib
import hashlib
import os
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


class PatchApplicationError(RuntimeError):
    """Raised when applying a validated patch fails on disk or post-write verification."""

    def __init__(
        self,
        message: str,
        *,
        changed_files: tuple[str, ...] = (),
        rollback_attempted: bool = False,
        rollback_succeeded: bool = False,
    ) -> None:
        super().__init__(message)
        self.changed_files = changed_files
        self.rollback_attempted = rollback_attempted
        self.rollback_succeeded = rollback_succeeded


@dataclass(frozen=True)
class PatchLimits:
    """Strict bounds for structured edit proposals, diffs, and target files."""

    max_files_per_proposal: int = 1
    max_operations_per_proposal: int = 8
    max_old_text_chars: int = 4_000
    max_new_text_chars: int = 6_000
    max_total_proposal_chars: int = 12_000
    max_file_size_bytes: int = DEFAULT_LIMITS.max_file_size_bytes
    max_diff_chars: int = 10_000
    max_diff_lines: int = 300
    max_model_response_chars: int = 24_000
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
    if len(operations) > limits.max_operations_per_proposal:
        raise PatchValidationError(
            f"Proposal contains {len(operations)} operations, exceeding limit of "
            f"{limits.max_operations_per_proposal}."
        )

    normalized_paths = {normalize_relative_edit_path(op.path) for op in operations}
    if len(normalized_paths) > limits.max_files_per_proposal:
        raise PatchValidationError(
            f"Task 06 supports editing at most {limits.max_files_per_proposal} file per proposal "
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

    return ProposedFileChange(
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


def revalidate_proposed_change(
    repo_root: Path,
    change: ProposedFileChange,
    *,
    limits: PatchLimits = DEFAULT_PATCH_LIMITS,
) -> tuple[bytes, int]:
    """Revalidate target file integrity, staleness, and recomputed hash before write."""
    current_integrity, _ = validate_editable_file(
        repo_root,
        change.relative_path,
        limits=limits,
    )

    if current_integrity.resolved_path != change.integrity.resolved_path:
        raise StaleProposalError(
            f"Target path '{change.relative_path}' resolved to a different location than when proposed."
        )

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


def _atomic_write_same_dir(
    target_path: Path,
    payload: bytes,
    mode: int,
) -> None:
    """Write payload to a same-directory temp file and replace target_path atomically."""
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

        if _is_reparse_or_symlink(target_path):
            raise PatchValidationError(
                f"Target '{target_path.name}' became a symlink or reparse point before replace."
            )

        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def apply_proposed_changes(
    repo_root: Path,
    proposal_id: str,
    changes: Sequence[ProposedFileChange],
    *,
    limits: PatchLimits = DEFAULT_PATCH_LIMITS,
) -> PatchApplyResult:
    """Revalidate all targets, apply atomically, and verify post-write SHA-256 hashes."""
    if not changes:
        raise PatchValidationError("Cannot apply an empty proposal.")
    if len(changes) > limits.max_files_per_proposal:
        raise PatchValidationError(
            f"Task 06 supports applying at most {limits.max_files_per_proposal} file per proposal."
        )

    # Phase 1: Revalidate every target and capture original bytes before any write.
    prepared: list[tuple[ProposedFileChange, bytes, int]] = []
    for change in changes:
        original_bytes, mode = revalidate_proposed_change(
            repo_root,
            change,
            limits=limits,
        )
        prepared.append((change, original_bytes, mode))

    # Phase 2: Atomic replacement and post-write verification.
    applied_records: list[tuple[ProposedFileChange, bytes, int]] = []
    outcomes: list[FileApplyOutcome] = []

    for change, original_bytes, mode in prepared:
        target_path = change.integrity.resolved_path
        try:
            _atomic_write_same_dir(target_path, change.proposed_bytes, mode)
        except Exception as exc:
            rollback_ok = False
            rollback_attempted = bool(applied_records)
            if rollback_attempted:
                rollback_ok = _rollback_applied_files(applied_records)
            raise PatchApplicationError(
                f"Failed to write '{change.relative_path}': {exc}",
                changed_files=tuple(item[0].relative_path for item in applied_records),
                rollback_attempted=rollback_attempted,
                rollback_succeeded=rollback_ok,
            ) from exc

        applied_records.append((change, original_bytes, mode))

        # Post-write integrity verification: re-read from disk and verify SHA-256.
        try:
            if _is_reparse_or_symlink(target_path):
                raise OSError("Target became a symlink or reparse point after write.")
            written_bytes = target_path.read_bytes()
            actual_sha = hashlib.sha256(written_bytes).hexdigest()
        except OSError as exc:
            rollback_ok = _rollback_applied_files(applied_records)
            raise PatchApplicationError(
                f"Post-write read verification failed for '{change.relative_path}': {exc}",
                changed_files=(change.relative_path,),
                rollback_attempted=True,
                rollback_succeeded=rollback_ok,
            ) from exc

        if actual_sha != change.sha256_after:
            rollback_ok = _rollback_applied_files(applied_records)
            raise PatchApplicationError(
                f"Post-write SHA-256 mismatch for '{change.relative_path}' "
                f"(expected {change.sha256_after[:12]}, got {actual_sha[:12]}).",
                changed_files=tuple(item[0].relative_path for item in applied_records),
                rollback_attempted=True,
                rollback_succeeded=rollback_ok,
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

    return PatchApplyResult(
        proposal_id=proposal_id,
        outcomes=tuple(outcomes),
    )


def _rollback_applied_files(
    applied_records: Sequence[tuple[ProposedFileChange, bytes, int]],
) -> bool:
    """Best-effort rollback of applied files to their captured original bytes."""
    all_ok = True
    for change, original_bytes, mode in reversed(applied_records):
        target_path = change.integrity.resolved_path
        try:
            _atomic_write_same_dir(target_path, original_bytes, mode)
            verify = target_path.read_bytes()
            if hashlib.sha256(verify).hexdigest() != change.integrity.sha256_before:
                all_ok = False
        except Exception:
            all_ok = False
    return all_ok
