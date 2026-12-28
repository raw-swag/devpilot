"""Repository root validation, path confinement, and secret/binary filtering."""

from __future__ import annotations

import fnmatch
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PRIVATE_KEY_MARKERS = (
    "-----BEGIN RSA PRIVATE KEY-----",
    "-----BEGIN OPENSSH PRIVATE KEY-----",
    "-----BEGIN EC PRIVATE KEY-----",
    "-----BEGIN PRIVATE KEY-----",
    "-----BEGIN ENCRYPTED PRIVATE KEY-----",
    "-----BEGIN DSA PRIVATE KEY-----",
    "-----BEGIN PGP PRIVATE KEY BLOCK-----",
)

EXCLUDED_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        ".env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "dist",
        "build",
        ".eggs",
        "target",
        ".idea",
        ".vscode",
        ".next",
        ".nuxt",
        "coverage",
        "htmlcov",
    }
)

EXCLUDED_DIR_SUFFIXES = (".egg-info",)

SENSITIVE_EXACT_NAMES = frozenset(
    {
        ".env",
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".htpasswd",
        ".git-credentials",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "kubeconfig",
        "credentials.json",
        "credentials.yaml",
        "credentials.yml",
        "credentials.toml",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
        "secrets.ini",
        "secrets.txt",
    }
)

SENSITIVE_EXTENSIONS = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".keystore",
        ".crt",
        ".cer",
        ".der",
        ".p7b",
        ".kdbx",
    }
)

BINARY_OR_LOCK_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".webp",
        ".ico",
        ".svg",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".whl",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".bin",
        ".pyc",
        ".pyo",
        ".pyd",
        ".class",
        ".jar",
        ".war",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".otf",
        ".mp3",
        ".mp4",
        ".wav",
        ".avi",
        ".mov",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".lock",
    }
)

GENERATED_FILENAMES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "cargo.lock",
        "composer.lock",
        "desktop.ini",
        "thumbs.db",
        ".ds_store",
    }
)


class RepositoryError(RuntimeError):
    """Raised when repository inspection or path validation fails safely."""


@dataclass(frozen=True)
class RepositoryRoot:
    """Validated repository root metadata."""

    path: Path
    is_git_repo: bool


@dataclass(frozen=True)
class GitIgnoreRule:
    """Single parsed .gitignore rule."""

    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool


def is_within_root(root: Path, candidate: Path) -> bool:
    """Return True if candidate resolves strictly within root (or equals root)."""
    try:
        resolved_root = root.resolve(strict=True)
        resolved_candidate = candidate.resolve(strict=True)
    except OSError:
        return False

    try:
        resolved_candidate.relative_to(resolved_root)
        return True
    except ValueError:
        return False


def resolve_repo_path(root: Path, target: str | Path) -> Path:
    """Resolve a relative or in-root path safely, preventing traversal and symlink escapes."""
    raw = str(target)
    if not raw.strip() or "\x00" in raw:
        raise RepositoryError("Invalid repository file path.")

    resolved_root = root.resolve(strict=True)
    candidate = Path(target)
    joined = candidate if candidate.is_absolute() else (resolved_root / candidate)

    # Reject any symlink component or final resolution that leaves resolved_root.
    try:
        resolved = joined.resolve(strict=True)
    except OSError as exc:
        raise RepositoryError(f"Path not found or inaccessible: {target}") from exc

    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise RepositoryError(
            f"Access denied: '{target}' resolves outside the repository root."
        ) from exc

    return resolved


def _detect_git_toplevel(directory: Path) -> Optional[Path]:
    """Return Git top-level directory for directory if Git is available, else None."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(directory),
            capture_output=True,
            text=True,
            timeout=3.0,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0:
        return None
    output = proc.stdout.strip()
    if not output:
        return None
    try:
        return Path(output).resolve(strict=True)
    except OSError:
        return None


def resolve_repository_root(explicit_path: Optional[Path] = None) -> RepositoryRoot:
    """Validate and return the repository root.

    - When ``explicit_path`` is provided, validate it directly without switching to
      parent directories.
    - When ``explicit_path`` is None, start from the current working directory and
      use the Git top-level root if available; otherwise use the current working
      directory itself.
    """
    base = explicit_path if explicit_path is not None else Path.cwd()
    try:
        resolved = base.resolve(strict=True)
    except OSError as exc:
        raise RepositoryError(
            f"Repository path does not exist or is inaccessible: {base}"
        ) from exc

    if not resolved.is_dir():
        raise RepositoryError(f"Repository path is not a directory: {resolved}")

    # Verify the directory can actually be listed.
    try:
        with os.scandir(resolved):
            pass
    except OSError as exc:
        raise RepositoryError(
            f"Repository directory is not readable: {resolved}"
        ) from exc

    git_top = _detect_git_toplevel(resolved)
    if explicit_path is None and git_top is not None and git_top.is_dir():
        return RepositoryRoot(path=git_top, is_git_repo=True)

    is_git = (resolved / ".git").exists() or (git_top is not None)
    return RepositoryRoot(path=resolved, is_git_repo=is_git)


def is_excluded_dir_name(name: str) -> bool:
    """Return True if a directory name should always be skipped."""
    lowered = name.lower()
    if lowered in EXCLUDED_DIR_NAMES:
        return True
    return any(lowered.endswith(suffix) for suffix in EXCLUDED_DIR_SUFFIXES)


def is_sensitive_path(relative_path: str | Path) -> bool:
    """Return True if a relative path matches known credential/secret file rules."""
    path = Path(relative_path)
    name_lower = path.name.lower()

    if name_lower == ".env" or (
        name_lower.startswith(".env.") and name_lower != ".env.example"
    ):
        return True

    if name_lower in SENSITIVE_EXACT_NAMES:
        return True

    if path.suffix.lower() in SENSITIVE_EXTENSIONS:
        return True

    if name_lower.startswith(("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519")):
        return True

    if "service-account" in name_lower and path.suffix.lower() == ".json":
        return True

    parts_lower = {part.lower() for part in path.parts}
    if ".aws" in parts_lower or ".ssh" in parts_lower:
        return True

    return False


def has_binary_extension(relative_path: str | Path) -> bool:
    """Return True if a file extension/name indicates binary or generated lock content."""
    path = Path(relative_path)
    name_lower = path.name.lower()
    if name_lower in GENERATED_FILENAMES:
        return True
    if name_lower.endswith((".min.js", ".min.css")):
        return True
    return path.suffix.lower() in BINARY_OR_LOCK_EXTENSIONS


def contains_private_key_material(text: str) -> bool:
    """Return True if text appears to contain an embedded private key block."""
    upper = text.upper()
    return any(marker in upper for marker in PRIVATE_KEY_MARKERS)


def is_binary_bytes(sample: bytes) -> bool:
    """Heuristically check whether a byte sample represents binary data."""
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def load_gitignore_rules(repo_root: Path) -> list[GitIgnoreRule]:
    """Parse root .gitignore patterns safely without external dependencies."""
    gitignore_path = repo_root / ".gitignore"
    if not gitignore_path.is_file() or gitignore_path.is_symlink():
        return []

    try:
        content = gitignore_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    rules: list[GitIgnoreRule] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
        if not line:
            continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        anchored = line.startswith("/")
        if anchored:
            line = line.lstrip("/")
        if line:
            rules.append(
                GitIgnoreRule(
                    pattern=line,
                    negated=negated,
                    dir_only=dir_only,
                    anchored=anchored,
                )
            )
    return rules


def matches_gitignore(
    relative_posix: str,
    rules: list[GitIgnoreRule],
    *,
    is_dir: bool = False,
) -> bool:
    """Return True if relative_posix is ignored by the parsed .gitignore rules."""
    if not rules:
        return False

    ignored = False
    basename = relative_posix.rsplit("/", 1)[-1]
    for rule in rules:
        if rule.dir_only and not is_dir:
            # Also ignore descendants of an ignored directory.
            dir_match = any(
                fnmatch.fnmatch(part, rule.pattern)
                for part in relative_posix.split("/")[:-1]
            )
            if not dir_match:
                continue
            ignored = not rule.negated
            continue

        if rule.anchored or "/" in rule.pattern:
            matched = fnmatch.fnmatch(relative_posix, rule.pattern)
        else:
            matched = fnmatch.fnmatch(basename, rule.pattern) or fnmatch.fnmatch(
                relative_posix, rule.pattern
            )

        if matched:
            ignored = not rule.negated

    return ignored
