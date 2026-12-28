"""Execution policy and safety validation for allowlisted local checks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from devpilot.repository.safety import RepositoryError

DISALLOWED_EXECUTABLES = frozenset(
    {
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "sh",
        "bash",
        "zsh",
        "fish",
        "pip",
        "pip.exe",
        "pip3",
        "pip3.exe",
        "curl",
        "wget",
        "git",
    }
)

DISALLOWED_ARG_TOKENS = frozenset(
    {
        "-c",
        "--command",
        "install",
        "uninstall",
        "upgrade",
        "--fix",
        "--write",
        "-i",
        "--in-place",
    }
)


class CheckPolicyError(RuntimeError):
    """Raised when a check execution violates the security policy."""


@dataclass(frozen=True)
class ToolExecutionPolicy:
    """Strict bounds for local read-only quality-check execution."""

    timeout_seconds: float = 60.0
    max_output_chars: int = 12_000
    allow_network: bool = False
    read_only: bool = True

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than 0.")
        if self.max_output_chars < 100:
            raise ValueError("max_output_chars must be at least 100.")


DEFAULT_POLICY = ToolExecutionPolicy()


def validate_working_directory(repo_root: Path) -> Path:
    """Validate and resolve the working directory for a local quality check."""
    try:
        resolved = repo_root.resolve(strict=True)
    except OSError as exc:
        raise RepositoryError(
            f"Approved repository root does not exist or is inaccessible: {repo_root}"
        ) from exc

    if not resolved.is_dir():
        raise RepositoryError(f"Repository root is not a directory: {resolved}")

    try:
        with os.scandir(resolved):
            pass
    except OSError as exc:
        raise RepositoryError(
            f"Repository root is not readable: {resolved}"
        ) from exc

    return resolved


def validate_command_spec(executable: str, args: tuple[str, ...]) -> None:
    """Enforce that an allowlisted check uses a safe executable and argument tuple."""
    cleaned_exe = executable.strip()
    if not cleaned_exe or "\x00" in cleaned_exe:
        raise CheckPolicyError("Check executable cannot be empty.")

    exe_name = Path(cleaned_exe).name.lower()
    if exe_name in DISALLOWED_EXECUTABLES:
        raise CheckPolicyError(
            f"Executable '{exe_name}' is not permitted by quality-check policy."
        )

    for arg in args:
        if not isinstance(arg, str) or "\x00" in arg:
            raise CheckPolicyError("Check arguments must be valid non-null strings.")
        if arg.strip().lower() in DISALLOWED_ARG_TOKENS:
            raise CheckPolicyError(
                f"Argument '{arg}' is not permitted by read-only check policy."
            )
