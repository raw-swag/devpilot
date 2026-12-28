"""Explicit allowlist registry of project-supported quality checks."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from devpilot.tools.policy import validate_command_spec


class CheckNotAllowedError(ValueError):
    """Raised when a requested check ID is not registered in the allowlist."""


@dataclass(frozen=True)
class CheckDefinition:
    """Immutable specification of a single allowlisted local quality check."""

    check_id: str
    description: str
    executable: str
    args: tuple[str, ...]
    source: str

    @property
    def command_display(self) -> str:
        """Human-readable command representation using executable basename."""
        exe_name = Path(self.executable).name
        return " ".join([exe_name, *self.args])


class CheckRegistry:
    """Closed registry containing only verified project-supported checks."""

    def __init__(self, checks: list[CheckDefinition]) -> None:
        self._checks: dict[str, CheckDefinition] = {}
        for item in checks:
            validate_command_spec(item.executable, item.args)
            key = item.check_id.strip().lower()
            self._checks[key] = item

    @property
    def is_empty(self) -> bool:
        """Return True if no safe quality checks are enabled for this repository."""
        return len(self._checks) == 0

    def list_checks(self) -> list[CheckDefinition]:
        """Return all enabled checks in deterministic order."""
        return [self._checks[key] for key in sorted(self._checks)]

    def get(self, check_id: str) -> CheckDefinition:
        """Resolve an allowlisted check ID or raise CheckNotAllowedError."""
        normalized = check_id.strip().lower()
        if not normalized or normalized not in self._checks:
            enabled = ", ".join(sorted(self._checks)) or "none"
            raise CheckNotAllowedError(
                f"Check '{check_id}' is not allowlisted. Enabled checks: {enabled}."
            )
        return self._checks[normalized]


def _has_unittest_suite(repo_root: Path) -> bool:
    """Return True if repo_root contains a tests/ directory with test_*.py files."""
    tests_dir = repo_root / "tests"
    if not tests_dir.is_dir() or tests_dir.is_symlink():
        return False
    try:
        return any(
            entry.is_file() and entry.name.startswith("test_") and entry.name.endswith(".py")
            for entry in tests_dir.iterdir()
        )
    except OSError:
        return False


def _has_pytest_config(repo_root: Path) -> bool:
    """Return True if pyproject.toml or pytest.ini configures pytest."""
    if (repo_root / "pytest.ini").is_file():
        return True
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.is_file() or pyproject.is_symlink():
        return False
    try:
        content = pyproject.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return "[tool.pytest" in content


def discover_supported_checks(
    repo_root: Path,
    *,
    python_executable: Optional[str] = None,
) -> CheckRegistry:
    """Inspect repo_root and environment to build a conservative check allowlist."""
    resolved_root = repo_root.resolve(strict=True)
    python_exe = python_executable or sys.executable
    checks: list[CheckDefinition] = []

    if _has_unittest_suite(resolved_root):
        checks.append(
            CheckDefinition(
                check_id="tests",
                description="Run Python unittest suite in tests/",
                executable=python_exe,
                args=("-m", "unittest", "discover", "-s", "tests", "-v"),
                source="tests/ directory (Python stdlib unittest)",
            )
        )

        if _has_pytest_config(resolved_root) and importlib.util.find_spec("pytest") is not None:
            checks.append(
                CheckDefinition(
                    check_id="pytest",
                    description="Run pytest suite configured in project",
                    executable=python_exe,
                    args=("-m", "pytest"),
                    source="pyproject.toml / pytest configuration",
                )
            )

    return CheckRegistry(checks)
