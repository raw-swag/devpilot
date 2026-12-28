"""Safe subprocess runner for allowlisted read-only quality checks."""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from devpilot.tools.policy import (
    DEFAULT_POLICY,
    ToolExecutionPolicy,
    validate_command_spec,
    validate_working_directory,
)
from devpilot.tools.registry import CheckRegistry

_ANSI_ESCAPE_RE = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class CheckResult:
    """Bounded result of running an allowlisted quality check."""

    check_id: str
    command_display: str
    exit_code: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool
    truncated: bool
    duration_seconds: float
    error: Optional[str] = None

    @property
    def succeeded(self) -> bool:
        """Return True if the check exited cleanly with code 0 and no timeout/error."""
        return (
            not self.timed_out
            and self.error is None
            and self.exit_code == 0
        )


def _sanitize_and_bound_output(text: str, max_chars: int) -> tuple[str, bool]:
    """Strip ANSI/control sequences and cap output size."""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    cleaned = _CTRL_CHARS_RE.sub("", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned, False

    suffix = "\n... [output truncated]"
    allowed = max(0, max_chars - len(suffix))
    return cleaned[:allowed].rstrip() + suffix, True


def run_allowlisted_check(
    repo_root: Path,
    registry: CheckRegistry,
    check_id: str,
    *,
    policy: ToolExecutionPolicy = DEFAULT_POLICY,
) -> CheckResult:
    """Execute a single explicitly allowlisted check without shell invocation."""
    definition = registry.get(check_id)
    approved_cwd = validate_working_directory(repo_root)
    validate_command_spec(definition.executable, definition.args)

    started = time.monotonic()
    try:
        proc = subprocess.run(
            [definition.executable, *definition.args],
            cwd=str(approved_cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=policy.timeout_seconds,
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - started
        raw_out = exc.stdout if isinstance(exc.stdout, str) else ""
        raw_err = exc.stderr if isinstance(exc.stderr, str) else ""
        out_clean, out_trunc = _sanitize_and_bound_output(raw_out, policy.max_output_chars // 2)
        err_clean, err_trunc = _sanitize_and_bound_output(raw_err, policy.max_output_chars // 2)
        return CheckResult(
            check_id=definition.check_id,
            command_display=definition.command_display,
            exit_code=None,
            stdout=out_clean,
            stderr=err_clean,
            timed_out=True,
            truncated=out_trunc or err_trunc,
            duration_seconds=elapsed,
            error=f"Check '{definition.check_id}' timed out after {policy.timeout_seconds:.1f}s.",
        )
    except FileNotFoundError:
        elapsed = time.monotonic() - started
        return CheckResult(
            check_id=definition.check_id,
            command_display=definition.command_display,
            exit_code=None,
            stdout="",
            stderr="",
            timed_out=False,
            truncated=False,
            duration_seconds=elapsed,
            error=f"Check executable '{Path(definition.executable).name}' was not found.",
        )
    except OSError as exc:
        elapsed = time.monotonic() - started
        return CheckResult(
            check_id=definition.check_id,
            command_display=definition.command_display,
            exit_code=None,
            stdout="",
            stderr="",
            timed_out=False,
            truncated=False,
            duration_seconds=elapsed,
            error=f"Unable to run check '{definition.check_id}': {exc}",
        )

    elapsed = time.monotonic() - started
    half_budget = policy.max_output_chars // 2
    stdout_clean, stdout_trunc = _sanitize_and_bound_output(proc.stdout or "", half_budget)
    stderr_clean, stderr_trunc = _sanitize_and_bound_output(proc.stderr or "", half_budget)

    return CheckResult(
        check_id=definition.check_id,
        command_display=definition.command_display,
        exit_code=proc.returncode,
        stdout=stdout_clean,
        stderr=stderr_clean,
        timed_out=False,
        truncated=stdout_trunc or stderr_trunc,
        duration_seconds=elapsed,
    )
