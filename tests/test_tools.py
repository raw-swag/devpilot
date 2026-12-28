"""Offline tests for the allowlisted quality-check policy, registry, and runner."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from devpilot.repository import RepositoryError
from devpilot.tools import (
    CheckDefinition,
    CheckNotAllowedError,
    CheckPolicyError,
    CheckRegistry,
    ToolExecutionPolicy,
    discover_supported_checks,
    run_allowlisted_check,
    validate_command_spec,
    validate_working_directory,
)


class TestCheckPolicyAndRegistry(unittest.TestCase):
    """Verify strict command allowlisting and policy enforcement."""

    def test_discover_supported_checks_empty_repo_enables_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = discover_supported_checks(Path(tmp_dir))
            self.assertTrue(registry.is_empty)
            self.assertEqual(registry.list_checks(), [])
            with self.assertRaises(CheckNotAllowedError):
                registry.get("tests")

    def test_discover_supported_checks_detects_unittest_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tests_dir = root / "tests"
            tests_dir.mkdir()
            (tests_dir / "test_sample.py").write_text("import unittest\n", encoding="utf-8")

            registry = discover_supported_checks(root, python_executable=sys.executable)
            checks = registry.list_checks()
            self.assertEqual([c.check_id for c in checks], ["tests"])
            self.assertEqual(
                registry.get("tests").args,
                ("-m", "unittest", "discover", "-s", "tests", "-v"),
            )

    def test_unknown_and_arbitrary_check_ids_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tests_dir = root / "tests"
            tests_dir.mkdir()
            (tests_dir / "test_sample.py").write_text("import unittest\n", encoding="utf-8")
            registry = discover_supported_checks(root, python_executable=sys.executable)

            for bad_id in ("", "lint", "tests && whoami", "python -c 'print(1)'", "pip install x"):
                with self.assertRaises(CheckNotAllowedError):
                    registry.get(bad_id)

    def test_policy_rejects_shells_installers_and_mutating_flags(self) -> None:
        for exe, args in (
            ("cmd.exe", ("/c", "dir")),
            ("powershell.exe", ("-Command", "Get-ChildItem")),
            ("bash", ("-c", "ls")),
            ("pip", ("install", "pytest")),
            ("curl", ("https://example.com",)),
            (sys.executable, ("-c", "print(1)")),
            ("ruff", ("check", "--fix")),
        ):
            with self.assertRaises(CheckPolicyError):
                validate_command_spec(exe, args)

        with self.assertRaises(CheckPolicyError):
            CheckRegistry(
                [
                    CheckDefinition(
                        check_id="bad",
                        description="bad",
                        executable="powershell.exe",
                        args=("-NoProfile",),
                        source="test",
                    )
                ]
            )

    def test_validate_working_directory_rejects_invalid_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            file_path = root / "file.txt"
            file_path.write_text("hi", encoding="utf-8")

            with self.assertRaises(RepositoryError):
                validate_working_directory(root / "missing")
            with self.assertRaises(RepositoryError):
                validate_working_directory(file_path)


class TestAllowlistedCheckRunner(unittest.TestCase):
    """Verify subprocess confinement, timeouts, output bounds, and sanitization."""

    def _make_registry(self, root: Path) -> CheckRegistry:
        tests_dir = root / "tests"
        tests_dir.mkdir(exist_ok=True)
        (tests_dir / "test_ok.py").write_text("import unittest\n", encoding="utf-8")
        return discover_supported_checks(root, python_executable=sys.executable)

    def test_runner_uses_shell_false_cwd_and_sanitizes_bounded_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            registry = self._make_registry(root)
            fake_proc = SimpleNamespace(
                returncode=0,
                stdout="\x1b[32mPASSED\x1b[0m " + ("A" * 200),
                stderr="warn\x07 " + ("B" * 200),
            )

            with patch("devpilot.tools.runner.subprocess.run", return_value=fake_proc) as mock_run:
                result = run_allowlisted_check(
                    root,
                    registry,
                    "tests",
                    policy=ToolExecutionPolicy(timeout_seconds=10.0, max_output_chars=120),
                )

            self.assertTrue(result.succeeded)
            self.assertEqual(result.exit_code, 0)
            self.assertTrue(result.truncated)
            self.assertNotIn("\x1b", result.stdout)
            self.assertNotIn("\x07", result.stderr)
            self.assertLessEqual(len(result.stdout), 60)
            self.assertLessEqual(len(result.stderr), 60)

            call_kwargs = mock_run.call_args.kwargs
            self.assertFalse(call_kwargs["shell"])
            self.assertEqual(call_kwargs["cwd"], str(root.resolve()))
            self.assertEqual(call_kwargs["timeout"], 10.0)
            self.assertEqual(
                mock_run.call_args.args[0],
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            )

    def test_runner_handles_timeout_and_missing_executable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            registry = self._make_registry(root)

            with patch(
                "devpilot.tools.runner.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd=["python"], timeout=5.0),
            ):
                timed_out = run_allowlisted_check(
                    root,
                    registry,
                    "tests",
                    policy=ToolExecutionPolicy(timeout_seconds=5.0),
                )
            self.assertFalse(timed_out.succeeded)
            self.assertTrue(timed_out.timed_out)
            self.assertIn("timed out", timed_out.error or "")

            with patch(
                "devpilot.tools.runner.subprocess.run",
                side_effect=FileNotFoundError,
            ):
                missing = run_allowlisted_check(root, registry, "tests")
            self.assertFalse(missing.succeeded)
            self.assertIn("not found", missing.error or "")


if __name__ == "__main__":
    unittest.main()
