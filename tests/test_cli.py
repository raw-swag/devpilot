"""Tests for the DevPilot AMD Typer CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

from typer.testing import CliRunner

from devpilot import __display_name__, __version__
from devpilot.config import Settings
from devpilot.main import app
from devpilot.providers import (
    ChatResponse,
    ModelInfo,
    ProviderAPIError,
    ProviderAuthError,
    ProviderConnectionError,
    ProviderTimeoutError,
)
from devpilot.repository import GitStatusSummary
from devpilot.tools import CheckResult, discover_supported_checks


class TestCLI(unittest.TestCase):
    """Verify baseline CLI commands."""

    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_help_shows_version_models_and_chat_commands(self) -> None:
        result = self.runner.invoke(app, ["--help"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("DevPilot AMD", result.output)
        self.assertIn("version", result.output)
        self.assertIn("models", result.output)
        self.assertIn("chat", result.output)

    def test_version_command(self) -> None:
        result = self.runner.invoke(app, ["version"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn(f"{__display_name__} v{__version__}", result.output)

    def test_models_command_displays_models_without_exposing_token(self) -> None:
        secret = "cli-secret-token-123"
        mock_settings = Settings(amd_token=secret, amd_model="model-a")
        mock_provider = MagicMock()
        mock_provider.list_models.return_value = [
            ModelInfo(id="model-a", owned_by="amd"),
            ModelInfo(id="model-b", owned_by="amd"),
        ]

        with (
            patch("devpilot.main.load_settings", return_value=mock_settings),
            patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
        ):
            result = self.runner.invoke(app, ["models"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("model-a", result.output)
        self.assertIn("model-b", result.output)
        self.assertIn("Total: 2 model(s)", result.output)
        self.assertNotIn(secret, result.output)

    def test_models_command_handles_missing_credentials_gracefully(self) -> None:
        mock_settings = Settings(amd_token=None)

        with (
            patch("devpilot.main.load_settings", return_value=mock_settings),
            patch(
                "devpilot.main.AMDTokenLabProvider",
                side_effect=ProviderAuthError("AMD_TOKEN is missing."),
            ),
        ):
            result = self.runner.invoke(app, ["models"])

        self.assertEqual(result.exit_code, 1)
        self.assertIn("AMD_TOKEN is missing", result.output)

    def test_models_command_handles_connection_failure_gracefully(self) -> None:
        mock_settings = Settings(amd_token="cli-secret-token-123")
        mock_provider = MagicMock()
        mock_provider.list_models.side_effect = ProviderConnectionError(
            "Failed to connect to AMD Token Lab."
        )

        with (
            patch("devpilot.main.load_settings", return_value=mock_settings),
            patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
        ):
            result = self.runner.invoke(app, ["models"])

        self.assertEqual(result.exit_code, 1)
        self.assertIn("Failed to connect", result.output)
        self.assertNotIn("cli-secret-token-123", result.output)

    def test_chat_command_handles_missing_credentials_gracefully(self) -> None:
        mock_settings = Settings(amd_token=None)

        with (
            patch("devpilot.main.load_settings", return_value=mock_settings),
            patch(
                "devpilot.main.AMDTokenLabProvider",
                side_effect=ProviderAuthError("AMD_TOKEN is missing."),
            ),
        ):
            result = self.runner.invoke(app, ["chat"])

        self.assertEqual(result.exit_code, 1)
        self.assertIn("AMD_TOKEN is missing", result.output)

    def test_chat_interactive_session_commands_streaming_and_exit(self) -> None:
        secret = "cli-secret-token-123"
        mock_settings = Settings(amd_token=secret, amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()
        mock_provider.list_models.return_value = [
            ModelInfo(id="Qwen4-35B-A3B", owned_by="amd"),
            ModelInfo(id="Alt-Model", owned_by="amd"),
        ]
        mock_provider.stream_chat_completion.return_value = iter(["Hello ", "Developer!"])

        scripted_input = "\n".join(
            [
                "/help",
                "/model",
                "/model Invalid-Model",
                "/model Alt-Model",
                "Hello DevPilot",
                "/history",
                "/clear",
                "/history",
                "/unknown",
                "/exit",
            ]
        ) + "\n"

        with (
            patch("devpilot.main.load_settings", return_value=mock_settings),
            patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
        ):
            result = self.runner.invoke(app, ["chat"], input=scripted_input)

        self.assertEqual(result.exit_code, 0)
        self.assertIn("Qwen4-35B-A3B", result.output)
        self.assertIn("Chat Commands", result.output)
        self.assertIn("not available", result.output)
        self.assertIn("Switched active model to Alt-Model", result.output)
        self.assertIn("Hello Developer!", result.output)
        self.assertIn("Conversation cleared. Active model remains Alt-Model", result.output)
        self.assertIn("No messages in the current session yet", result.output)
        self.assertIn("Unknown command '/unknown'", result.output)
        self.assertIn("Goodbye!", result.output)
        self.assertNotIn(secret, result.output)

        # Only the genuine prompt should be sent to the model (not slash commands).
        mock_provider.stream_chat_completion.assert_called_once()
        call_kwargs = mock_provider.stream_chat_completion.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "Alt-Model")

    def test_chat_recovers_from_api_error_and_exits_on_eof(self) -> None:
        mock_settings = Settings(amd_token="cli-secret-token-123", amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()
        mock_provider.chat_completion.side_effect = ProviderConnectionError(
            "Network down"
        )

        with (
            patch("devpilot.main.load_settings", return_value=mock_settings),
            patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
        ):
            result = self.runner.invoke(app, ["chat", "--no-stream"], input="Ping\n")

        self.assertEqual(result.exit_code, 0)
        self.assertIn("Network down", result.output)
        self.assertIn("Goodbye!", result.output)

    def test_chat_handles_keyboard_interrupt_gracefully(self) -> None:
        mock_settings = Settings(amd_token="cli-secret-token-123", amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()

        with (
            patch("devpilot.main.load_settings", return_value=mock_settings),
            patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
            patch("devpilot.main.console.input", side_effect=KeyboardInterrupt),
        ):
            result = self.runner.invoke(app, ["chat"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("Goodbye!", result.output)

    def test_chat_repo_commands_and_context_toggle_without_leaking_secrets(self) -> None:
        secret = "cli-secret-token-123"
        mock_settings = Settings(amd_token=secret, amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()
        mock_provider.stream_chat_completion.return_value = iter(["Found sample_fn."])

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / ".env").write_text("AMD_TOKEN=do_not_expose_me\n", encoding="utf-8")
            (root / "sample.py").write_text(
                "def sample_fn():\n    return 42\n",
                encoding="utf-8",
            )

            scripted_input = "\n".join(
                [
                    "/repo",
                    "/repo files",
                    "/repo status",
                    "/repo search sample_fn",
                    "/repo on",
                    "What does sample_fn return?",
                    "/repo off",
                    "/repo invalid",
                    "/exit",
                ]
            ) + "\n"

            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
            ):
                result = self.runner.invoke(
                    app,
                    ["chat", "--repo", str(root)],
                    input=scripted_input,
                )

        self.assertEqual(result.exit_code, 0)
        self.assertIn("Repository Overview", result.output)
        self.assertIn("sample.py", result.output)
        self.assertIn("sample_fn", result.output)
        self.assertIn("Repository context enabled", result.output)
        self.assertIn("Found sample_fn.", result.output)
        self.assertIn("Repository context disabled", result.output)
        self.assertIn("Unknown /repo subcommand", result.output)
        self.assertNotIn(secret, result.output)
        self.assertNotIn("do_not_expose_me", result.output)

        # Only the genuine prompt was sent to the model; /repo commands were not.
        mock_provider.stream_chat_completion.assert_called_once()
        sent_messages = mock_provider.stream_chat_completion.call_args.args[0]
        self.assertTrue(
            any("UNTRUSTED REPOSITORY REFERENCE DATA" in m.content for m in sent_messages)
        )

    def test_chat_invalid_repo_path_exits_cleanly(self) -> None:
        mock_settings = Settings(amd_token="cli-secret-token-123", amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()

        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "missing_dir"
            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
            ):
                result = self.runner.invoke(app, ["chat", "--repo", str(missing)])

        self.assertEqual(result.exit_code, 1)
        self.assertIn("does not exist", result.output)

    def test_chat_review_renders_sanitized_output_without_running_checks(self) -> None:
        secret = "cli-secret-token-123"
        mock_settings = Settings(amd_token=secret, amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()
        # Include Rich markup and ANSI escape sequence in model output to verify sanitization.
        mock_provider.stream_chat_completion.return_value = iter(
            ["## Review Scope\n", "\x1b[31m[bold red]Finding[/bold red]\x1b[0m: Sample issue."]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            fake_git = GitStatusSummary(
                available=True,
                is_git_repo=True,
                branch="main",
                changed_files=["M app.py"],
                diff_excerpt="Unstaged diff:\n+ x = 2",
            )
            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
                patch("devpilot.agents.review.inspect_git_status", return_value=fake_git),
                patch("devpilot.main.run_allowlisted_check") as mock_runner,
            ):
                result = self.runner.invoke(
                    app,
                    ["chat", "--repo", str(root)],
                    input="/review\n/exit\n",
                )

        self.assertEqual(result.exit_code, 0)
        self.assertIn("Code Review Scope", result.output)
        self.assertIn("[bold red]Finding[/bold red]", result.output)
        self.assertNotIn("\x1b[31m", result.output)
        self.assertNotIn(secret, result.output)
        mock_runner.assert_not_called()
        mock_provider.stream_chat_completion.assert_called_once()

    def test_chat_check_lists_runs_and_rejects_unknown_checks(self) -> None:
        mock_settings = Settings(amd_token="cli-secret-token-123", amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tests_dir = root / "tests"
            tests_dir.mkdir()
            (tests_dir / "test_demo.py").write_text("import unittest\n", encoding="utf-8")

            fake_result = CheckResult(
                check_id="tests",
                command_display="python.exe -m unittest discover -s tests -v",
                exit_code=0,
                stdout="Ran 1 test in 0.001s\nOK",
                stderr="",
                timed_out=False,
                truncated=False,
                duration_seconds=0.05,
            )

            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
                patch("devpilot.main.run_allowlisted_check", return_value=fake_result) as mock_run,
            ):
                result = self.runner.invoke(
                    app,
                    ["chat", "--repo", str(root)],
                    input="/check\n/check tests\n/check arbitrary_cmd\n/exit\n",
                )

            self.assertEqual(result.exit_code, 0)
            self.assertIn("Allowlisted Quality Checks", result.output)
            self.assertIn("PASSED", result.output)
            self.assertIn("Ran 1 test", result.output)
            mock_run.assert_any_call(root.resolve(), ANY, "tests")
            # /check commands must never be forwarded to the LLM.
            mock_provider.stream_chat_completion.assert_not_called()
            mock_provider.chat_completion.assert_not_called()

    def test_chat_check_reports_when_no_checks_enabled(self) -> None:
        mock_settings = Settings(amd_token="cli-secret-token-123", amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            registry = discover_supported_checks(root)
            self.assertTrue(registry.is_empty)

            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
            ):
                result = self.runner.invoke(
                    app,
                    ["chat", "--repo", str(root)],
                    input="/check\n/exit\n",
                )

        self.assertEqual(result.exit_code, 0)
        self.assertIn("No allowlisted quality checks are enabled", result.output)

    def test_chat_review_reports_timeout_and_partial_stream_failure_as_incomplete(self) -> None:
        mock_settings = Settings(
            amd_token="cli-secret-token-123",
            amd_model="Qwen4-35B-A3B",
            amd_review_timeout=90.0,
        )
        mock_provider = MagicMock()

        def failing_stream(*_args, **_kwargs):
            yield "## Summary\nPartial "
            raise ProviderTimeoutError("Request timed out after 90.0s during streaming chat completion.")

        mock_provider.stream_chat_completion.side_effect = failing_stream

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            fake_git = GitStatusSummary(
                available=True,
                is_git_repo=True,
                branch="main",
                changed_files=["M app.py"],
                diff_excerpt="Unstaged diff:\n+ x = 2",
            )
            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
                patch("devpilot.agents.review.inspect_git_status", return_value=fake_git),
            ):
                result = self.runner.invoke(
                    app,
                    ["chat", "--repo", str(root)],
                    input="/review\n/exit\n",
                )

        self.assertEqual(result.exit_code, 0)
        self.assertIn("Partial", result.output)
        self.assertIn("incomplete", result.output.lower())
        self.assertIn("Request timed out after 90.0s", result.output)
        self.assertEqual(
            mock_provider.stream_chat_completion.call_args.kwargs["timeout"],
            90.0,
        )

    def test_chat_edit_diff_apply_exact_workflow_and_security_controls(self) -> None:
        secret = "cli-secret-token-123"
        mock_settings = Settings(amd_token=secret, amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()
        mock_provider.chat_completion.return_value = ChatResponse(
            model="Qwen4-35B-A3B",
            content=json.dumps(
                {
                    "summary": "Update greeting [bold red]safely[/bold red]\x1b[31m",
                    "operations": [
                        {
                            "path": "app.py",
                            "old_text": "return 'hi'",
                            "new_text": "return 'hello'",
                            "reason": "Polite greeting",
                        }
                    ],
                    "notes": ["Safe single-file edit"],
                }
            ),
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "app.py"
            target.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

            scripted = "\n".join(
                [
                    "/help",
                    "/diff",
                    "/edit Update greeting in app.py",
                    "/edit Second edit should be blocked",
                    "/diff",
                    "/apply wrongid1",
                    "/apply fixed123",
                    "yes",
                    "/apply fixed123",
                    "APPLY fixed123",
                    "/history",
                    "/exit",
                ]
            ) + "\n"

            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
                patch("devpilot.core.proposals.generate_proposal_id", return_value="fixed123"),
                patch("devpilot.main.run_allowlisted_check") as mock_check,
            ):
                result = self.runner.invoke(
                    app,
                    ["chat", "--repo", str(root)],
                    input=scripted,
                )

            normalized_out = " ".join(result.output.split())
            self.assertEqual(result.exit_code, 0)
            self.assertIn("/edit INSTRUCTION", result.output)
            self.assertIn("/diff", result.output)
            self.assertIn("/apply PROPOSAL_ID", result.output)
            self.assertIn("/discard", result.output)
            self.assertIn("No pending edit proposal", normalized_out)
            self.assertIn("Pending proposal 'fixed123' already exists", normalized_out)
            self.assertIn("preview only", normalized_out)
            self.assertIn("[bold red]safely[/bold red]", normalized_out)
            self.assertNotIn("\x1b[31m", result.output)
            self.assertIn("does not match active pending proposal", normalized_out)
            self.assertIn("Apply cancelled; no files were modified", normalized_out)
            self.assertIn("Edit Applied & Verified", normalized_out)
            self.assertIn("No messages in the current session yet", normalized_out)
            self.assertNotIn(secret, result.output)
            self.assertEqual(target.read_text(encoding="utf-8"), "def greet():\n    return 'hello'\n")
            # Provider only called once (second /edit blocked before LLM call); no checks auto-run.
            mock_provider.chat_completion.assert_called_once()
            mock_check.assert_not_called()

    def test_chat_discard_ctrl_c_staleness_and_provider_error_leave_files_unchanged(self) -> None:
        mock_settings = Settings(amd_token="cli-secret-token-123", amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()
        mock_provider.chat_completion.side_effect = [
            ProviderAPIError("Service unavailable", status_code=503),
            ChatResponse(
                model="Qwen4-35B-A3B",
                content=json.dumps(
                    {
                        "summary": "Change val",
                        "operations": [
                            {
                                "path": "app.py",
                                "old_text": "VAL = 1",
                                "new_text": "VAL = 2",
                                "reason": "Bump",
                            }
                        ],
                    }
                ),
            ),
            ChatResponse(
                model="Qwen4-35B-A3B",
                content=json.dumps(
                    {
                        "summary": "Change val again",
                        "operations": [
                            {
                                "path": "app.py",
                                "old_text": "VAL = 1",
                                "new_text": "VAL = 3",
                                "reason": "Bump to 3",
                            }
                        ],
                    }
                ),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "app.py"
            target.write_text("VAL = 1\n", encoding="utf-8")

            # 1) Provider 503 error -> no proposal; 2) /edit -> /discard; 3) /edit -> EOF on /apply confirmation.
            scripted = "\n".join(
                [
                    "/edit Bump VAL",
                    "/edit Bump VAL",
                    "/discard",
                    "/edit Bump VAL to 3",
                    "/apply prop0002",
                ]
            ) + "\n"

            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
                patch(
                    "devpilot.core.proposals.generate_proposal_id",
                    side_effect=["prop0001", "prop0002"],
                ),
            ):
                result = self.runner.invoke(
                    app,
                    ["chat", "--repo", str(root)],
                    input=scripted,
                )

            normalized_out = " ".join(result.output.split())
            self.assertEqual(result.exit_code, 0)
            self.assertIn("Service unavailable", normalized_out)
            self.assertIn("Discarded pending proposal prop0001", normalized_out)
            self.assertIn("Apply cancelled; no files were modified", normalized_out)
            self.assertEqual(target.read_text(encoding="utf-8"), "VAL = 1\n")

    def test_chat_apply_detects_stale_file_and_invalidates_proposal(self) -> None:
        mock_settings = Settings(amd_token="cli-secret-token-123", amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()
        mock_provider.chat_completion.return_value = ChatResponse(
            model="Qwen4-35B-A3B",
            content=json.dumps(
                {
                    "summary": "Change val",
                    "operations": [
                        {
                            "path": "app.py",
                            "old_text": "VAL = 1",
                            "new_text": "VAL = 2",
                            "reason": "Bump",
                        }
                    ],
                }
            ),
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "app.py"
            target.write_text("VAL = 1\n", encoding="utf-8")

            inputs = iter(["/edit Bump VAL", "/apply stale001", "/exit"])

            def fake_input(_prompt: str = "") -> str:
                val = next(inputs)
                if val == "/apply stale001":
                    # Simulate external modification before /apply runs.
                    target.write_text("VAL = 999\n", encoding="utf-8")
                return val

            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
                patch("devpilot.core.proposals.generate_proposal_id", return_value="stale001"),
                patch("devpilot.main.console.input", side_effect=fake_input),
            ):
                result = self.runner.invoke(app, ["chat", "--repo", str(root)])

            self.assertEqual(result.exit_code, 0)
            self.assertIn("STALE", result.output)
            self.assertIn("invalidated", result.output)
            self.assertEqual(target.read_text(encoding="utf-8"), "VAL = 999\n")

    def test_chat_multi_file_edit_diff_apply_and_rollback_cli_workflow(self) -> None:
        secret = "cli-secret-token-123"
        mock_settings = Settings(amd_token=secret, amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()
        mock_provider.chat_completion.return_value = ChatResponse(
            model="Qwen4-35B-A3B",
            content=json.dumps(
                {
                    "summary": "Rename compute_val to calc_val",
                    "operations": [
                        {
                            "path": "helper.py",
                            "old_text": "def compute_val():",
                            "new_text": "def calc_val():",
                            "reason": "Rename helper",
                        },
                        {
                            "path": "caller.py",
                            "old_text": "from helper import compute_val\nRES = compute_val()",
                            "new_text": "from helper import calc_val\nRES = calc_val()",
                            "reason": "Update caller",
                        },
                    ],
                    "notes": ["Bounded local references checked."],
                }
            ),
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "helper.py").write_bytes(b"def compute_val():\n    return 5\n")
            (root / "caller.py").write_bytes(b"from helper import compute_val\nRES = compute_val()\n")
            (root / "untouched.py").write_bytes(b"KEEP = 1\n")

            scripted = "\n".join(
                [
                    "/edit Rename compute_val to calc_val",
                    "/diff",
                    "/apply mfprop01",
                    "APPLY mfprop01",
                    "/exit",
                ]
            ) + "\n"

            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
                patch("devpilot.core.proposals.generate_proposal_id", return_value="mfprop01"),
                patch("devpilot.main.run_allowlisted_check") as mock_check,
            ):
                result = self.runner.invoke(
                    app,
                    ["chat", "--repo", str(root)],
                    input=scripted,
                )

            normalized = " ".join(result.output.split())
            self.assertEqual(result.exit_code, 0)
            self.assertIn("2 file(s), 2 operation(s)", normalized)
            self.assertIn("helper.py", normalized)
            self.assertIn("caller.py", normalized)
            self.assertIn("ALL listed existing files", normalized)
            self.assertIn("Applied Proposal: mfprop01 (2 file(s))", normalized)
            self.assertNotIn(secret, result.output)
            self.assertEqual((root / "helper.py").read_bytes(), b"def calc_val():\n    return 5\n")
            self.assertEqual(
                (root / "caller.py").read_bytes(),
                b"from helper import calc_val\nRES = calc_val()\n",
            )
            self.assertEqual((root / "untouched.py").read_bytes(), b"KEEP = 1\n")
            mock_check.assert_not_called()

    def test_chat_edit_timeout_uses_amd_edit_timeout_and_keeps_chat_at_default(self) -> None:
        secret = "cli-secret-token-123"
        mock_settings = Settings(
            amd_token=secret,
            amd_model="Qwen4-35B-A3B",
            amd_review_timeout=90.0,
            amd_edit_timeout=150.0,
        )
        mock_provider = MagicMock()
        mock_provider.chat_completion.side_effect = [
            ProviderTimeoutError("Request timed out after 150.0s during chat completion."),
            ChatResponse(model="Qwen4-35B-A3B", content="Normal chat reply."),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "app.py"
            target.write_bytes(b"VAL = 1\n")

            scripted = "\n".join(
                [
                    "/edit Update VAL in app.py",
                    "/diff",
                    "Normal question",
                    "/exit",
                ]
            ) + "\n"

            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
            ):
                result = self.runner.invoke(
                    app,
                    ["chat", "--no-stream", "--repo", str(root)],
                    input=scripted,
                )

            normalized = " ".join(result.output.split())
            self.assertEqual(result.exit_code, 0)
            self.assertIn("150.0s", normalized)
            self.assertIn("AMD_EDIT_TIMEOUT", normalized)
            self.assertIn("No pending edit proposal", normalized)
            self.assertIn("Normal chat reply.", normalized)
            self.assertNotIn(secret, result.output)
            self.assertEqual(target.read_bytes(), b"VAL = 1\n")

            # First call (/edit) passed explicit timeout=150.0; second call (normal chat) did not.
            edit_call_kwargs = mock_provider.chat_completion.call_args_list[0].kwargs
            chat_call_kwargs = mock_provider.chat_completion.call_args_list[1].kwargs
            self.assertEqual(edit_call_kwargs["timeout"], 150.0)
            self.assertNotIn("timeout", chat_call_kwargs)

    def test_chat_apply_interrupted_reports_recovery_leftovers_and_invalidates_proposal(self) -> None:
        secret = "cli-secret-token-123"
        mock_settings = Settings(amd_token=secret, amd_model="Qwen4-35B-A3B")
        mock_provider = MagicMock()
        mock_provider.chat_completion.return_value = ChatResponse(
            model="Qwen4-35B-A3B",
            content=json.dumps(
                {
                    "summary": "Update one and two",
                    "operations": [
                        {
                            "path": "one.py",
                            "old_text": "v1 = 1",
                            "new_text": "v1 = 2",
                            "reason": "Edit 1",
                        },
                        {
                            "path": "two.py",
                            "old_text": "v2 = 1",
                            "new_text": "v2 = 2",
                            "reason": "Edit 2",
                        },
                    ],
                }
            ),
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "one.py").write_bytes(b"v1 = 1\n")
            (root / "two.py").write_bytes(b"v2 = 1\n")

            import os as _os

            orig_replace = _os.replace
            calls = 0

            def interrupt_on_second(src_path, dst_path):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt
                return orig_replace(src_path, dst_path)

            scripted = "\n".join(
                [
                    "/edit Update one and two",
                    "/apply intrcli1",
                    "APPLY intrcli1",
                    "/diff",
                    "/exit",
                ]
            ) + "\n"

            with (
                patch("devpilot.main.load_settings", return_value=mock_settings),
                patch("devpilot.main.AMDTokenLabProvider", return_value=mock_provider),
                patch("devpilot.core.proposals.generate_proposal_id", return_value="intrcli1"),
                patch("devpilot.repository.patches.os.replace", side_effect=interrupt_on_second),
            ):
                result = self.runner.invoke(
                    app,
                    ["chat", "--repo", str(root)],
                    input=scripted,
                )

            normalized = " ".join(result.output.split())
            self.assertEqual(result.exit_code, 0)
            self.assertIn("Interrupted after replacement began", normalized)
            self.assertIn("one.py", normalized)
            self.assertIn("Pending proposal has been invalidated", normalized)
            self.assertIn("No pending edit proposal", normalized)
            self.assertNotIn("Traceback", result.output)
            self.assertNotIn(secret, result.output)
            self.assertEqual((root / "one.py").read_bytes(), b"v1 = 1\n")
            self.assertEqual((root / "two.py").read_bytes(), b"v2 = 1\n")


if __name__ == "__main__":
    unittest.main()
