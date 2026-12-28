"""Tests for the DevPilot AMD Typer CLI."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from devpilot import __display_name__, __version__
from devpilot.config import Settings
from devpilot.main import app
from devpilot.providers import ModelInfo, ProviderAuthError, ProviderConnectionError


class TestCLI(unittest.TestCase):
    """Verify baseline CLI commands."""

    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_help_shows_version_and_models_commands(self) -> None:
        result = self.runner.invoke(app, ["--help"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("DevPilot AMD", result.output)
        self.assertIn("version", result.output)
        self.assertIn("models", result.output)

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


if __name__ == "__main__":
    unittest.main()
