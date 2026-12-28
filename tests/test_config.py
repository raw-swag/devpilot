"""Tests for environment-based configuration in devpilot.config."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from devpilot.config import (
    DEFAULT_AMD_BASE_URL,
    DEFAULT_AMD_MODEL,
    DEFAULT_EDIT_TIMEOUT_SECONDS,
    DEFAULT_REVIEW_TIMEOUT_SECONDS,
    ConfigurationError,
    Settings,
    load_settings,
)


class TestConfig(unittest.TestCase):
    """Verify configuration loading, validation, and secret redaction."""

    def test_defaults_when_env_unset(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with tempfile.TemporaryDirectory() as tmp_dir:
                missing_env = Path(tmp_dir) / ".env"
                settings = load_settings(env_file=missing_env)

        self.assertIsNone(settings.amd_token)
        self.assertFalse(settings.has_token)
        self.assertEqual(settings.amd_base_url, DEFAULT_AMD_BASE_URL)
        self.assertEqual(settings.amd_model, DEFAULT_AMD_MODEL)
        self.assertEqual(settings.amd_review_timeout, DEFAULT_REVIEW_TIMEOUT_SECONDS)
        self.assertEqual(settings.amd_edit_timeout, DEFAULT_EDIT_TIMEOUT_SECONDS)

    def test_load_settings_from_env_file(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with tempfile.TemporaryDirectory() as tmp_dir:
                env_path = Path(tmp_dir) / ".env"
                env_path.write_text(
                    "AMD_TOKEN=test-secret-token\n"
                    "AMD_BASE_URL=https://example.amd.com/v1/\n"
                    "AMD_MODEL=Custom-Model\n",
                    encoding="utf-8",
                )
                settings = load_settings(env_file=env_path)

        self.assertEqual(settings.amd_token, "test-secret-token")
        self.assertTrue(settings.has_token)
        self.assertEqual(settings.amd_base_url, "https://example.amd.com/v1")
        self.assertEqual(settings.amd_model, "Custom-Model")

    def test_environment_overrides_env_file(self) -> None:
        env_overrides = {
            "AMD_TOKEN": "env-token",
            "AMD_MODEL": "Env-Model",
        }
        with patch.dict(os.environ, env_overrides, clear=True):
            with tempfile.TemporaryDirectory() as tmp_dir:
                env_path = Path(tmp_dir) / ".env"
                env_path.write_text(
                    "AMD_TOKEN=file-token\n"
                    "AMD_MODEL=File-Model\n",
                    encoding="utf-8",
                )
                settings = load_settings(env_file=env_path)

        self.assertEqual(settings.amd_token, "env-token")
        self.assertEqual(settings.amd_model, "Env-Model")

    def test_secret_redaction_in_repr_and_safe_dict(self) -> None:
        secret = "super-secret-amd-token-12345"
        settings = Settings(amd_token=secret)

        self.assertNotIn(secret, repr(settings))
        self.assertIn("***", repr(settings))
        safe = settings.to_safe_dict()
        self.assertEqual(safe["amd_token"], "***")
        self.assertNotIn(secret, str(safe))

    def test_require_token_raises_when_missing(self) -> None:
        settings = Settings(amd_token=None)
        with self.assertRaises(ConfigurationError):
            settings.require_token()

    def test_invalid_base_url_raises(self) -> None:
        with self.assertRaises(ConfigurationError):
            Settings(amd_base_url="not-a-valid-url")

    def test_review_timeout_loading_and_validation(self) -> None:
        with patch.dict(os.environ, {"AMD_REVIEW_TIMEOUT": "120"}, clear=True):
            with tempfile.TemporaryDirectory() as tmp_dir:
                settings = load_settings(env_file=Path(tmp_dir) / ".missing")
        self.assertEqual(settings.amd_review_timeout, 120.0)
        self.assertEqual(settings.to_safe_dict()["amd_review_timeout"], "120.0s")

        for bad_val in ("0", "-10", "abc", "inf", "nan", "999"):
            with patch.dict(os.environ, {"AMD_REVIEW_TIMEOUT": bad_val}, clear=True):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    with self.assertRaises(ConfigurationError):
                        load_settings(env_file=Path(tmp_dir) / ".missing")

    def test_edit_timeout_loading_and_validation(self) -> None:
        with patch.dict(os.environ, {"AMD_EDIT_TIMEOUT": "180"}, clear=True):
            with tempfile.TemporaryDirectory() as tmp_dir:
                settings = load_settings(env_file=Path(tmp_dir) / ".missing")
        self.assertEqual(settings.amd_edit_timeout, 180.0)
        self.assertEqual(settings.amd_review_timeout, DEFAULT_REVIEW_TIMEOUT_SECONDS)
        self.assertEqual(settings.to_safe_dict()["amd_edit_timeout"], "180.0s")

        for bad_val in ("0", "-5", "abc", "inf", "nan", "301"):
            with patch.dict(os.environ, {"AMD_EDIT_TIMEOUT": bad_val}, clear=True):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    with self.assertRaises(ConfigurationError):
                        load_settings(env_file=Path(tmp_dir) / ".missing")

        with self.assertRaises(ConfigurationError):
            Settings(amd_edit_timeout=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
