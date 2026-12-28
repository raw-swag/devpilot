"""Mocked unit tests for the AMD Token Lab provider."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx2
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
)

from devpilot.config import Settings
from devpilot.providers import (
    AMDTokenLabProvider,
    ChatMessage,
    ProviderAPIError,
    ProviderAuthError,
    ProviderConnectionError,
    ProviderTimeoutError,
)


def _dummy_request() -> httpx2.Request:
    return httpx2.Request("POST", "https://api.tokenlab.amd.com/v1/chat/completions")


def _dummy_response(status_code: int) -> httpx2.Response:
    return httpx2.Response(status_code, request=_dummy_request())


class TestAMDTokenLabProvider(unittest.TestCase):
    """Verify AMDTokenLabProvider initialization, API calls, errors, and redaction."""

    def test_provider_initialization_creates_openai_client(self) -> None:
        settings = Settings(
            amd_token="secret-test-token",
            amd_base_url="https://api.tokenlab.amd.com/v1",
            amd_model="Verified-Model",
        )
        with patch("devpilot.providers.amd.OpenAI") as mock_openai:
            provider = AMDTokenLabProvider(
                settings=settings,
                timeout=15.0,
                max_retries=1,
            )

        mock_openai.assert_called_once_with(
            api_key="secret-test-token",
            base_url="https://api.tokenlab.amd.com/v1",
            timeout=15.0,
            max_retries=1,
        )
        self.assertNotIn("secret-test-token", repr(provider))

    def test_provider_initialization_without_token_raises_auth_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with tempfile.TemporaryDirectory() as tmp_dir:
                missing_env = Path(tmp_dir) / ".env"
                with patch("devpilot.providers.amd.load_settings") as mock_load:
                    mock_load.return_value = Settings(amd_token=None)
                    with self.assertRaises(ProviderAuthError):
                        AMDTokenLabProvider()
                    self.assertFalse(missing_env.exists())

    def test_invalid_timeout_or_retries_raises_value_error(self) -> None:
        settings = Settings(amd_token="secret-test-token")
        with self.assertRaises(ValueError):
            AMDTokenLabProvider(settings=settings, timeout=0)
        with self.assertRaises(ValueError):
            AMDTokenLabProvider(settings=settings, max_retries=-1)

    def test_list_models_returns_sorted_model_info(self) -> None:
        settings = Settings(amd_token="secret-test-token")
        mock_client = MagicMock()
        mock_client.models.list.return_value = SimpleNamespace(
            data=[
                SimpleNamespace(id="qwen-model", owned_by="amd", created=200),
                SimpleNamespace(id="alpha-model", owned_by="amd", created=100),
            ]
        )

        provider = AMDTokenLabProvider(settings=settings, client=mock_client)
        models = provider.list_models()

        self.assertEqual([m.id for m in models], ["alpha-model", "qwen-model"])
        self.assertEqual(models[0].owned_by, "amd")
        self.assertEqual(models[0].created, 100)
        mock_client.models.list.assert_called_once_with()

    def test_chat_completion_success_and_usage(self) -> None:
        settings = Settings(amd_token="secret-test-token", amd_model="Verified-Model")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            model="Verified-Model",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Hello from mocked AMD Token Lab."),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=7,
                total_tokens=17,
            ),
        )

        provider = AMDTokenLabProvider(settings=settings, client=mock_client)
        result = provider.chat_completion(
            [ChatMessage(role="user", content="Say hello")],
            temperature=0.2,
            max_tokens=64,
        )

        self.assertEqual(result.content, "Hello from mocked AMD Token Lab.")
        self.assertEqual(result.model, "Verified-Model")
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(
            result.usage,
            {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17},
        )
        mock_client.chat.completions.create.assert_called_once_with(
            model="Verified-Model",
            messages=[{"role": "user", "content": "Say hello"}],
            temperature=0.2,
            max_tokens=64,
        )

    def test_chat_completion_empty_messages_raises_value_error(self) -> None:
        settings = Settings(amd_token="secret-test-token")
        provider = AMDTokenLabProvider(settings=settings, client=MagicMock())
        with self.assertRaises(ValueError):
            provider.chat_completion([])

    def test_authentication_failure_maps_to_provider_auth_error(self) -> None:
        settings = Settings(amd_token="secret-test-token")
        mock_client = MagicMock()
        mock_client.models.list.side_effect = AuthenticationError(
            "Invalid token secret-test-token",
            response=_dummy_response(401),
            body=None,
        )

        provider = AMDTokenLabProvider(settings=settings, client=mock_client)
        with self.assertRaises(ProviderAuthError) as ctx:
            provider.list_models()

        self.assertEqual(ctx.exception.status_code, 401)
        self.assertNotIn("secret-test-token", str(ctx.exception))

    def test_timeout_maps_to_provider_timeout_error(self) -> None:
        settings = Settings(amd_token="secret-test-token")
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = APITimeoutError(
            request=_dummy_request()
        )

        provider = AMDTokenLabProvider(
            settings=settings, timeout=12.0, client=mock_client
        )
        with self.assertRaises(ProviderTimeoutError) as ctx:
            provider.chat_completion([{"role": "user", "content": "hi"}])

        self.assertIn("12.0s", str(ctx.exception))

    def test_connection_failure_maps_to_provider_connection_error(self) -> None:
        settings = Settings(amd_token="secret-test-token")
        mock_client = MagicMock()
        mock_client.models.list.side_effect = APIConnectionError(
            message="Network unreachable",
            request=_dummy_request(),
        )

        provider = AMDTokenLabProvider(settings=settings, client=mock_client)
        with self.assertRaises(ProviderConnectionError):
            provider.list_models()

    def test_api_status_error_redacts_secret_in_exception(self) -> None:
        secret = "amd-super-secret-999"
        settings = Settings(amd_token=secret)
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = APIStatusError(
            f"Upstream rejected key {secret}",
            response=_dummy_response(500),
            body=None,
        )

        provider = AMDTokenLabProvider(settings=settings, client=mock_client)
        with self.assertRaises(ProviderAPIError) as ctx:
            provider.chat_completion([{"role": "user", "content": "hi"}])

        self.assertEqual(ctx.exception.status_code, 500)
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIn("***", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
