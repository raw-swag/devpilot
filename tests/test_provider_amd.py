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
    RateLimitError,
)

from devpilot.config import Settings
from devpilot.providers import (
    AMDTokenLabProvider,
    ChatMessage,
    ProviderAPIError,
    ProviderAuthError,
    ProviderConnectionError,
    ProviderRateLimitError,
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

    def test_rate_limit_maps_to_provider_rate_limit_error(self) -> None:
        settings = Settings(amd_token="secret-test-token")
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RateLimitError(
            "Too many requests",
            response=_dummy_response(429),
            body=None,
        )

        provider = AMDTokenLabProvider(settings=settings, client=mock_client)
        with self.assertRaises(ProviderRateLimitError) as ctx:
            provider.chat_completion([{"role": "user", "content": "hi"}])

        self.assertEqual(ctx.exception.status_code, 429)

    def test_empty_non_streaming_content_raises_api_error(self) -> None:
        settings = Settings(amd_token="secret-test-token")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            model="Qwen4-35B-A3B",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="   "),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

        provider = AMDTokenLabProvider(settings=settings, client=mock_client)
        with self.assertRaises(ProviderAPIError):
            provider.chat_completion([{"role": "user", "content": "hi"}])

    def test_stream_chat_completion_yields_chunks_and_closes_stream(self) -> None:
        settings = Settings(amd_token="secret-test-token", amd_model="Qwen4-35B-A3B")
        stream_mock = MagicMock()
        stream_mock.__iter__.return_value = iter(
            [
                SimpleNamespace(choices=[]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="AMD!"))]),
            ]
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = stream_mock

        provider = AMDTokenLabProvider(settings=settings, client=mock_client)
        chunks = list(provider.stream_chat_completion([{"role": "user", "content": "hi"}]))

        self.assertEqual(chunks, ["Hello ", "AMD!"])
        stream_mock.close.assert_called_once_with()
        mock_client.chat.completions.create.assert_called_once_with(
            model="Qwen4-35B-A3B",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )

    def test_stream_chat_completion_empty_stream_raises_api_error(self) -> None:
        settings = Settings(amd_token="secret-test-token")
        stream_mock = MagicMock()
        stream_mock.__iter__.return_value = iter(
            [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=""))])]
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = stream_mock

        provider = AMDTokenLabProvider(settings=settings, client=mock_client)
        with self.assertRaises(ProviderAPIError):
            list(provider.stream_chat_completion([{"role": "user", "content": "hi"}]))
        stream_mock.close.assert_called_once_with()

    def test_per_request_timeout_override_and_error_reporting(self) -> None:
        settings = Settings(amd_token="secret-test-token", amd_model="Qwen4-35B-A3B")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            model="Qwen4-35B-A3B",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Reviewed."),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

        provider = AMDTokenLabProvider(settings=settings, client=mock_client)
        # Default provider timeout remains 30.0s for normal chat.
        self.assertEqual(provider.timeout, 30.0)

        provider.chat_completion([{"role": "user", "content": "review"}], timeout=90.0)
        passed_timeout = mock_client.chat.completions.create.call_args.kwargs["timeout"]
        self.assertIsInstance(passed_timeout, httpx2.Timeout)
        self.assertEqual(passed_timeout.read, 90.0)
        self.assertEqual(passed_timeout.connect, 10.0)

        stream_mock = MagicMock()
        stream_mock.__iter__.return_value = iter(
            [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="ok"))])]
        )
        mock_client.chat.completions.create.return_value = stream_mock
        list(provider.stream_chat_completion([{"role": "user", "content": "review"}], timeout=90.0))
        stream_timeout = mock_client.chat.completions.create.call_args.kwargs["timeout"]
        self.assertIsInstance(stream_timeout, httpx2.Timeout)
        self.assertEqual(stream_timeout.read, 90.0)

        mock_client.chat.completions.create.side_effect = APITimeoutError(request=_dummy_request())
        with self.assertRaises(ProviderTimeoutError) as ctx:
            provider.chat_completion([{"role": "user", "content": "review"}], timeout=90.0)
        self.assertIn("90.0s", str(ctx.exception))

        with self.assertRaises(ProviderTimeoutError) as edit_ctx:
            provider.chat_completion([{"role": "user", "content": "edit"}], timeout=120.0)
        self.assertIn("120.0s", str(edit_ctx.exception))

        for bad_timeout in (0.0, -5.0, float("nan"), float("inf"), 500.0):
            with self.assertRaises(ValueError):
                provider.chat_completion([{"role": "user", "content": "hi"}], timeout=bad_timeout)


if __name__ == "__main__":
    unittest.main()
