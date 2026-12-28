"""AMD Token Lab provider implementation using the OpenAI Python SDK."""

from __future__ import annotations

from typing import Any, Iterator, Mapping, NoReturn, Optional, Sequence

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)

from devpilot.config import ConfigurationError, Settings, load_settings
from devpilot.providers.base import (
    BaseProvider,
    ChatMessage,
    ChatResponse,
    ModelInfo,
    ProviderAPIError,
    ProviderAuthError,
    ProviderConnectionError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 2


class AMDTokenLabProvider(BaseProvider):
    """Client wrapper for the OpenAI-compatible AMD Token Lab API."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        client: Optional[OpenAI] = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0 seconds.")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")

        self.settings = settings if settings is not None else load_settings()
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)

        try:
            token = self.settings.require_token()
        except ConfigurationError as exc:
            raise ProviderAuthError(
                "AMD_TOKEN is missing. Configure AMD_TOKEN in your .env file or environment."
            ) from exc

        self._token = token
        self._client = (
            client
            if client is not None
            else OpenAI(
                api_key=token,
                base_url=self.settings.amd_base_url,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        )

    def __repr__(self) -> str:
        return (
            f"AMDTokenLabProvider(base_url={self.settings.amd_base_url!r}, "
            f"default_model={self.settings.amd_model!r}, "
            f"timeout={self.timeout!r})"
        )

    def _redact_secret(self, text: str) -> str:
        """Ensure the configured API token never appears in error messages."""
        if self._token and self._token in text:
            return text.replace(self._token, "***")
        return text

    def _raise_mapped_error(self, exc: Exception, operation: str) -> NoReturn:
        """Translate OpenAI SDK exceptions into sanitized ProviderError subclasses."""
        if isinstance(exc, ProviderError):
            raise exc

        detail = self._redact_secret(str(exc))

        if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
            raise ProviderAuthError(
                f"Authentication failed during {operation}. Verify your AMD_TOKEN.",
                status_code=getattr(exc, "status_code", None),
            ) from exc

        if isinstance(exc, APITimeoutError):
            raise ProviderTimeoutError(
                f"Request timed out after {self.timeout:.1f}s during {operation}."
            ) from exc

        if isinstance(exc, APIConnectionError):
            raise ProviderConnectionError(
                f"Failed to connect to AMD Token Lab at {self.settings.amd_base_url} during {operation}."
            ) from exc

        if isinstance(exc, RateLimitError):
            raise ProviderRateLimitError(
                f"AMD Token Lab rate limit exceeded during {operation}. Please retry shortly.",
                status_code=getattr(exc, "status_code", 429),
            ) from exc

        if isinstance(exc, APIStatusError):
            raise ProviderAPIError(
                f"AMD Token Lab API error ({exc.status_code}) during {operation}: {detail}",
                status_code=exc.status_code,
            ) from exc

        if isinstance(exc, OpenAIError):
            raise ProviderAPIError(
                f"AMD Token Lab client error during {operation}: {detail}"
            ) from exc

        raise ProviderAPIError(
            f"Unexpected provider error during {operation}: {detail}"
        ) from exc

    @staticmethod
    def _normalize_messages(
        messages: Sequence[ChatMessage | Mapping[str, str]],
    ) -> list[dict[str, str]]:
        """Validate and serialize input chat messages."""
        if not messages:
            raise ValueError("messages must contain at least one message.")

        normalized: list[dict[str, str]] = []
        for item in messages:
            if isinstance(item, ChatMessage):
                normalized.append(item.to_dict())
            elif isinstance(item, Mapping):
                role = str(item.get("role", "")).strip()
                content = str(item.get("content", ""))
                if not role:
                    raise ValueError("Each message must include a non-empty 'role'.")
                normalized.append({"role": role, "content": content})
            else:
                raise TypeError(
                    "Each message must be a ChatMessage or mapping with 'role' and 'content'."
                )
        return normalized

    def list_models(self) -> list[ModelInfo]:
        """Fetch available model identifiers from AMD Token Lab."""
        try:
            response = self._client.models.list()
        except Exception as exc:
            self._raise_mapped_error(exc, "listing models")

        models: list[ModelInfo] = []
        for item in getattr(response, "data", []) or []:
            model_id = getattr(item, "id", None)
            if not model_id:
                continue
            models.append(
                ModelInfo(
                    id=str(model_id),
                    owned_by=getattr(item, "owned_by", None),
                    created=getattr(item, "created", None),
                )
            )
        return sorted(models, key=lambda model: model.id.lower())

    def _build_chat_kwargs(
        self,
        messages: Sequence[ChatMessage | Mapping[str, str]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """Validate inputs and construct OpenAI chat completion request parameters."""
        payload_messages = self._normalize_messages(messages)
        target_model = (model or self.settings.amd_model).strip()
        if not target_model:
            raise ValueError("Model ID cannot be empty.")

        request_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": payload_messages,
        }
        if temperature is not None:
            request_kwargs["temperature"] = temperature
        if max_tokens is not None:
            request_kwargs["max_tokens"] = max_tokens
        if stream:
            request_kwargs["stream"] = True

        return target_model, request_kwargs

    def chat_completion(
        self,
        messages: Sequence[ChatMessage | Mapping[str, str]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> ChatResponse:
        """Send a non-streaming chat completion request to AMD Token Lab."""
        target_model, request_kwargs = self._build_chat_kwargs(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )

        try:
            response = self._client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            self._raise_mapped_error(exc, "chat completion")

        choices = getattr(response, "choices", None) or []
        if not choices:
            raise ProviderAPIError("AMD Token Lab returned no choices in chat completion response.")

        first_choice = choices[0]
        message_obj = getattr(first_choice, "message", None)
        content = getattr(message_obj, "content", None)
        if content is None or not str(content).strip():
            raise ProviderAPIError("AMD Token Lab returned an empty message content.")

        usage_obj = getattr(response, "usage", None)
        usage: Optional[dict[str, int]] = None
        if usage_obj is not None:
            usage = {
                key: int(value)
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                if (value := getattr(usage_obj, key, None)) is not None
            }

        return ChatResponse(
            content=str(content),
            model=str(getattr(response, "model", None) or target_model),
            finish_reason=getattr(first_choice, "finish_reason", None),
            usage=usage or None,
        )

    def stream_chat_completion(
        self,
        messages: Sequence[ChatMessage | Mapping[str, str]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """Stream assistant text chunks from AMD Token Lab."""
        _, request_kwargs = self._build_chat_kwargs(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        try:
            stream = self._client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            self._raise_mapped_error(exc, "streaming chat completion")

        yielded_any = False
        try:
            for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                text = getattr(delta, "content", None)
                if text:
                    yielded_any = True
                    yield str(text)
        except Exception as exc:
            self._raise_mapped_error(exc, "streaming chat completion")
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()

        if not yielded_any:
            raise ProviderAPIError("AMD Token Lab returned an empty streaming response.")
