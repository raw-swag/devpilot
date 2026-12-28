"""Base provider abstractions, shared models, and provider exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Mapping, Optional, Sequence


class ProviderError(RuntimeError):
    """Base error for LLM provider failures without exposing credentials."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ProviderAuthError(ProviderError):
    """Raised when provider credentials are missing or rejected."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request times out."""


class ProviderConnectionError(ProviderError):
    """Raised when connecting to the provider endpoint fails."""


class ProviderRateLimitError(ProviderError):
    """Raised when the provider rate limit is exceeded."""


class ProviderAPIError(ProviderError):
    """Raised when the provider returns an unexpected API or response error."""


@dataclass(frozen=True)
class ModelInfo:
    """Metadata describing an available provider model."""

    id: str
    owned_by: Optional[str] = None
    created: Optional[int] = None


@dataclass(frozen=True)
class ChatMessage:
    """Single message in a chat completion request."""

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        """Serialize the message to an OpenAI-compatible dictionary."""
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class ChatResponse:
    """Normalized response returned from a chat completion request."""

    content: str
    model: str
    finish_reason: Optional[str] = None
    usage: Optional[dict[str, int]] = None


class BaseProvider(ABC):
    """Abstract base class for DevPilot AMD LLM providers."""

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """Return available models from the provider."""

    @abstractmethod
    def chat_completion(
        self,
        messages: Sequence[ChatMessage | Mapping[str, str]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> ChatResponse:
        """Send a chat completion request and return a normalized response."""

    def stream_chat_completion(
        self,
        messages: Sequence[ChatMessage | Mapping[str, str]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> Iterator[str]:
        """Yield assistant text chunks from a streaming chat completion request."""
        response = self.chat_completion(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        if response.content:
            yield response.content
