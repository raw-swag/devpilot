"""Chat session orchestration, slash-command parsing, and model selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from devpilot.core.conversation import Conversation
from devpilot.core.proposals import ProposalManager
from devpilot.providers.base import (
    BaseProvider,
    ChatMessage,
    ModelInfo,
    ProviderAPIError,
)
from devpilot.repository.context import RepositoryContextService
from devpilot.repository.safety import RepositoryError


class ModelValidationError(ValueError):
    """Raised when a requested model ID is not in the provider's model list."""


@dataclass(frozen=True)
class SlashCommand:
    """Parsed terminal slash command."""

    name: str
    arg: Optional[str] = None


def parse_slash_command(raw_input: str) -> Optional[SlashCommand]:
    """Parse a user input line into a SlashCommand if it starts with '/'.

    Returns None for regular chat prompts or blank lines.
    """
    stripped = raw_input.strip()
    if not stripped.startswith("/"):
        return None

    parts = stripped.split(maxsplit=1)
    name = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
    return SlashCommand(name=name, arg=arg)


def parse_repo_subcommand(arg: Optional[str]) -> tuple[str, Optional[str]]:
    """Parse '/repo' argument into (subcommand, remainder)."""
    if arg is None or not arg.strip():
        return "summary", None
    parts = arg.strip().split(maxsplit=1)
    subcommand = parts[0].lower()
    remainder = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
    return subcommand, remainder


class ChatSession:
    """Coordinates interactive chat turns, history, and verified model switching."""

    def __init__(
        self,
        provider: BaseProvider,
        *,
        active_model: str,
        conversation: Optional[Conversation] = None,
        repo_service: Optional[RepositoryContextService] = None,
        repo_context_enabled: bool = False,
        proposal_manager: Optional[ProposalManager] = None,
    ) -> None:
        cleaned_model = active_model.strip()
        if not cleaned_model:
            raise ValueError("active_model cannot be empty.")

        self.provider = provider
        self.active_model = cleaned_model
        self.conversation = conversation if conversation is not None else Conversation()
        self.repo_service = repo_service
        self.repo_context_enabled = bool(repo_context_enabled and repo_service is not None)
        self.proposal_manager = (
            proposal_manager if proposal_manager is not None else ProposalManager()
        )
        self._cached_models: Optional[list[ModelInfo]] = None

    def enable_repo_context(self) -> None:
        """Enable repository-aware context for subsequent chat turns."""
        if self.repo_service is None:
            raise RepositoryError("No repository is attached to this chat session.")
        self.repo_context_enabled = True

    def disable_repo_context(self) -> None:
        """Disable repository-aware context for subsequent chat turns."""
        self.repo_context_enabled = False

    def get_available_models(self, *, refresh: bool = False) -> list[ModelInfo]:
        """Return available models, caching results for the current session."""
        if self._cached_models is None or refresh:
            self._cached_models = list(self.provider.list_models())
        return list(self._cached_models)

    def switch_model(self, model_id: str, *, refresh: bool = False) -> ModelInfo:
        """Validate and switch the active model against AMD Token Lab's model list."""
        requested = model_id.strip()
        if not requested:
            raise ModelValidationError("Model ID cannot be empty. Usage: /model MODEL_ID")

        available = self.get_available_models(refresh=refresh)
        for model in available:
            if model.id == requested:
                self.active_model = model.id
                return model

        raise ModelValidationError(
            f"Model '{requested}' is not available from AMD Token Lab. "
            "Run /model to see verified model IDs."
        )

    def clear_history(self) -> None:
        """Clear conversation turns while retaining the active model."""
        self.conversation.clear()

    def send_message(
        self,
        user_input: str,
        *,
        stream: bool = True,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Send a user prompt and commit both turns once a non-empty reply completes."""
        cleaned_input = user_input.strip()
        if not cleaned_input:
            raise ValueError("Prompt cannot be empty.")
        if cleaned_input.startswith("/"):
            raise ValueError("Slash commands cannot be sent as chat prompts.")

        request_messages = list(self.conversation.to_messages())
        if self.repo_context_enabled and self.repo_service is not None:
            repo_context = self.repo_service.gather_context(cleaned_input)
            request_messages.append(
                ChatMessage(role="user", content=repo_context.format_for_prompt())
            )
        request_messages.append(ChatMessage(role="user", content=cleaned_input))

        if stream:
            chunks: list[str] = []
            for chunk in self.provider.stream_chat_completion(
                request_messages,
                model=self.active_model,
            ):
                if not chunk:
                    continue
                chunks.append(chunk)
                if on_chunk is not None:
                    on_chunk(chunk)
            reply = "".join(chunks)
        else:
            response = self.provider.chat_completion(
                request_messages,
                model=self.active_model,
            )
            reply = response.content

        if not reply or not reply.strip():
            raise ProviderAPIError("Provider returned an empty response.")

        self.conversation.add_user_message(cleaned_input)
        self.conversation.add_assistant_message(reply)
        return reply
