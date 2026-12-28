"""In-memory conversation state and bounded history management."""

from __future__ import annotations

from devpilot.providers.base import ChatMessage

DEFAULT_SYSTEM_PROMPT = (
    "You are DevPilot AMD, a concise and accurate software development assistant. "
    "Provide clear explanations, practical code guidance, and honest answers when "
    "something is uncertain."
)
DEFAULT_MAX_HISTORY_MESSAGES = 20


class Conversation:
    """Manages session message history with a preserved system instruction.

    Visible history stores only user and assistant turns in chronological order.
    When the number of visible messages exceeds ``max_history_messages``, the oldest
    turns are trimmed while keeping the system prompt intact and ensuring history
    starts on a user turn when possible.
    """

    def __init__(
        self,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
    ) -> None:
        if max_history_messages < 2:
            raise ValueError("max_history_messages must be at least 2.")
        self.system_prompt = system_prompt.strip()
        self.max_history_messages = int(max_history_messages)
        self._messages: list[ChatMessage] = []
        self._truncated_count = 0

    @property
    def messages(self) -> tuple[ChatMessage, ...]:
        """Return visible user and assistant messages in chronological order."""
        return tuple(self._messages)

    @property
    def truncated_count(self) -> int:
        """Return the total number of older messages trimmed in this session."""
        return self._truncated_count

    def __len__(self) -> int:
        return len(self._messages)

    def _trim_if_needed(self) -> None:
        """Bound visible conversation history while keeping turn alignment."""
        if len(self._messages) <= self.max_history_messages:
            return

        excess = len(self._messages) - self.max_history_messages
        trimmed = self._messages[excess:]
        dropped = excess

        # Preserve user->assistant turn alignment after trimming.
        if trimmed and trimmed[0].role == "assistant" and len(trimmed) > 1:
            trimmed = trimmed[1:]
            dropped += 1

        self._messages = trimmed
        self._truncated_count += dropped

    def add_user_message(self, content: str) -> ChatMessage:
        """Append a validated user message to the conversation."""
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("User message cannot be empty.")
        message = ChatMessage(role="user", content=cleaned)
        self._messages.append(message)
        self._trim_if_needed()
        return message

    def add_assistant_message(self, content: str) -> ChatMessage:
        """Append a validated assistant message to the conversation."""
        if not content or not content.strip():
            raise ValueError("Assistant message cannot be empty.")
        message = ChatMessage(role="assistant", content=content)
        self._messages.append(message)
        self._trim_if_needed()
        return message

    def to_messages(self) -> list[ChatMessage]:
        """Build the full provider payload with the system instruction first."""
        payload: list[ChatMessage] = []
        if self.system_prompt:
            payload.append(ChatMessage(role="system", content=self.system_prompt))
        payload.extend(self._messages)
        return payload

    def clear(self) -> None:
        """Clear visible conversation history while preserving the system prompt."""
        self._messages.clear()
        self._truncated_count = 0
