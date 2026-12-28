"""Unit tests for ChatSession orchestration, model validation, and slash parsing."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from devpilot.core import (
    ChatSession,
    ModelValidationError,
    SlashCommand,
    parse_slash_command,
)
from devpilot.providers import (
    ChatResponse,
    ModelInfo,
    ProviderAPIError,
    ProviderConnectionError,
)


class TestSlashCommandParsing(unittest.TestCase):
    """Verify slash command parsing rules."""

    def test_regular_prompt_returns_none(self) -> None:
        self.assertIsNone(parse_slash_command("Explain Python decorators"))
        self.assertIsNone(parse_slash_command("   "))

    def test_slash_commands_parsed_with_optional_argument(self) -> None:
        self.assertEqual(parse_slash_command("/help"), SlashCommand("/help", None))
        self.assertEqual(parse_slash_command("  /CLEAR  "), SlashCommand("/clear", None))
        self.assertEqual(
            parse_slash_command("/model Qwen4-35B-A3B"),
            SlashCommand("/model", "Qwen4-35B-A3B"),
        )
        self.assertEqual(parse_slash_command("/history"), SlashCommand("/history", None))
        self.assertEqual(parse_slash_command("/exit"), SlashCommand("/exit", None))


class TestChatSession(unittest.TestCase):
    """Verify ChatSession interactions using mocked providers."""

    def _mock_provider(self) -> MagicMock:
        provider = MagicMock()
        provider.list_models.return_value = [
            ModelInfo(id="Qwen4-35B-A3B", owned_by="amd"),
            ModelInfo(id="Verified-Alt-Model", owned_by="amd"),
        ]
        return provider

    def test_send_message_non_streaming_includes_history_and_commits_turns(self) -> None:
        provider = self._mock_provider()
        provider.chat_completion.side_effect = [
            ChatResponse(content="First answer", model="Qwen4-35B-A3B"),
            ChatResponse(content="Second answer", model="Qwen4-35B-A3B"),
        ]
        session = ChatSession(provider=provider, active_model="Qwen4-35B-A3B")

        reply1 = session.send_message("First question", stream=False)
        reply2 = session.send_message("Second question", stream=False)

        self.assertEqual(reply1, "First answer")
        self.assertEqual(reply2, "Second answer")
        self.assertEqual(len(session.conversation), 4)

        second_call_messages = provider.chat_completion.call_args_list[1].args[0]
        self.assertEqual(
            [m.role for m in second_call_messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(second_call_messages[-1].content, "Second question")

    def test_send_message_streaming_collects_chunks_and_saves_reply(self) -> None:
        provider = self._mock_provider()
        provider.stream_chat_completion.return_value = iter(["Hello ", "world!"])
        session = ChatSession(provider=provider, active_model="Qwen4-35B-A3B")

        received: list[str] = []
        reply = session.send_message(
            "Greet me",
            stream=True,
            on_chunk=received.append,
        )

        self.assertEqual(received, ["Hello ", "world!"])
        self.assertEqual(reply, "Hello world!")
        self.assertEqual(
            [(m.role, m.content) for m in session.conversation.messages],
            [("user", "Greet me"), ("assistant", "Hello world!")],
        )

    def test_slash_command_cannot_be_sent_to_provider(self) -> None:
        provider = self._mock_provider()
        session = ChatSession(provider=provider, active_model="Qwen4-35B-A3B")

        with self.assertRaises(ValueError):
            session.send_message("/help", stream=False)
        provider.chat_completion.assert_not_called()
        provider.stream_chat_completion.assert_not_called()

    def test_empty_response_raises_and_does_not_pollute_history(self) -> None:
        provider = self._mock_provider()
        provider.chat_completion.return_value = ChatResponse(
            content="   ",
            model="Qwen4-35B-A3B",
        )
        session = ChatSession(provider=provider, active_model="Qwen4-35B-A3B")

        with self.assertRaises(ProviderAPIError):
            session.send_message("Hi", stream=False)
        self.assertEqual(len(session.conversation), 0)

    def test_provider_error_does_not_pollute_history(self) -> None:
        provider = self._mock_provider()
        provider.stream_chat_completion.side_effect = ProviderConnectionError("offline")
        session = ChatSession(provider=provider, active_model="Qwen4-35B-A3B")

        with self.assertRaises(ProviderConnectionError):
            session.send_message("Hi", stream=True)
        self.assertEqual(len(session.conversation), 0)

    def test_model_switching_validates_against_provider_and_caches_list(self) -> None:
        provider = self._mock_provider()
        session = ChatSession(provider=provider, active_model="Qwen4-35B-A3B")

        switched = session.switch_model("Verified-Alt-Model")
        self.assertEqual(switched.id, "Verified-Alt-Model")
        self.assertEqual(session.active_model, "Verified-Alt-Model")

        with self.assertRaises(ModelValidationError):
            session.switch_model("Unverified-Model-999")
        self.assertEqual(session.active_model, "Verified-Alt-Model")

        # Cached across calls within the same session.
        provider.list_models.assert_called_once_with()

    def test_clear_history_preserves_active_model(self) -> None:
        provider = self._mock_provider()
        provider.chat_completion.return_value = ChatResponse(
            content="Answer",
            model="Verified-Alt-Model",
        )
        session = ChatSession(provider=provider, active_model="Verified-Alt-Model")
        session.send_message("Question", stream=False)

        session.clear_history()

        self.assertEqual(len(session.conversation), 0)
        self.assertEqual(session.active_model, "Verified-Alt-Model")


if __name__ == "__main__":
    unittest.main()
