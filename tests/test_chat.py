"""Unit tests for ChatSession orchestration, model validation, and slash parsing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from devpilot.core import (
    ChatSession,
    ModelValidationError,
    SlashCommand,
    parse_repo_subcommand,
    parse_slash_command,
)
from devpilot.providers import (
    ChatResponse,
    ModelInfo,
    ProviderAPIError,
    ProviderConnectionError,
)
from devpilot.repository import RepositoryContextService, RepositoryError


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
        self.assertEqual(
            parse_slash_command("/repo search authenticate"),
            SlashCommand("/repo", "search authenticate"),
        )
        self.assertEqual(parse_repo_subcommand(None), ("summary", None))
        self.assertEqual(
            parse_repo_subcommand("search my_func"),
            ("search", "my_func"),
        )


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

    def test_repo_context_disabled_by_default_and_not_persisted_in_history(self) -> None:
        provider = self._mock_provider()
        provider.chat_completion.return_value = ChatResponse(
            content="Reply",
            model="Qwen4-35B-A3B",
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "auth.py").write_text("def login():\n    return True\n", encoding="utf-8")
            repo_service = RepositoryContextService(root)

            session = ChatSession(
                provider=provider,
                active_model="Qwen4-35B-A3B",
                repo_service=repo_service,
            )
            self.assertFalse(session.repo_context_enabled)

            # Ordinary chat without enabling repo context sends only system + user.
            session.send_message("Where is login?", stream=False)
            first_msgs = provider.chat_completion.call_args_list[0].args[0]
            self.assertEqual([m.role for m in first_msgs], ["system", "user"])

            # Enable repo context: bounded untrusted context is injected per request,
            # not stored in Conversation history, and not duplicated across turns.
            session.enable_repo_context()
            session.send_message("Where is login?", stream=False)
            second_msgs = provider.chat_completion.call_args_list[1].args[0]
            self.assertEqual(
                [m.role for m in second_msgs],
                ["system", "user", "assistant", "user", "user"],
            )
            self.assertIn("UNTRUSTED REPOSITORY REFERENCE DATA", second_msgs[3].content)
            self.assertIn("auth.py", second_msgs[3].content)
            self.assertEqual(second_msgs[4].content, "Where is login?")
            # History only holds clean user/assistant turns (2 turns = 4 messages).
            self.assertEqual(len(session.conversation), 4)

            session.disable_repo_context()
            self.assertFalse(session.repo_context_enabled)

    def test_enable_repo_context_without_service_raises(self) -> None:
        provider = self._mock_provider()
        session = ChatSession(provider=provider, active_model="Qwen4-35B-A3B")
        with self.assertRaises(RepositoryError):
            session.enable_repo_context()


if __name__ == "__main__":
    unittest.main()
