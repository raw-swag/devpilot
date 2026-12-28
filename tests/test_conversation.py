"""Unit tests for Conversation state, ordering, clearing, and history limits."""

from __future__ import annotations

import unittest

from devpilot.core import Conversation, DEFAULT_SYSTEM_PROMPT


class TestConversation(unittest.TestCase):
    """Verify conversation history management without network access."""

    def test_initial_state_includes_system_prompt_only_in_payload(self) -> None:
        conv = Conversation()
        self.assertEqual(len(conv), 0)
        self.assertEqual(conv.messages, ())

        payload = conv.to_messages()
        self.assertEqual(len(payload), 1)
        self.assertEqual(payload[0].role, "system")
        self.assertEqual(payload[0].content, DEFAULT_SYSTEM_PROMPT)

    def test_user_and_assistant_ordering_preserved(self) -> None:
        conv = Conversation()
        conv.add_user_message("Hello")
        conv.add_assistant_message("Hi there!")
        conv.add_user_message("How do I write a test?")

        self.assertEqual(
            [(m.role, m.content) for m in conv.messages],
            [
                ("user", "Hello"),
                ("assistant", "Hi there!"),
                ("user", "How do I write a test?"),
            ],
        )

        payload = conv.to_messages()
        self.assertEqual(
            [m.role for m in payload],
            ["system", "user", "assistant", "user"],
        )

    def test_empty_messages_rejected(self) -> None:
        conv = Conversation()
        with self.assertRaises(ValueError):
            conv.add_user_message("   ")
        with self.assertRaises(ValueError):
            conv.add_assistant_message("")

    def test_clear_preserves_system_prompt(self) -> None:
        conv = Conversation(system_prompt="Custom instruction")
        conv.add_user_message("Question")
        conv.add_assistant_message("Answer")

        conv.clear()

        self.assertEqual(len(conv), 0)
        self.assertEqual(conv.truncated_count, 0)
        payload = conv.to_messages()
        self.assertEqual(len(payload), 1)
        self.assertEqual(payload[0].role, "system")
        self.assertEqual(payload[0].content, "Custom instruction")

    def test_history_truncation_keeps_system_prompt_and_recent_turns(self) -> None:
        conv = Conversation(max_history_messages=4)
        for idx in range(1, 5):
            conv.add_user_message(f"u{idx}")
            conv.add_assistant_message(f"a{idx}")

        self.assertEqual(len(conv), 4)
        self.assertEqual(conv.truncated_count, 4)
        self.assertEqual(
            [(m.role, m.content) for m in conv.messages],
            [("user", "u3"), ("assistant", "a3"), ("user", "u4"), ("assistant", "a4")],
        )
        payload = conv.to_messages()
        self.assertEqual(payload[0].role, "system")
        self.assertEqual(len(payload), 5)

    def test_truncation_drops_leading_orphan_assistant_message(self) -> None:
        conv = Conversation(max_history_messages=3)
        conv.add_user_message("u1")
        conv.add_assistant_message("a1")
        conv.add_user_message("u2")
        conv.add_assistant_message("a2")

        # 4 messages trimmed to max 3 would start with 'a1', so 'a1' is also trimmed.
        self.assertEqual(
            [(m.role, m.content) for m in conv.messages],
            [("user", "u2"), ("assistant", "a2")],
        )
        self.assertEqual(conv.truncated_count, 2)


if __name__ == "__main__":
    unittest.main()
