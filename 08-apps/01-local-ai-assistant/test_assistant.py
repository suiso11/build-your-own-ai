"""Tests for the offline local assistant."""

import tempfile
import unittest
from pathlib import Path

from assistant import Assistant, calculator


class FakeBackend:
    def __init__(self):
        self.calls = []

    def __call__(self, messages):
        self.calls.append([dict(m) for m in messages])
        return "echo: " + messages[-1]["content"]


class AssistantTest(unittest.TestCase):
    def test_calc_tool_routes_to_calculator(self):
        backend = FakeBackend()
        assistant = Assistant(backend)
        self.assertEqual(assistant.handle("/calc 2 + 3 * 4"), "14")
        self.assertEqual(assistant.handle("/calc (10 - 4) / 4"), "1.5")
        self.assertEqual(backend.calls, [])

    def test_calc_rejects_unsafe_expression(self):
        backend = FakeBackend()
        reply = Assistant(backend).handle("/calc __import__('os').system('echo hi')")
        self.assertTrue(reply.startswith("Error:"))
        self.assertEqual(backend.calls, [])
        with self.assertRaises(ValueError):
            calculator("1 / 0")

    def test_plain_message_goes_to_model_and_history_grows(self):
        backend = FakeBackend()
        assistant = Assistant(backend)
        self.assertEqual(assistant.handle("hello"), "echo: hello")
        self.assertEqual(backend.calls, [[{"role": "user", "content": "hello"}]])
        self.assertEqual(len(assistant.history), 2)
        assistant.handle("again")
        self.assertEqual(len(assistant.history), 4)
        self.assertEqual(len(backend.calls[1]), 3)
        self.assertEqual(assistant.history[-1], {"role": "assistant", "content": "echo: again"})

    def test_notes_persist_and_reload(self):
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.json"
            assistant = Assistant(backend, session_path=path)
            assistant.handle("/note add buy milk")
            assistant.handle("/note add call mom")
            self.assertIn("2. call mom", assistant.handle("/note list"))

            reloaded = Assistant(backend, session_path=path)
            self.assertEqual(reloaded.notes, ["buy milk", "call mom"])
            self.assertEqual(reloaded.handle("/note list"), "1. buy milk\n2. call mom")
            self.assertTrue(path.exists())

    def test_reset_clears_history_but_keeps_notes(self):
        assistant = Assistant(FakeBackend())
        assistant.handle("hello")
        assistant.handle("/note add persistent")
        assistant.reset()
        self.assertEqual(assistant.history, [])
        self.assertEqual(assistant.notes, ["persistent"])


if __name__ == "__main__":
    unittest.main()
