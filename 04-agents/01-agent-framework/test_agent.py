import unittest

from agent import Agent, ToolRegistry


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, messages):
        self.seen.append(list(messages))
        return self.replies.pop(0)


class AgentTests(unittest.TestCase):
    def test_two_step_task(self):
        registry = ToolRegistry()
        lookups = []
        registry.register("lookup", lambda key: lookups.append(key) or {"py": 1991, "go": 2009}[key])
        registry.register("add", lambda a, b: a + b)
        model = ScriptedModel([
            'Let me look: {"tool": "lookup", "args": {"key": "py"}}',
            '```json\n{"tool": "add", "args": {"a": 1991, "b": 10}}\n```',
            '{"final": "2001"}',
        ])

        result = Agent(model, registry, max_steps=5).run("what is python's year + 10?")

        self.assertEqual(result["final"], "2001")
        self.assertEqual(result["steps"], 3)
        self.assertIsNone(result["stopped"])
        self.assertEqual(lookups, ["py"])
        third_view = model.seen[2]
        self.assertEqual([m["role"] for m in third_view], ["user", "assistant", "tool", "assistant", "tool"])
        self.assertIn("1991", third_view[2]["content"])
        self.assertIn("2001", third_view[4]["content"])

    def test_max_steps_stops_loop(self):
        registry = ToolRegistry()
        registry.register("ping", lambda: "pong")
        model = ScriptedModel(['{"tool": "ping", "args": {}}'] * 3)

        result = Agent(model, registry, max_steps=2).run("loop forever")

        self.assertIsNone(result["final"])
        self.assertEqual(result["stopped"], "max_steps")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(len(model.seen), 2)

    def test_unknown_tool_error_is_returned_to_model(self):
        model = ScriptedModel([
            '{"tool": "missing", "args": {}}',
            '{"final": "recovered"}',
        ])

        result = Agent(model, ToolRegistry()).run("call a tool that does not exist")

        self.assertEqual(result["final"], "recovered")
        tool_message = result["trajectory"][2]
        self.assertEqual(tool_message["role"], "tool")
        self.assertIn("unknown tool", tool_message["content"])
        self.assertIn("unknown tool", model.seen[1][-1]["content"])

    def test_tool_exception_is_fed_back(self):
        registry = ToolRegistry()

        def boom():
            raise ValueError("bad input")

        registry.register("boom", boom)
        model = ScriptedModel([
            '{"tool": "boom", "args": {}}',
            '{"final": "it failed"}',
        ])

        result = Agent(model, registry).run("trigger failure")

        self.assertEqual(result["final"], "it failed")
        self.assertIn("ValueError: bad input", result["trajectory"][2]["content"])


if __name__ == "__main__":
    unittest.main()
