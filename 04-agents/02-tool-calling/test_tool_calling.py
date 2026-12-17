import unittest

from tool_calling import Param, ToolRegistry, parse_tool_calls


class ToolCallingTests(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()
        self.registry.register(
            "scale",
            lambda n, factor, enabled, label: (n, factor, enabled, label),
            {
                "n": Param("int", required=True),
                "factor": Param("float", default=1.0),
                "enabled": Param("bool", default=False),
                "label": Param("str", default="x"),
            },
        )

    def test_coercion(self):
        result = self.registry.call("scale", {"n": "4", "factor": "2.5", "enabled": "true", "label": "ok"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["result"], (4, 2.5, True, "ok"))
        n, factor, enabled, label = result["result"]
        self.assertIs(type(n), int)
        self.assertIs(type(factor), float)
        self.assertIs(enabled, True)
        self.assertEqual(
            self.registry.call("scale", {"n": 3, "enabled": 0})["result"],
            (3, 1.0, False, "x"),
        )

    def test_optional_defaults(self):
        result = self.registry.call("scale", {"n": 2})
        self.assertEqual(result["result"], (2, 1.0, False, "x"))

    def test_missing_and_unknown_argument_errors(self):
        missing = self.registry.call("scale", {})
        self.assertFalse(missing["ok"])
        self.assertEqual(missing["error"]["code"], "missing_argument")
        self.assertEqual(missing["error"]["argument"], "n")

        unknown = self.registry.call("scale", {"n": 1, "z": 9})
        self.assertFalse(unknown["ok"])
        self.assertEqual(unknown["error"]["code"], "unknown_argument")
        self.assertEqual(unknown["error"]["argument"], "z")

    def test_invalid_type_and_unknown_tool(self):
        bad = self.registry.call("scale", {"n": "abc"})
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"]["code"], "invalid_type")
        self.assertEqual(bad["error"]["argument"], "n")

        no_tool = self.registry.call("nope", {})
        self.assertEqual(no_tool["error"]["code"], "unknown_tool")

    def test_tool_exception_is_structured(self):
        self.registry.register("explode", lambda: 1 / 0)
        result = self.registry.call("explode", {})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "tool_error")
        self.assertIn("ZeroDivisionError", result["error"]["message"])

    def test_parse_multiple_tool_call_blocks(self):
        text = (
            'First {"tool": "add", "args": {"a": 1}} then prose with {braces}.\n'
            '```json\n{"name": "search", "arguments": {"q": "mcp", "limit": "3"}}\n```\n'
            '```json\n{"unrelated": true}\n```\n'
            '```json\n{"tool": "done", "args": {}}\n```'
        )
        calls = parse_tool_calls(text)
        self.assertEqual(calls, [
            {"tool": "add", "args": {"a": 1}},
            {"tool": "search", "args": {"q": "mcp", "limit": "3"}},
            {"tool": "done", "args": {}},
        ])
        self.assertEqual(parse_tool_calls("no calls here"), [])


if __name__ == "__main__":
    unittest.main()
