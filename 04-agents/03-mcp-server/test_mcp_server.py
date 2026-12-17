import io
import json
import unittest

from mcp_server import MCPServer


def line(obj):
    return json.dumps(obj) + "\n"


class MCPServerTests(unittest.TestCase):
    def make_server(self):
        server = MCPServer(name="calc", version="1.2.3")
        server.register_tool(
            "add",
            lambda args: args["a"] + args["b"],
            description="Add two numbers",
            input_schema={
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        )
        server.register_tool("fail", lambda args: 1 / 0)
        return server

    def test_handshake_list_and_call_over_paired_streams(self):
        server = self.make_server()
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "add", "arguments": {"a": 2, "b": 3}}},
        ]
        out = io.StringIO()
        server.serve(io.StringIO("".join(line(r) for r in requests)), out)
        responses = [json.loads(text) for text in out.getvalue().splitlines()]

        self.assertEqual([r["id"] for r in responses], [1, 2, 3])
        init = responses[0]["result"]
        self.assertEqual(init["protocolVersion"], "2024-11-05")
        self.assertEqual(init["serverInfo"], {"name": "calc", "version": "1.2.3"})
        self.assertIn("tools", init["capabilities"])
        tools = responses[1]["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["add", "fail"])
        self.assertEqual(tools[0]["description"], "Add two numbers")
        self.assertIn("a", tools[0]["inputSchema"]["properties"])
        call = responses[2]["result"]
        self.assertFalse(call["isError"])
        self.assertEqual(call["content"], [{"type": "text", "text": "5"}])

    def test_protocol_version_negotiation(self):
        server = MCPServer(protocol_versions=("2025-03-26", "2024-11-05"))

        def init_id(requested):
            msg = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {"protocolVersion": requested}}
            return server.handle(msg)["result"]["protocolVersion"]

        self.assertEqual(init_id("2024-11-05"), "2024-11-05")
        self.assertEqual(init_id("1999-01-01"), "2025-03-26")

    def test_error_codes(self):
        server = self.make_server()
        unknown = server.handle({"jsonrpc": "2.0", "id": 7, "method": "does/notExist"})
        self.assertEqual(unknown["id"], 7)
        self.assertEqual(unknown["error"]["code"], -32601)

        missing_name = server.handle({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {}})
        self.assertEqual(missing_name["error"]["code"], -32602)

        bad_tool = server.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                                  "params": {"name": "nope"}})
        self.assertEqual(bad_tool["error"]["code"], -32602)

        bad_args = server.handle({"jsonrpc": "2.0", "id": 10, "method": "tools/call",
                                  "params": {"name": "add", "arguments": [1, 2]}})
        self.assertEqual(bad_args["error"]["code"], -32602)

        parse = server.handle_line("{not json")
        self.assertEqual(parse["error"]["code"], -32700)
        self.assertIsNone(parse["id"])

        invalid = server.handle({"id": 11, "method": "tools/list"})
        self.assertEqual(invalid["error"]["code"], -32600)

    def test_notifications_ignored(self):
        server = self.make_server()
        self.assertIsNone(server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertIsNone(server.handle({"jsonrpc": "2.0", "method": "unknown/notification"}))
        out = io.StringIO()
        server.serve(io.StringIO(line({"jsonrpc": "2.0", "method": "notifications/cancelled"})), out)
        self.assertEqual(out.getvalue(), "")

    def test_handler_exception_becomes_tool_error_result(self):
        server = self.make_server()
        response = server.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                  "params": {"name": "fail", "arguments": {}}})
        result = response["result"]
        self.assertTrue(result["isError"])
        self.assertIn("ZeroDivisionError", result["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
