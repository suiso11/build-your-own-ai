import json
import unittest

from mcp_client import LoopbackTransport, MCPClient, MCPError


class FakeServer:
    """Tiny independent JSON-RPC handler used as the server side in tests."""

    def __init__(self):
        self.seen = []

    def __call__(self, message):
        self.seen.append(message)
        if "id" not in message:
            return None
        req_id = message["id"]
        method = message["method"]
        if method == "initialize":
            return {"jsonrpc": "2.0", "id": req_id, "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "0.1"},
            }}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [
                {"name": "echo", "description": "echo text", "inputSchema": {"type": "object"}},
            ]}}
        if method == "tools/call":
            params = message.get("params") or {}
            if params.get("name") != "echo":
                return {"jsonrpc": "2.0", "id": req_id,
                        "error": {"code": -32602, "message": "Unknown tool"}}
            text = (params.get("arguments") or {}).get("text", "")
            return {"jsonrpc": "2.0", "id": req_id, "result": {
                "content": [{"type": "text", "text": text}], "isError": False,
            }}
        return {"jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32601, "message": "Method not found"}}


class MCPClientTests(unittest.TestCase):
    def test_handshake_list_and_call(self):
        fake = FakeServer()
        client = MCPClient(LoopbackTransport(fake))
        init = client.initialize()
        self.assertEqual(init["protocolVersion"], "2024-11-05")
        self.assertEqual(client.protocol_version, "2024-11-05")
        self.assertEqual(client.server_info, {"name": "fake", "version": "0.1"})
        tools = client.list_tools()
        self.assertEqual([t["name"] for t in tools], ["echo"])
        result = client.call_tool("echo", {"text": "hello"})
        self.assertEqual(result["content"][0]["text"], "hello")
        self.assertFalse(result["isError"])
        self.assertEqual(fake.seen[0]["method"], "initialize")
        self.assertEqual(fake.seen[1], {"jsonrpc": "2.0", "method": "notifications/initialized"})
        request_ids = [m["id"] for m in fake.seen if "id" in m]
        self.assertEqual(request_ids, [1, 2, 3])

    def test_error_propagation(self):
        client = MCPClient(LoopbackTransport(FakeServer()))
        with self.assertRaises(MCPError) as ctx:
            client.call_tool("missing", {})
        self.assertEqual(ctx.exception.code, -32602)
        self.assertIn("Unknown tool", ctx.exception.message)
        with self.assertRaises(MCPError) as ctx:
            client.request("nope")
        self.assertEqual(ctx.exception.code, -32601)

    def test_id_matching_skips_notifications_and_stale_responses(self):
        def noisy_server(message):
            if "id" not in message:
                return None
            req_id = message["id"]
            return [
                {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"p": 1}},
                {"jsonrpc": "2.0", "id": req_id + 999, "result": {"stale": True}},
                {"jsonrpc": "2.0", "id": req_id, "result": {"pong": True}},
            ]

        client = MCPClient(LoopbackTransport(noisy_server))
        self.assertEqual(client.request("ping"), {"pong": True})
        self.assertEqual(client.notifications[-1]["method"], "notifications/progress")

    def test_timeout_counter(self):
        class ChattyTransport:
            def __init__(self):
                self.sent = []

            def send(self, line):
                self.sent.append(line)

            def recv(self):
                return json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}})

        transport = ChattyTransport()
        client = MCPClient(transport, timeout=3)
        with self.assertRaises(TimeoutError):
            client.request("ping")
        self.assertEqual(json.loads(transport.sent[0])["method"], "ping")


if __name__ == "__main__":
    unittest.main()
