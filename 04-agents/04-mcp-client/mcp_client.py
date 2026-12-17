"""Minimal MCP client with JSON-RPC 2.0 id correlation over a line transport.

The transport is any object with send(line: str) and recv() -> str | None.
LoopbackTransport provides a thread-free in-memory transport driven by a
server handler callable(message dict) -> dict | list[dict] | None.
"""

import json
from collections import deque

__all__ = ["MCPClient", "MCPError", "LoopbackTransport"]


class MCPError(Exception):
    def __init__(self, code, message, data=None):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.data = data


class LoopbackTransport:
    """In-memory transport: queued outgoing lines are fed to handler on recv."""

    def __init__(self, handler):
        if not callable(handler):
            raise TypeError("handler must be callable")
        self.handler = handler
        self._outbox = deque()
        self._inbox = deque()

    def send(self, line):
        self._outbox.append(line)

    def recv(self):
        while not self._inbox:
            if not self._outbox:
                return None
            message = json.loads(self._outbox.popleft())
            response = self.handler(message)
            if response is None:
                continue
            for item in response if isinstance(response, list) else [response]:
                self._inbox.append(json.dumps(item))
        return self._inbox.popleft()


class MCPClient:
    def __init__(self, transport, timeout=None):
        self.transport = transport
        self.timeout = timeout
        self.server_info = {}
        self.capabilities = {}
        self.protocol_version = None
        self.notifications = []
        self._next_id = 0

    def send(self, message):
        """Serialize one JSON-RPC message dict as a line and hand it to the transport."""
        self.transport.send(json.dumps(message))

    def receive(self):
        """Read one message line from the transport; return a dict or None on EOF."""
        line = self.transport.recv()
        if line is None:
            return None
        return json.loads(line)

    def _new_id(self):
        self._next_id += 1
        return self._next_id

    def notify(self, method, params=None):
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)

    def request(self, method, params=None, timeout=None):
        """Send a request and wait for the response whose id matches it."""
        req_id = self._new_id()
        message = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)

        limit = self.timeout if timeout is None else timeout
        attempts = 0
        while limit is None or attempts < limit:
            attempts += 1
            reply = self.receive()
            if reply is None:
                raise ConnectionError(f"transport closed while waiting for {method!r}")
            if not isinstance(reply, dict) or "method" in reply or "id" not in reply:
                if isinstance(reply, dict) and "method" in reply:
                    self.notifications.append(reply)
                continue
            if reply.get("id") != req_id:
                continue
            if "error" in reply:
                error = reply["error"] or {}
                raise MCPError(
                    error.get("code"),
                    error.get("message", "unknown error"),
                    error.get("data"),
                )
            if "result" not in reply:
                raise MCPError(None, "response missing result")
            return reply["result"]
        raise TimeoutError(f"no response to {method!r} after {limit} messages")

    def initialize(self, protocol_version="2024-11-05", client_name="mcp-client",
                   client_version="0.1.0", timeout=None):
        result = self.request(
            "initialize",
            {
                "protocolVersion": protocol_version,
                "capabilities": {},
                "clientInfo": {"name": client_name, "version": client_version},
            },
            timeout=timeout,
        )
        self.protocol_version = result.get("protocolVersion")
        self.server_info = result.get("serverInfo", {})
        self.capabilities = result.get("capabilities", {})
        self.notify("notifications/initialized")
        return result

    def list_tools(self, timeout=None):
        result = self.request("tools/list", timeout=timeout)
        return result.get("tools", [])

    def call_tool(self, name, arguments=None, timeout=None):
        return self.request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            timeout=timeout,
        )
