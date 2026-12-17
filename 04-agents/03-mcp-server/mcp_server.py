"""Minimal MCP JSON-RPC 2.0 server core over newline-delimited JSON streams."""

import json

__all__ = [
    "MCPServer",
    "PARSE_ERROR",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "INVALID_PARAMS",
]

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602


class MCPServer:
    SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05",)

    def __init__(self, name="mcp-server", version="0.1.0", protocol_versions=None):
        self.name = name
        self.version = version
        self.protocol_versions = tuple(protocol_versions or self.SUPPORTED_PROTOCOL_VERSIONS)
        if not self.protocol_versions:
            raise ValueError("at least one protocol version is required")
        self._tools = {}

    def register_tool(self, name, handler, description="", input_schema=None):
        if not callable(handler):
            raise TypeError(f"tool {name!r} handler must be callable")
        self._tools[name] = {
            "name": name,
            "description": description,
            "inputSchema": input_schema or {"type": "object", "properties": {}},
            "handler": handler,
        }
        return handler

    @staticmethod
    def _result(req_id, result):
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id, code, message):
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def _negotiate_version(self, requested):
        if requested in self.protocol_versions:
            return requested
        return self.protocol_versions[0]

    def _tool_info(self, tool):
        return {
            "name": tool["name"],
            "description": tool["description"],
            "inputSchema": tool["inputSchema"],
        }

    def _call_tool(self, req_id, params):
        name = params.get("name")
        if not isinstance(name, str) or not name:
            return self._error(req_id, INVALID_PARAMS, "tools/call requires a string 'name'")
        tool = self._tools.get(name)
        if tool is None:
            return self._error(req_id, INVALID_PARAMS, f"Unknown tool: {name}")
        arguments = params.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return self._error(req_id, INVALID_PARAMS, "'arguments' must be an object")
        try:
            value = tool["handler"](arguments)
        except Exception as exc:
            text = f"Error: {type(exc).__name__}: {exc}"
            return self._result(req_id, {"content": [{"type": "text", "text": text}], "isError": True})
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        return self._result(req_id, {"content": [{"type": "text", "text": text}], "isError": False})

    def handle(self, message):
        """Handle one decoded JSON-RPC message; return a response dict or None."""
        if (
            not isinstance(message, dict)
            or message.get("jsonrpc") != "2.0"
            or not isinstance(message.get("method"), str)
        ):
            req_id = message.get("id") if isinstance(message, dict) else None
            return self._error(req_id, INVALID_REQUEST, "Invalid Request")
        if "id" not in message:
            return None  # notifications (e.g. notifications/initialized) never get a reply
        req_id = message["id"]
        method = message["method"]
        params = message.get("params")
        if params is not None and not isinstance(params, dict):
            return self._error(req_id, INVALID_PARAMS, "params must be an object")
        params = params or {}

        if method == "initialize":
            return self._result(req_id, {
                "protocolVersion": self._negotiate_version(params.get("protocolVersion")),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": self.name, "version": self.version},
            })
        if method == "ping":
            return self._result(req_id, {})
        if method == "tools/list":
            return self._result(
                req_id, {"tools": [self._tool_info(t) for t in self._tools.values()]}
            )
        if method == "tools/call":
            return self._call_tool(req_id, params)
        return self._error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    def handle_line(self, line):
        """Handle one raw JSON line; returns a response dict or None."""
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            return self._error(None, PARSE_ERROR, "Parse error")
        return self.handle(message)

    def serve(self, instream, outstream):
        """Read newline-delimited requests from instream and write replies to outstream."""
        for line in instream:
            if not line.strip():
                continue
            response = self.handle_line(line)
            if response is not None:
                outstream.write(json.dumps(response) + "\n")
                outstream.flush()
