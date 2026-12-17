"""Typed tool parameter validation/coercion, dispatch, and tool-call JSON parsing."""

import json
from dataclasses import dataclass

__all__ = ["Param", "ToolRegistry", "ToolError", "parse_tool_calls"]


def _coerce_str(value):
    if isinstance(value, str):
        return value
    raise ValueError(f"expected str, got {type(value).__name__}")


def _coerce_int(value):
    if isinstance(value, bool):
        raise ValueError("expected int, got bool")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise ValueError(f"expected int, got non-integral float {value!r}")
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            raise ValueError(f"cannot coerce {value!r} to int")
    raise ValueError(f"expected int, got {type(value).__name__}")


def _coerce_float(value):
    if isinstance(value, bool):
        raise ValueError("expected float, got bool")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            raise ValueError(f"cannot coerce {value!r} to float")
    raise ValueError(f"expected float, got {type(value).__name__}")


_TRUE = {"true", "1", "yes"}
_FALSE = {"false", "0", "no"}


def _coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _TRUE:
            return True
        if token in _FALSE:
            return False
    raise ValueError(f"cannot coerce {value!r} to bool")


_COERCERS = {
    "str": _coerce_str,
    "int": _coerce_int,
    "float": _coerce_float,
    "bool": _coerce_bool,
}


class ToolError(Exception):
    def __init__(self, code, message, argument=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.argument = argument

    def as_dict(self):
        error = {"code": self.code, "message": self.message}
        if self.argument is not None:
            error["argument"] = self.argument
        return error


@dataclass
class Param:
    type: str = "str"
    required: bool = False
    default: object = None

    def __post_init__(self):
        if self.type not in _COERCERS:
            raise ValueError(f"unsupported param type: {self.type!r}")


class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, name, fn, params=None):
        if not callable(fn):
            raise TypeError(f"tool {name!r} must be callable")
        if name in self._tools:
            raise ValueError(f"tool {name!r} already registered")
        params = dict(params or {})
        for pname, param in params.items():
            if not isinstance(param, Param):
                raise TypeError(f"param {pname!r} must be a Param")
        self._tools[name] = (fn, params)
        return fn

    def validate(self, name, args):
        if name not in self._tools:
            raise ToolError("unknown_tool", f"unknown tool: {name}")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ToolError("invalid_args", "arguments must be an object")
        _, params = self._tools[name]
        for key in args:
            if key not in params:
                raise ToolError(
                    "unknown_argument",
                    f"unknown argument {key!r} for tool {name!r}",
                    key,
                )
        coerced = {}
        for pname, param in params.items():
            if pname in args:
                try:
                    coerced[pname] = _COERCERS[param.type](args[pname])
                except ValueError as exc:
                    raise ToolError(
                        "invalid_type",
                        f"argument {pname!r} for tool {name!r}: {exc}",
                        pname,
                    )
            elif param.required:
                raise ToolError(
                    "missing_argument",
                    f"missing required argument {pname!r} for tool {name!r}",
                    pname,
                )
            else:
                coerced[pname] = param.default
        return coerced

    def call(self, name, args=None):
        """Validate, coerce and invoke; always returns a structured result dict."""
        try:
            coerced = self.validate(name, args)
            fn, _ = self._tools[name]
            return {"ok": True, "result": fn(**coerced)}
        except ToolError as exc:
            return {"ok": False, "error": exc.as_dict()}
        except Exception as exc:
            return {
                "ok": False,
                "error": {"code": "tool_error", "message": f"{type(exc).__name__}: {exc}"},
            }


def parse_tool_calls(text):
    """Extract tool-call JSON objects from model text (fenced or bare).

    Accepts {"tool": name, "args": {...}} or {"name": name, "arguments": {...}}
    and normalizes each to {"tool": name, "args": {...}}.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    calls = []
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        idx = end
        if not isinstance(obj, dict):
            continue
        tool = obj.get("tool", obj.get("name"))
        if not isinstance(tool, str):
            continue
        args = obj.get("args", obj.get("arguments", {}))
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError(f"arguments for tool {tool!r} must be a JSON object")
        calls.append({"tool": tool, "args": args})
    return calls
