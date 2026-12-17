"""Offline local AI assistant: pluggable model backend, built-in tools, JSON sessions."""

import ast
import json
import math
import operator
from pathlib import Path

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("only numeric literals are allowed")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent is too large")
        try:
            return _BINARY_OPS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ValueError("division by zero") from exc
    raise ValueError("unsupported expression")


def calculator(expression):
    """Safely evaluate basic arithmetic (no names, calls or attributes) as text."""
    text = expression.strip()
    if not text:
        raise ValueError("empty expression")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid expression") from exc
    try:
        result = _eval_node(tree.body)
    except OverflowError as exc:
        raise ValueError("result is too large") from exc
    if isinstance(result, float):
        if not math.isfinite(result):
            raise ValueError("result is not finite")
        if result.is_integer():
            return str(int(result))
    return str(result)


class Assistant:
    """Chat session around a backend ``callable(messages) -> text``.

    Slash commands run built-in tools without touching the backend:
    ``/calc <expression>``, ``/note add <text>`` and ``/note list``.
    History and notes persist as JSON when a session path is given.
    """

    def __init__(self, backend, session_path=None):
        if not callable(backend):
            raise TypeError("backend must be callable(messages) -> text")
        self.backend = backend
        self.session_path = Path(session_path) if session_path is not None else None
        self.history = []
        self.notes = []
        if self.session_path is not None and self.session_path.exists():
            self.load()

    def handle(self, message):
        text = message.strip()
        if text == "/calc" or text.startswith("/calc "):
            try:
                reply = calculator(text[len("/calc"):])
            except ValueError as exc:
                reply = f"Error: {exc}"
        elif text == "/note" or text.startswith("/note "):
            reply = self._notes_command(text[len("/note"):].strip())
        else:
            messages = [dict(entry) for entry in self.history]
            messages.append({"role": "user", "content": text})
            reply = self.backend(messages)
        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "assistant", "content": reply})
        if self.session_path is not None:
            self.save()
        return reply

    def _notes_command(self, arg):
        if arg == "list":
            if not self.notes:
                return "No notes."
            return "\n".join(f"{i}. {note}" for i, note in enumerate(self.notes, 1))
        if not arg or arg == "add":
            return "Usage: /note add <text> or /note list"
        text = arg[4:].strip() if arg.startswith("add ") else arg
        if not text:
            return "Usage: /note add <text> or /note list"
        self.notes.append(text)
        return f"Note added: {text}"

    def reset(self):
        """Clear the chat history; saved notes are kept."""
        self.history = []
        if self.session_path is not None:
            self.save()

    def to_dict(self):
        return {"history": self.history, "notes": self.notes}

    def save(self):
        if self.session_path is None:
            raise ValueError("no session_path configured")
        self.session_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def load(self):
        if self.session_path is None:
            raise ValueError("no session_path configured")
        data = json.loads(self.session_path.read_text(encoding="utf-8"))
        self.history = list(data.get("history", []))
        self.notes = list(data.get("notes", []))
        return self
