"""ReAct-style agent loop with a tool registry and JSON action protocol.

The model is any callable(messages) -> str returning either
{"tool": name, "args": {...}} or {"final": text} (possibly inside prose/fences).
Tool results and tool errors are appended to the message history for the model.
"""

import json

__all__ = ["ToolRegistry", "Agent", "parse_action"]


class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, name, fn):
        if not callable(fn):
            raise TypeError(f"tool {name!r} must be callable")
        self._tools[name] = fn
        return fn

    def names(self):
        return sorted(self._tools)

    def call(self, name, args):
        if name not in self._tools:
            raise LookupError(f"unknown tool: {name}")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise TypeError("tool args must be an object")
        return self._tools[name](**args)


def parse_action(text):
    """Extract the first JSON object action from model text (fenced or bare)."""
    if not isinstance(text, str):
        raise ValueError("model output must be text")
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            raise ValueError("no JSON action found in model output")
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, dict) and ("tool" in obj or "final" in obj):
            return obj
        idx = end


class Agent:
    def __init__(self, model, registry=None, max_steps=5, system_prompt=None):
        if not callable(model):
            raise TypeError("model must be callable")
        self.model = model
        self.registry = registry if registry is not None else ToolRegistry()
        self.max_steps = max_steps
        self.system_prompt = system_prompt

    def run(self, task):
        """Run the loop; return final text, trajectory, step count and stop reason."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": task})

        for step in range(1, self.max_steps + 1):
            reply = self.model(list(messages))
            if not isinstance(reply, str):
                raise TypeError("model must return assistant text")
            messages.append({"role": "assistant", "content": reply})

            try:
                action = parse_action(reply)
            except ValueError as exc:
                messages.append({
                    "role": "user",
                    "content": json.dumps({"ok": False, "error": f"invalid action: {exc}"}),
                })
                continue

            if "final" in action:
                return {
                    "final": str(action["final"]),
                    "trajectory": messages,
                    "steps": step,
                    "stopped": None,
                }

            tool = action.get("tool")
            args = action.get("args", {})
            try:
                if not isinstance(tool, str):
                    raise TypeError("action.tool must be a string")
                result = self.registry.call(tool, args)
                observation = {"ok": True, "result": result}
            except Exception as exc:
                observation = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            messages.append({
                "role": "tool",
                "name": tool if isinstance(tool, str) else "",
                "content": json.dumps(observation, default=str),
            })

        return {
            "final": None,
            "trajectory": messages,
            "steps": self.max_steps,
            "stopped": "max_steps",
        }
