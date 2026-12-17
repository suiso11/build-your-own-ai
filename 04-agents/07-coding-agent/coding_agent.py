"""Minimal coding agent: sandboxed workspace tools driven by scripted model actions."""
import re
from pathlib import Path


class SandboxError(ValueError):
    pass


class Sandbox:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, path):
        raw = Path(path)
        candidate = (raw if raw.is_absolute() else self.root / raw).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError:
            raise SandboxError(f"path escapes sandbox: {path}") from None
        return candidate

    def _relative(self, path):
        return self.resolve(path).relative_to(self.root).as_posix()

    def list_files(self, path="."):
        base = self.resolve(path)
        if not base.exists():
            return []
        if base.is_file():
            return [base.relative_to(self.root).as_posix()]
        return sorted(
            p.relative_to(self.root).as_posix() for p in base.rglob("*") if p.is_file()
        )

    def read_file(self, path):
        return self.resolve(path).read_text(encoding="utf-8")

    def write_file(self, path, content):
        target = self.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target.relative_to(self.root).as_posix()

    def replace_in_file(self, path, old, new):
        target = self.resolve(path)
        text = target.read_text(encoding="utf-8")
        if old not in text:
            raise ValueError(f"text not found in {path}")
        target.write_text(text.replace(old, new), encoding="utf-8")
        return target.relative_to(self.root).as_posix()

    def search(self, pattern, path="."):
        regex = re.compile(pattern)
        base = self.resolve(path)
        if base.is_file():
            files = [base]
        elif base.exists():
            files = sorted(p for p in base.rglob("*") if p.is_file())
        else:
            files = []
        hits = []
        for file in files:
            try:
                text = file.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    hits.append({
                        "path": file.relative_to(self.root).as_posix(),
                        "line": lineno,
                        "text": line,
                    })
        return hits


TOOLS = ("list_files", "read_file", "write_file", "replace_in_file", "search")


class CodingAgent:
    def __init__(self, root):
        self.sandbox = Sandbox(root)
        self.history = []

    def _execute(self, tool, args):
        if tool not in TOOLS:
            raise ValueError(f"unknown tool: {tool}")
        if not isinstance(args, dict):
            raise TypeError("tool args must be a dict")
        return getattr(self.sandbox, tool)(**args)

    def run(self, actions):
        for action in actions:
            if "final" in action:
                message = action["final"]
                self.history.append({"final": message})
                return message
            tool = action.get("tool")
            args = action.get("args", {})
            try:
                observation = self._execute(tool, args)
                ok = True
            except Exception as exc:
                observation = f"error: {type(exc).__name__}: {exc}"
                ok = False
            self.history.append({
                "tool": tool, "args": args, "ok": ok, "observation": observation,
            })
        raise ValueError("scripted actions ended without a final message")
