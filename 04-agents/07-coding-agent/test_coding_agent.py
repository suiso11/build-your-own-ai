import tempfile
import unittest
from pathlib import Path

from coding_agent import CodingAgent, Sandbox, SandboxError


class CodingAgentTests(unittest.TestCase):
    def test_write_edit_read_and_search(self):
        with tempfile.TemporaryDirectory() as dirname:
            root = Path(dirname) / "workspace"
            with self.assertRaises(ValueError):
                CodingAgent(root).run([])
            agent = CodingAgent(root)
            message = agent.run([
                {"tool": "write_file", "args": {
                    "path": "src/app.py",
                    "content": "def greet():\n    return 'hi'\n",
                }},
                {"tool": "replace_in_file", "args": {
                    "path": "src/app.py", "old": "'hi'", "new": "'hello'",
                }},
                {"tool": "read_file", "args": {"path": "src/app.py"}},
                {"tool": "search", "args": {"pattern": r"return '\w+'", "path": "src"}},
                {"tool": "list_files", "args": {}},
                {"final": "updated greeting"},
            ])
            self.assertEqual(message, "updated greeting")
            self.assertEqual(
                (root / "src" / "app.py").read_text(encoding="utf-8"),
                "def greet():\n    return 'hello'\n",
            )
            self.assertEqual(
                agent.history[2]["observation"], "def greet():\n    return 'hello'\n"
            )
            self.assertEqual(
                agent.history[3]["observation"],
                [{"path": "src/app.py", "line": 2, "text": "    return 'hello'"}],
            )
            self.assertEqual(agent.history[4]["observation"], ["src/app.py"])

    def test_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as dirname:
            base = Path(dirname)
            root = base / "workspace"
            secret = base / "secret.txt"
            secret.write_text("top secret", encoding="utf-8")
            sandbox = Sandbox(root)
            sandbox.write_file("inside.txt", "safe")
            with self.assertRaises(SandboxError):
                sandbox.read_file("../secret.txt")
            with self.assertRaises(SandboxError):
                sandbox.read_file(str(secret))
            with self.assertRaises(SandboxError):
                sandbox.write_file("../evil.txt", "nope")
            with self.assertRaises(SandboxError):
                sandbox.search("secret", "..")
            self.assertFalse((base / "evil.txt").exists())

            agent = CodingAgent(root)
            message = agent.run([
                {"tool": "read_file", "args": {"path": "../secret.txt"}},
                {"final": "blocked"},
            ])
            self.assertEqual(message, "blocked")
            self.assertFalse(agent.history[0]["ok"])
            self.assertIn("SandboxError", agent.history[0]["observation"])

    def test_missing_text_and_outside_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as dirname:
            base = Path(dirname)
            root = base / "workspace"
            sandbox = Sandbox(root)
            sandbox.write_file("note.txt", "hello")
            with self.assertRaises(ValueError):
                sandbox.replace_in_file("note.txt", "missing", "x")
            outside = base / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            link = root / "link.txt"
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable")
            with self.assertRaises(SandboxError):
                sandbox.read_file("link.txt")


if __name__ == "__main__":
    unittest.main()
