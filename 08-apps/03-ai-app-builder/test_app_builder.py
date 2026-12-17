"""Tests for the static app builder."""

import tempfile
import unittest
from pathlib import Path

from app_builder import build_ui_spec, generate_app


class AppBuilderTest(unittest.TestCase):
    def test_login_prompt_produces_email_and_password(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_app(
                {"title": "Acme Login", "description": "A simple login page for members"},
                Path(tmp) / "app",
            )
            html = paths["html"].read_text(encoding="utf-8")
            css = paths["css"].read_text(encoding="utf-8")
        self.assertIn("<title>Acme Login</title>", html)
        self.assertIn('type="email"', html)
        self.assertIn('type="password"', html)
        self.assertIn('href="styles.css"', html)
        self.assertTrue(css.strip())

    def test_todo_prompt_has_input_and_add_button(self):
        spec = {"title": "Errands", "description": "A tiny todo list"}
        ui = build_ui_spec(spec)
        fields = [c for c in ui["components"] if c["type"] == "form"][0]["fields"]
        self.assertEqual([f["name"] for f in fields], ["task"])
        button = [c for c in ui["components"] if c["type"] == "button"][0]
        self.assertEqual(button["label"], "Add")
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_app(spec, Path(tmp) / "app")
            html = paths["html"].read_text(encoding="utf-8")
        self.assertIn("<input", html)
        self.assertIn(">Add</button>", html)

    def test_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "apps"
            with self.assertRaises(ValueError):
                generate_app({"title": "X", "description": "todo"}, "../escape")
            with self.assertRaises(ValueError):
                generate_app(
                    {"title": "X", "description": "todo"},
                    root / ".." / "escape",
                    root=root,
                )
            self.assertFalse((Path(tmp) / "escape").exists())

    def test_generation_is_deterministic(self):
        spec = {"title": "Notes", "description": "Todo list with tasks"}
        with tempfile.TemporaryDirectory() as tmp:
            first = generate_app(spec, Path(tmp) / "a")
            second = generate_app(spec, Path(tmp) / "b")
            self.assertEqual(first["html"].read_text(), second["html"].read_text())
            self.assertEqual(first["css"].read_text(), second["css"].read_text())

    def test_title_is_html_escaped(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_app(
                {"title": "<script>x</script>", "description": "notes"},
                Path(tmp) / "app",
            )
            html = paths["html"].read_text(encoding="utf-8")
        self.assertNotIn("<script>x</script>", html)
        self.assertIn("&lt;script&gt;x&lt;/script&gt;", html)


if __name__ == "__main__":
    unittest.main()
