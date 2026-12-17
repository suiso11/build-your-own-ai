"""Generate a small static web app (index.html + styles.css) from a text spec."""

import html
import re
from pathlib import Path

STYLES = """\
:root { color-scheme: light; }
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: system-ui, sans-serif;
  background: #f5f6f8;
  color: #1c2430;
}
.app {
  max-width: 32rem;
  margin: 3rem auto;
  padding: 2rem;
  background: #fff;
  border-radius: 12px;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
}
h1 { margin-top: 0; }
.description { color: #55606e; }
.field { display: grid; gap: 0.35rem; margin-bottom: 1rem; }
input {
  width: 100%;
  padding: 0.6rem 0.7rem;
  border: 1px solid #c3cad4;
  border-radius: 8px;
  font: inherit;
}
button {
  padding: 0.65rem 1.1rem;
  border: 0;
  border-radius: 8px;
  background: #2b6cb0;
  color: #fff;
  font: inherit;
  cursor: pointer;
}
.items { margin-top: 1.5rem; padding-left: 1.2rem; }
"""

_LOGIN_KEYWORDS = ("login", "log in", "sign in", "signin")
_TODO_KEYWORDS = ("todo", "to-do", "task", "checklist")


def build_ui_spec(spec):
    """Turn a spec dict with title/description into a deterministic UI spec."""
    title = str(spec.get("title") or "My App").strip() or "My App"
    description = str(spec.get("description") or "").strip()
    text = f"{title} {description}".lower()

    if any(keyword in text for keyword in _LOGIN_KEYWORDS):
        fields = [
            {"name": "email", "label": "Email", "input_type": "email"},
            {"name": "password", "label": "Password", "input_type": "password"},
        ]
        button_label = "Log in"
        list_id = "items"
    elif any(keyword in text for keyword in _TODO_KEYWORDS):
        fields = [{"name": "task", "label": "Task", "input_type": "text"}]
        button_label = "Add"
        list_id = "todos"
    else:
        fields = [{"name": "text", "label": "Text", "input_type": "text"}]
        button_label = "Submit"
        list_id = "items"

    return {
        "title": title,
        "description": description,
        "components": [
            {"type": "heading", "text": title},
            {"type": "form", "id": "app-form", "fields": fields},
            {"type": "button", "label": button_label, "form": "app-form"},
            {"type": "list", "id": list_id, "items": []},
        ],
    }


def render_html(ui):
    """Render a UI spec to a standalone HTML document."""
    title = html.escape(ui["title"])
    lines = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        f"<title>{title}</title>",
        '<link rel="stylesheet" href="styles.css">',
        "</head>",
        "<body>",
        '<main class="app">',
    ]
    for comp in ui["components"]:
        kind = comp["type"]
        if kind == "heading":
            lines.append(f'<h1>{html.escape(comp["text"])}</h1>')
            if ui.get("description"):
                lines.append(f'<p class="description">{html.escape(ui["description"])}</p>')
        elif kind == "form":
            form_id = html.escape(comp["id"], quote=True)
            lines.append(f'<form id="{form_id}">')
            for field in comp["fields"]:
                name = html.escape(field["name"], quote=True)
                label = html.escape(field["label"])
                input_type = html.escape(field["input_type"], quote=True)
                lines.append('  <div class="field">')
                lines.append(f'    <label for="{name}">{label}</label>')
                lines.append(f'    <input id="{name}" name="{name}" type="{input_type}" required>')
                lines.append("  </div>")
            lines.append("</form>")
        elif kind == "button":
            form_id = html.escape(comp["form"], quote=True)
            lines.append(
                f'<button type="submit" form="{form_id}">{html.escape(comp["label"])}</button>'
            )
        elif kind == "list":
            list_id = html.escape(comp["id"], quote=True)
            items = "".join(
                f"<li>{html.escape(str(item))}</li>" for item in comp.get("items", [])
            )
            lines.append(f'<ul id="{list_id}" class="items">{items}</ul>')

    lines.extend(['</main>', "</body>", "</html>", ""])
    return "\n".join(lines)


def generate_app(spec, target_dir, *, root=None):
    """Write index.html and styles.css into target_dir; reject path traversal."""
    target = Path(target_dir)
    if ".." in target.parts:
        raise ValueError("path traversal is not allowed")
    if root is not None:
        root_path = Path(root).resolve()
        resolved = target.resolve()
        if resolved != root_path and root_path not in resolved.parents:
            raise ValueError("target directory escapes root")

    html_text = render_html(build_ui_spec(spec))
    target.mkdir(parents=True, exist_ok=True)
    html_path = target / "index.html"
    css_path = target / "styles.css"
    html_path.write_text(html_text, encoding="utf-8")
    css_path.write_text(STYLES, encoding="utf-8")
    return {"html": html_path, "css": css_path}
