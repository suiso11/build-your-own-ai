"""Minimal browser agent: HTML DOM parsing, in-memory pages, and scripted actions."""
import re
from html.parser import HTMLParser
from urllib.parse import urljoin

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img",
    "input", "link", "meta", "param", "source", "track", "wbr",
}


class UnknownURL(Exception):
    """Raised when the fetcher has no page for a URL."""


class LinkNotFound(Exception):
    """Raised when no link matches a click target."""


class FieldNotFound(Exception):
    """Raised when no form field matches a name."""


class DOMNode:
    def __init__(self, tag, attrs=None, parent=None):
        self.tag = tag
        self.attrs = dict(attrs or {})
        self.parent = parent
        self.children = []

    def text(self):
        parts = []

        def walk(node):
            for child in node.children:
                if isinstance(child, str):
                    parts.append(child)
                else:
                    walk(child)

        walk(self)
        return re.sub(r"\s+", " ", "".join(parts)).strip()

    def find_all(self, tag):
        found = []
        for child in self.children:
            if isinstance(child, DOMNode):
                if child.tag == tag:
                    found.append(child)
                found.extend(child.find_all(tag))
        return found


class _DOMParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = DOMNode("#document")
        self.stack = [self.root]

    def _make(self, tag, attrs):
        clean = {k.lower(): (v or "") for k, v in attrs}
        return DOMNode(tag.lower(), clean, self.stack[-1])

    def handle_starttag(self, tag, attrs):
        node = self._make(tag, attrs)
        self.stack[-1].children.append(node)
        if node.tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(self._make(tag, attrs))

    def handle_endtag(self, tag):
        tag = tag.lower()
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        if data:
            self.stack[-1].children.append(data)


def parse_html(html):
    parser = _DOMParser()
    parser.feed(html)
    parser.close()
    return parser.root


def find_links(root):
    return [
        {"text": a.text(), "href": a.attrs.get("href", "")}
        for a in root.find_all("a")
    ]


def find_forms(root):
    forms = []
    for form in root.find_all("form"):
        fields = []
        for node in form.find_all("input") + form.find_all("textarea"):
            name = node.attrs.get("name")
            if not name:
                continue
            if node.tag == "input":
                value = node.attrs.get("value", "")
                kind = node.attrs.get("type", "text")
            else:
                value = node.text()
                kind = "textarea"
            fields.append({"name": name, "type": kind, "value": value})
        forms.append({
            "action": form.attrs.get("action", ""),
            "method": form.attrs.get("method", "get"),
            "fields": fields,
        })
    return forms


class PageFetcher:
    """In-memory URL -> HTML map; never touches the network."""

    def __init__(self, pages=None):
        self.pages = dict(pages or {})

    def add(self, url, html):
        self.pages[url] = html

    def fetch(self, url):
        if url not in self.pages:
            raise UnknownURL(f"unknown url: {url}")
        return self.pages[url]


class BrowserAgent:
    def __init__(self, fetcher, start_url=None):
        self.fetcher = fetcher
        self.url = None
        self.root = DOMNode("#document")
        self.history = []
        if start_url is not None:
            self.goto(start_url)

    def goto(self, url):
        self.root = parse_html(self.fetcher.fetch(url))
        self.url = url
        self.history.append(("goto", url))
        return url

    def links(self):
        return find_links(self.root)

    def forms(self):
        return find_forms(self.root)

    def click(self, target):
        for link in self.links():
            if link["href"] == target or link["text"].lower() == target.strip().lower():
                return self.goto(urljoin(self.url or "", link["href"]))
        raise LinkNotFound(f"no link matching {target!r}")

    def fill(self, name, value):
        for node in self.root.find_all("input") + self.root.find_all("textarea"):
            if node.attrs.get("name") != name:
                continue
            if node.tag == "textarea":
                node.children = [value]
            else:
                node.attrs["value"] = value
            self.history.append(("fill", name, value))
            return value
        raise FieldNotFound(f"no form field named {name!r}")

    def extract(self):
        text = self.root.text()
        self.history.append(("extract", text))
        return text

    def run(self, script):
        """Execute a script of (action, *args) steps and return each result."""
        results = []
        for step in script:
            action, *args = step
            if action == "goto":
                results.append(self.goto(*args))
            elif action == "click":
                results.append(self.click(*args))
            elif action == "fill":
                results.append(self.fill(*args))
            elif action == "extract":
                results.append(self.extract())
            else:
                raise ValueError(f"unknown action: {action!r}")
        return results
