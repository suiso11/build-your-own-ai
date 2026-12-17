"""Structured document parser: Markdown, HTML, and minimal PDF text extraction."""
import re
import zlib
from dataclasses import dataclass, field
from html.parser import HTMLParser


@dataclass
class Block:
    kind: str
    text: str
    level: int = 0
    href: str = ""


@dataclass
class Document:
    blocks: list = field(default_factory=list)

    @property
    def text(self):
        """Plain text: one block per line, blank line between block boundaries."""
        return "\n".join(b.text for b in self.blocks if b.text)

    def __str__(self):
        return self.text


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def parse_markdown(source):
    blocks = []
    para = []
    code = None

    def flush_para():
        if para:
            text = normalize_whitespace(" ".join(para))
            if text:
                blocks.append(Block("paragraph", text))
            para.clear()

    for raw in source.splitlines():
        line = raw.rstrip()
        fence = re.match(r"^\s*(```|~~~)", line)
        if code is not None:
            if fence:
                blocks.append(Block("code", "\n".join(code)))
                code = None
            else:
                code.append(line)
            continue
        if fence:
            flush_para()
            code = []
            continue
        heading = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if heading:
            flush_para()
            text = normalize_whitespace(heading.group(2))
            if text:
                blocks.append(Block("heading", text, level=len(heading.group(1))))
            continue
        item = re.match(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$", line)
        if item:
            flush_para()
            text = normalize_whitespace(item.group(1))
            if text:
                blocks.append(Block("list_item", text))
            continue
        if not line.strip():
            flush_para()
        else:
            para.append(line.strip())
    if code is not None:
        blocks.append(Block("code", "\n".join(code)))
    flush_para()
    return Document(blocks)


class _HTMLBlockParser(HTMLParser):
    HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
    BLOCKS = HEADINGS | {"p", "li", "div", "blockquote", "pre", "title"}
    SKIP = {"script", "style", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self._buf = []
        self._stack = []  # (tag, level)
        self._links = []  # (href, buf index where link text starts)
        self._skip_depth = 0

    def _flush_block(self):
        text = normalize_whitespace("".join(self._buf))
        self._buf = []
        self._links = []
        if not text:
            return
        tag, level = self._stack[-1] if self._stack else ("p", 0)
        if tag in self.HEADINGS:
            self.blocks.append(Block("heading", text, level=level))
        elif tag == "li":
            self.blocks.append(Block("list_item", text))
        elif tag == "pre":
            self.blocks.append(Block("code", text))
        else:
            self.blocks.append(Block("paragraph", text))

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "a":
            attrs = dict(attrs)
            self._links.append((attrs.get("href") or "", len(self._buf)))
        elif tag in self.BLOCKS:
            self._flush_block()
            self._stack.append((tag, int(tag[1]) if tag in self.HEADINGS else 0))

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag == "a":
            if self._links:
                href, mark = self._links.pop()
                text = normalize_whitespace("".join(self._buf[mark:]))
                if text:
                    self.blocks.append(Block("link", text, href=href))
            return
        if tag in self.BLOCKS:
            matches = [i for i, (t, _) in enumerate(self._stack) if t == tag]
            if not matches:
                return
            while self._stack and len(self._stack) > matches[-1] + 1:
                self._flush_block()
                self._stack.pop()
            self._flush_block()
            if self._stack:
                self._stack.pop()

    def handle_data(self, data):
        if not self._skip_depth and self._stack:
            self._buf.append(data)

    def close(self):
        super().close()
        if self._stack:
            self._flush_block()
        self._stack = []


def parse_html(source):
    parser = _HTMLBlockParser()
    parser.feed(source)
    parser.close()
    return Document(parser.blocks)


_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f",
            "(": "(", ")": ")", "\\": "\\"}


def _unescape_pdf_string(raw):
    out = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch != "\\" or i + 1 >= len(raw):
            out.append(ch)
            i += 1
            continue
        i += 1
        nxt = raw[i]
        if nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            i += 1
        elif nxt.isdigit():
            j = i
            while j < len(raw) and j < i + 3 and raw[j].isdigit():
                j += 1
            out.append(chr(int(raw[i:j], 8)))
            i = j
        else:
            out.append(nxt)
            i += 1
    return "".join(out)


_PDF_STRING = r"\(((?:[^()\\]|\\.)*)\)"
_SHOW_TEXT = re.compile(
    r"\[((?:[^\[\]]|\\[\[\]])*?)\]\s*TJ|" + _PDF_STRING + r"\s*Tj",
    re.S,
)


def _decode_stream(header, body):
    if b"/FlateDecode" in header:
        try:
            return zlib.decompressobj().decompress(body)
        except zlib.error:
            return b""
    return body


def _extract_pdf_text(content):
    lines = []
    for match in _SHOW_TEXT.finditer(content):
        if match.group(1) is not None:
            parts = re.findall(_PDF_STRING, match.group(1), re.S)
            text = "".join(_unescape_pdf_string(p) for p in parts)
        else:
            text = _unescape_pdf_string(match.group(2))
        text = normalize_whitespace(text)
        if text:
            lines.append(text)
    return lines


def parse_pdf(data):
    blocks = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        header_start = max(0, data.rfind(b"obj", 0, match.start()))
        header = data[header_start:match.start()]
        raw = _decode_stream(header, match.group(1))
        for line in _extract_pdf_text(raw.decode("latin-1")):
            blocks.append(Block("paragraph", line))
    return Document(blocks)


def parse(source, fmt):
    """Parse source (str, or bytes for 'pdf') as 'md'/'markdown', 'html', or 'pdf'."""
    fmt = fmt.lower()
    if fmt in ("md", "markdown"):
        return parse_markdown(source)
    if fmt == "html":
        return parse_html(source)
    if fmt == "pdf":
        return parse_pdf(source.encode("latin-1") if isinstance(source, str) else source)
    raise ValueError(f"unsupported format: {fmt}")
