import unittest
import zlib

from document_parser import normalize_whitespace, parse, parse_html, parse_markdown, parse_pdf


def _make_pdf(content, flate=True):
    if flate:
        body = zlib.compress(content)
        filt = b" /Filter /FlateDecode"
    else:
        body = content
        filt = b""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Length " + str(len(body)).encode() + filt + b" >>\n"
        b"stream\n" + body + b"\nendstream\nendobj\n%%EOF\n"
    )


class DocumentParserTests(unittest.TestCase):
    def test_markdown_blocks(self):
        md = (
            "# Title\n\n"
            "First   line\nwraps here.\n\n"
            "- item one\n- item two\n\n"
            "```python\nx = 1  # keep   spaces\n```\n"
            "## Sub"
        )
        doc = parse_markdown(md)
        self.assertEqual(
            [(b.kind, b.level, b.text) for b in doc.blocks],
            [
                ("heading", 1, "Title"),
                ("paragraph", 0, "First line wraps here."),
                ("list_item", 0, "item one"),
                ("list_item", 0, "item two"),
                ("code", 0, "x = 1  # keep   spaces"),
                ("heading", 2, "Sub"),
            ],
        )
        self.assertIn("First line wraps here.", doc.text)

    def test_html_strips_tags_and_scripts(self):
        html = (
            "<html><head><style>body{color:red}</style><title>T</title></head><body>"
            "<h2>Hello  World</h2>"
            "<script>alert('bad')</script>"
            '<p>Some <b>bold</b> text &amp; <a href="https://x.test">link</a>.</p>'
            "</body></html>"
        )
        doc = parse_html(html)
        kinds = [b.kind for b in doc.blocks]
        self.assertIn("heading", kinds)
        self.assertIn("paragraph", kinds)
        self.assertIn("link", kinds)
        heading = next(b for b in doc.blocks if b.kind == "heading")
        self.assertEqual((heading.text, heading.level), ("Hello World", 2))
        link = next(b for b in doc.blocks if b.kind == "link")
        self.assertEqual((link.text, link.href), ("link", "https://x.test"))
        paragraph = next(b for b in doc.blocks if b.kind == "paragraph")
        self.assertEqual(paragraph.text, "Some bold text & link.")
        self.assertNotIn("alert", doc.text)
        self.assertNotIn("color:red", doc.text)

    def test_pdf_flate_stream(self):
        pdf = _make_pdf(b"BT /F1 12 Tf 72 720 Td (Hello Flate PDF) Tj ET", flate=True)
        doc = parse_pdf(pdf)
        self.assertEqual(doc.text, "Hello Flate PDF")

    def test_pdf_uncompressed_and_escapes(self):
        pdf = _make_pdf(b"BT (A\\(B\\) C) Tj ET", flate=False)
        self.assertEqual(parse_pdf(pdf).text, "A(B) C")

    def test_parse_dispatch_and_whitespace(self):
        self.assertEqual(parse("# Hi", "md").blocks[0].text, "Hi")
        self.assertEqual(parse("<p>a  b</p>", "html").text, "a b")
        with self.assertRaises(ValueError):
            parse("x", "docx")
        self.assertEqual(normalize_whitespace("  a \n\t b  "), "a b")


if __name__ == "__main__":
    unittest.main()
