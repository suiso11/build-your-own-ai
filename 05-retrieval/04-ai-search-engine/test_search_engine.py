import unittest

from search_engine import SearchEngine, parse_html


class SearchEngineTest(unittest.TestCase):
    def setUp(self):
        self.pages = {
            "http://example.com/": (
                "<html><head><title>Home</title></head><body>"
                "<a href='/python'>Python</a><script>var secret = 'zebra';</script>"
                "</body></html>"
            ),
            "http://example.com/python": (
                "<html><head><title>Python Guide</title></head><body>"
                "Python is a programming language. Great for beginners and data work."
                "</body></html>"
            ),
            "http://example.com/cooking": (
                "<html><head><title>Cooking</title></head><body>"
                "Recipes for soup and bread.</body></html>"
            ),
        }
        self.engine = SearchEngine()
        for url, html in self.pages.items():
            self.engine.add_page(url, html)

    def test_html_extraction(self):
        parsed = parse_html("<title> Hello  World </title><p>Body <b>text</b></p><script>x()</script>")
        self.assertEqual(parsed["title"], "Hello World")
        self.assertEqual(parsed["text"], "Body text")

    def test_crawl_reaches_linked_pages_only(self):
        visited = self.engine.crawl("http://example.com/")
        self.assertEqual(visited, ["http://example.com/", "http://example.com/python"])
        self.assertNotIn("http://example.com/cooking", self.engine._docs)
        limited = SearchEngine()
        for url, html in self.pages.items():
            limited.add_page(url, html)
        self.assertEqual(limited.crawl("http://example.com/", max_pages=1), ["http://example.com/"])

    def test_bm25_ranks_relevant_page_first(self):
        self.engine.crawl("http://example.com/")
        results = self.engine.search("  PYTHON   language ")
        self.assertEqual(results[0][0], "http://example.com/python")
        self.assertGreater(results[0][1], results[1][1])

    def test_snippet_contains_matched_term(self):
        self.engine.crawl("http://example.com/")
        url, _, snippet = self.engine.search("language", top_k=1)[0]
        self.assertEqual(url, "http://example.com/python")
        self.assertIn("language", snippet.lower())

    def test_title_only_match_and_no_results(self):
        self.engine.crawl("http://example.com/cooking")
        results = self.engine.search("cooking")
        self.assertEqual(results[0][0], "http://example.com/cooking")
        self.assertIn("cooking", results[0][2].lower())
        self.assertEqual(self.engine.search("xylophone"), [])
        self.assertEqual(self.engine.search("   "), [])
        self.assertEqual(self.engine.rewrite_query("  Hello   WORLD "), "hello world")

    def test_script_content_not_indexed(self):
        self.engine.crawl("http://example.com/")
        self.assertEqual(self.engine.search("zebra"), [])


if __name__ == "__main__":
    unittest.main()
