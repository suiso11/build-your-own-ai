import unittest

from browser_agent import (
    BrowserAgent,
    FieldNotFound,
    LinkNotFound,
    PageFetcher,
    UnknownURL,
    parse_html,
)

BASE = "http://example.test"
PAGES = {
    f"{BASE}/home": (
        "<html><body><h1>Welcome</h1>"
        '<p>Read the <a href="/about">About</a> page or '
        '<a href="/signup">sign up</a>.</p></body></html>'
    ),
    f"{BASE}/about": "<html><body><h1>About us</h1><p>We build tiny browsers.</p></body></html>",
    f"{BASE}/signup": (
        '<html><body><form action="/done" method="post">'
        '<input name="email" type="email" value="">'
        '<textarea name="bio">hi</textarea>'
        '<input type="hidden" name="ignored">'
        "</form></body></html>"
    ),
}


class BrowserAgentTest(unittest.TestCase):
    def make_agent(self):
        return BrowserAgent(PageFetcher(PAGES), start_url=f"{BASE}/home")

    def test_click_navigates_link_by_text(self):
        agent = self.make_agent()
        self.assertIn("Welcome", agent.extract())
        self.assertEqual(agent.click("about"), f"{BASE}/about")
        self.assertEqual(agent.url, f"{BASE}/about")
        self.assertIn("We build tiny browsers", agent.extract())

    def test_fill_updates_form_field(self):
        agent = self.make_agent()
        agent.goto(f"{BASE}/signup")
        agent.fill("email", "dev@example.test")
        agent.fill("bio", "hello world")
        fields = {f["name"]: f for f in agent.forms()[0]["fields"]}
        self.assertEqual(fields["email"]["value"], "dev@example.test")
        self.assertEqual(fields["bio"]["value"], "hello world")
        with self.assertRaises(FieldNotFound):
            agent.fill("missing", "x")

    def test_extract_and_links(self):
        agent = self.make_agent()
        self.assertEqual([link["text"] for link in agent.links()], ["About", "sign up"])
        self.assertEqual(agent.links()[0]["href"], "/about")
        self.assertIn("Read the About page", agent.extract())

    def test_unknown_url_and_link_errors(self):
        agent = self.make_agent()
        with self.assertRaises(UnknownURL):
            agent.goto(f"{BASE}/missing")
        with self.assertRaises(LinkNotFound):
            agent.click("nonexistent")

    def test_scripted_run(self):
        agent = self.make_agent()
        results = agent.run([("click", "About"), ("extract",)])
        self.assertEqual(results[0], f"{BASE}/about")
        self.assertIn("About us", results[1])

    def test_parse_html_attributes_and_text(self):
        root = parse_html('<div id="x" data-k="v"><span>hi</span> there</div>')
        node = root.find_all("div")[0]
        self.assertEqual(node.attrs["id"], "x")
        self.assertEqual(node.text(), "hi there")


if __name__ == "__main__":
    unittest.main()
