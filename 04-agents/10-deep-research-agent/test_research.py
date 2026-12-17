import unittest

from research import Planner, ResearchAgent, SearchBackend

DOCS = {
    "doc-python": (
        "Python is a high-level programming language. "
        "It emphasizes readable code and ships with a large standard library."
    ),
    "doc-python2": (
        "Many libraries extend Python for data science. "
        "Python runs on most operating systems."
    ),
    "doc-http": (
        "HTTP is an application protocol for transferring hypertext. "
        "HTTP requests and responses use methods and headers."
    ),
    "doc-git": (
        "Git is a distributed version control system. "
        "Git tracks changes in source code."
    ),
}


class ResearchTest(unittest.TestCase):
    def make_agent(self, **kwargs):
        return ResearchAgent(SearchBackend(DOCS), **kwargs)

    def test_planner_decomposes_subquestions(self):
        self.assertEqual(
            Planner().decompose("What is Python and how does HTTP work?"),
            ["What is Python", "how does HTTP work"],
        )
        self.assertEqual(Planner().decompose("What is Git?"), ["What is Git"])

    def test_multiple_subquestions_produce_notes_and_citations(self):
        report = self.make_agent(max_iterations=1).research(
            "What is Python and how does HTTP work?"
        )
        self.assertEqual(report.subquestions, ["What is Python", "how does HTTP work"])
        self.assertEqual(len(report.notes), 2)
        self.assertEqual({note["subquestion"] for note in report.notes}, set(report.subquestions))
        self.assertEqual(len(report.citations), 2)
        self.assertIn("[1]", report.text)
        self.assertIn("[2]", report.text)

    def test_citations_reference_valid_docs_and_spans(self):
        report = self.make_agent().research("What is Python and how does HTTP work?")
        self.assertGreaterEqual(len(report.citations), 2)
        for index, citation in enumerate(report.citations, start=1):
            doc_id = citation["doc_id"]
            start, end = citation["span"]
            self.assertIn(doc_id, DOCS)
            span_text = DOCS[doc_id][start:end]
            self.assertTrue(span_text)
            self.assertIn(span_text, report.text)
            self.assertIn(f"[{index}]", report.text)

    def test_max_iterations_limits_notes(self):
        question = "What is Python?"
        one = self.make_agent(max_iterations=1).research(question)
        two = self.make_agent(max_iterations=2).research(question)
        self.assertEqual(len(one.notes), 1)
        self.assertEqual(len(two.notes), 2)
        self.assertEqual(len({note["citation"]["doc_id"] for note in two.notes}), 2)

    def test_deterministic_output(self):
        question = "What is Python and how does HTTP work?"
        first = self.make_agent().research(question)
        second = self.make_agent().research(question)
        self.assertEqual(first.text, second.text)
        self.assertEqual(first.citations, second.citations)
        self.assertEqual(first.notes, second.notes)

    def test_no_result_handling(self):
        report = self.make_agent().research("What is quantum teleportation?")
        self.assertEqual(report.notes, [])
        self.assertEqual(report.citations, [])
        self.assertIn("No relevant documents found", report.text)
        self.assertEqual(SearchBackend(DOCS).search("quantum teleportation"), [])


if __name__ == "__main__":
    unittest.main()
