import json
import tempfile
import unittest
from pathlib import Path

from eval_harness import Case, check_output, export_json, run_eval, summarize


class EvalHarnessTests(unittest.TestCase):
    def test_pass_fail_counts_and_summary_rates(self):
        cases = [
            Case("upper", "hi", "HI", "exact", tags=("basic",)),
            Case("contains", "hi", "H", "contains", tags=("basic",)),
            Case("wrong", "hi", "bye", "exact", tags=("edge",)),
        ]
        results = run_eval(lambda p: p.upper(), cases)
        self.assertEqual([r.passed for r in results], [True, True, False])

        summary = summarize(results)
        self.assertEqual((summary["total"], summary["passed"], summary["failed"]), (3, 2, 1))
        self.assertAlmostEqual(summary["pass_rate"], 2 / 3)
        self.assertAlmostEqual(summary["by_tag"]["basic"]["pass_rate"], 1.0)
        self.assertAlmostEqual(summary["by_tag"]["edge"]["pass_rate"], 0.0)

    def test_model_exception_counted_as_failure(self):
        def boom(_prompt):
            raise RuntimeError("model exploded")

        results = run_eval(boom, [Case("boom", "x", "y")])
        self.assertFalse(results[0].passed)
        self.assertIsNone(results[0].output)
        self.assertIn("RuntimeError", results[0].error)
        self.assertEqual(summarize(results)["failed"], 1)

    def test_regex_and_callable_checkers(self):
        self.assertTrue(check_output("answer is 42", r"\d+", "regex"))
        self.assertFalse(check_output("no digits", r"\d+", "regex"))
        self.assertTrue(check_output("abc", None, lambda s: s.startswith("a")))
        self.assertTrue(check_output("abc", "b", lambda s: "b" in s))

        results = run_eval(lambda p: "value=42", [
            Case("num", "q", r"\d+", "regex"),
            Case("bad_pattern", "q", r"[", "regex"),
        ])
        self.assertTrue(results[0].passed)
        self.assertFalse(results[1].passed)
        self.assertIn("unterminated character set", results[1].error)

    def test_export_json(self):
        results = run_eval(lambda p: p, [Case("echo", "hello", "hello", tags=("t",))])
        text = export_json(results)
        data = json.loads(text)
        self.assertEqual(data[0]["name"], "echo")
        self.assertTrue(data[0]["passed"])
        self.assertEqual(data[0]["tags"], ["t"])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            export_json(results, path)
            self.assertEqual(json.loads(path.read_text()), data)

    def test_empty_summary(self):
        self.assertEqual(summarize([])["pass_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
