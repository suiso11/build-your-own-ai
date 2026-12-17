import unittest

from code_reviewer import parse_unified_diff, report_markdown, review_diff

DIRTY_DIFF = """\
diff --git a/app.py b/app.py
index 1111111..2222222 100644
--- a/app.py
+++ b/app.py
@@ -1,3 +1,7 @@
 import os
-x = eval(old_input)
+y = eval(user_input)
+try:
+    risky()
+except:
+    pass
+RUN = True
"""

CLEAN_DIFF = """\
diff --git a/utils.py b/utils.py
--- a/utils.py
+++ b/utils.py
@@ -1,2 +1,2 @@
 import os
-x = 1
+x = 2
"""


class TestCodeReviewer(unittest.TestCase):
    def test_detects_eval_and_bare_except_with_line_numbers(self):
        findings = review_diff(DIRTY_DIFF)
        rules = {(f.file, f.line, f.rule) for f in findings}
        self.assertIn(("app.py", 2, "eval-exec"), rules)
        self.assertIn(("app.py", 5, "bare-except"), rules)
        self.assertEqual(len(findings), 2)

    def test_removed_lines_ignored(self):
        diff = """\
--- a/app.py
+++ b/app.py
@@ -1,3 +1,3 @@
-x = eval(unsafe)
+y = 1
-z = 2
+z = 3
"""
        self.assertEqual(review_diff(diff), [])

    def test_clean_diff_has_no_findings(self):
        findings = review_diff(CLEAN_DIFF)
        self.assertEqual(findings, [])
        report = report_markdown(findings)
        self.assertIn("No issues found", report)
        self.assertNotIn("| Severity |", report)

    def test_long_line_mutable_default_todo_and_print(self):
        long_expr = "x = " + "+".join(["1"] * 60)
        diff = f"""\
--- a/lib.py
+++ b/lib.py
@@ -1,1 +1,5 @@
+def add(items=[]):
+    print(items)
+    # TODO: fix me
+    {long_expr}
"""
        rules = {f.rule for f in review_diff(diff)}
        self.assertEqual(
            rules,
            {"mutable-default", "print-in-library", "todo-fixme", "long-line"},
        )

    def test_findings_ranked_by_severity(self):
        diff = """\
--- a/lib.py
+++ b/lib.py
@@ -1,1 +1,4 @@
+print("debug")
+def f(x=[]):
+    return x
+x = eval(data)
"""
        findings = review_diff(diff)
        severities = [f.severity for f in findings]
        self.assertEqual(severities[0], "critical")
        self.assertEqual(severities[-1], "low")
        self.assertEqual(
            severities,
            sorted(severities, key=lambda s: {"critical": 0, "high": 1, "medium": 2, "low": 3}[s]),
        )

    def test_report_renders_findings(self):
        findings = review_diff(DIRTY_DIFF)
        report = report_markdown(findings)
        self.assertIn("# Code Review Report", report)
        self.assertIn("app.py", report)
        self.assertIn("eval-exec", report)
        self.assertIn("bare-except", report)
        self.assertIn("critical: 1", report)

    def test_parser_tracks_line_numbers_across_hunks_and_deleted_file(self):
        diff = """\
diff --git a/deleted.py b/deleted.py
--- a/deleted.py
+++ /dev/null
@@ -1,2 +0,0 @@
-a = 1
-b = 2
diff --git a/kept.py b/kept.py
--- a/kept.py
+++ b/kept.py
@@ -10,2 +10,3 @@
 ctx = 0
+added = 1
 ctx2 = 2
"""
        added = parse_unified_diff(diff)
        self.assertEqual([(a.file, a.line, a.content) for a in added], [("kept.py", 11, "added = 1")])


if __name__ == "__main__":
    unittest.main()
