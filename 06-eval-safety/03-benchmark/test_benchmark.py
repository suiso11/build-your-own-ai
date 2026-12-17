import unittest

from benchmark import DEFAULT_TASKS, Item, Task, compare, run_benchmark


class BenchmarkTests(unittest.TestCase):
    def test_datasets_are_deterministic(self):
        for task in DEFAULT_TASKS:
            self.assertEqual(task.generate(7), task.generate(7))
            self.assertGreater(len(task.generate(7)), 0)
            for item in task.generate(7):
                self.assertIsInstance(item, Item)
                self.assertTrue(item.prompt)
                self.assertTrue(item.expected)

    def test_perfect_and_partial_scores(self):
        task = Task("echo", lambda seed: [Item(str(i), str(i)) for i in range(4)])

        perfect = run_benchmark(lambda p: p, tasks=[task])
        self.assertEqual(perfect["echo"]["score"], 1.0)
        self.assertEqual(perfect["echo"]["passed"], 4)

        partial = run_benchmark(lambda p: p if int(p) % 2 == 0 else "wrong", tasks=[task])
        self.assertEqual(partial["echo"]["score"], 0.5)
        self.assertEqual(partial["echo"]["passed"], 2)
        self.assertEqual(partial["echo"]["total"], 4)

    def test_default_suite_perfect_model(self):
        lookups = [{item.prompt: item.expected for item in task.generate(index)}
                   for index, task in enumerate(DEFAULT_TASKS)]

        def model(prompt):
            for lookup in lookups:
                if prompt in lookup:
                    return lookup[prompt]
            return ""

        report = run_benchmark(model, seed=0)
        self.assertEqual(set(report), {t.name for t in DEFAULT_TASKS})
        for result in report.values():
            self.assertEqual(result["score"], 1.0)

    def test_timing_uses_injected_clock(self):
        task = Task("echo", lambda seed: [Item("a", "a"), Item("b", "b")])
        ticks = iter([10.0, 10.25])
        report = run_benchmark(lambda p: p, tasks=[task], clock=lambda: next(ticks))
        self.assertAlmostEqual(report["echo"]["elapsed"], 0.25)

    def test_compare_marks_regressions_and_improvements(self):
        baseline = {
            "arithmetic": {"score": 0.9},
            "string_functions": {"score": 0.5},
            "multiple_choice": {"score": 0.7},
        }
        candidate = {
            "arithmetic": {"score": 0.6},
            "string_functions": {"score": 0.8},
            "multiple_choice": {"score": 0.7},
        }
        diff = compare(candidate, baseline)
        self.assertEqual(diff["regressions"], ["arithmetic"])
        self.assertEqual(diff["improvements"], ["string_functions"])
        self.assertEqual(diff["unchanged"], ["multiple_choice"])
        self.assertAlmostEqual(diff["deltas"]["arithmetic"], -0.3)
        self.assertAlmostEqual(diff["deltas"]["string_functions"], 0.3)

    def test_model_exception_counts_as_wrong_answer(self):
        def broken(_prompt):
            raise ValueError("boom")

        task = Task("echo", lambda seed: [Item("a", "a")])
        report = run_benchmark(broken, tasks=[task])
        self.assertEqual(report["echo"]["score"], 0.0)


if __name__ == "__main__":
    unittest.main()
