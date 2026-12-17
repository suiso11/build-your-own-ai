import threading
import unittest

from orchestrator import Orchestrator, Task


class OrchestratorTests(unittest.TestCase):
    def test_dependency_order_and_context(self):
        events = []
        orch = Orchestrator()
        orch.register("work", lambda task, ctx: (events.append(f"{task}:{sorted(ctx)}"), f"{task}!")[1])
        results = orch.run([
            Task("c", "work", "c", depends_on=("a", "b")),
            Task("a", "work", "a"),
            Task("b", "work", "b"),
        ])
        self.assertEqual(results["a"].output, "a!")
        self.assertEqual(results["c"].output, "c!")
        self.assertEqual(events[-1], "c:['a', 'b']")
        self.assertLess(events.index("a:[]"), events.index("c:['a', 'b']"))
        self.assertLess(events.index("b:[]"), events.index("c:['a', 'b']"))
        self.assertTrue(all(r.status == "ok" for r in results.values()))

    def test_independent_tasks_run_in_parallel(self):
        barrier = threading.Barrier(2)
        orch = Orchestrator(max_workers=2)

        def sync(task, ctx):
            barrier.wait(timeout=5)
            return task

        orch.register("sync", sync)
        results = orch.run([
            Task("left", "sync", "left"),
            Task("right", "sync", "right"),
        ])
        self.assertEqual(results["left"].output, "left")
        self.assertEqual(results["right"].output, "right")

    def test_failure_propagates_to_dependents(self):
        ran = []
        orch = Orchestrator()
        orch.register("boom", lambda task, ctx: (_ for _ in ()).throw(ValueError("boom")))
        orch.register("ok", lambda task, ctx: ran.append(task) or "ok")
        results = orch.run([
            Task("root", "boom", "root"),
            Task("child", "ok", "child", depends_on=("root",)),
            Task("grandchild", "ok", "grandchild", depends_on=("child",)),
            Task("sibling", "ok", "sibling"),
        ])
        self.assertEqual(results["root"].status, "failed")
        self.assertIn("boom", results["root"].error)
        self.assertEqual(results["child"].status, "failed")
        self.assertIn("root", results["child"].error)
        self.assertEqual(results["grandchild"].status, "failed")
        self.assertEqual(results["sibling"].status, "ok")
        self.assertEqual(ran, ["sibling"])

    def test_duplicate_and_cycle_detection(self):
        orch = Orchestrator()
        orch.register("noop", lambda task, ctx: task)
        with self.assertRaises(ValueError):
            orch.run([Task("dup", "noop"), Task("dup", "noop")])
        with self.assertRaises(ValueError):
            orch.run([
                Task("a", "noop", depends_on=("c",)),
                Task("b", "noop", depends_on=("a",)),
                Task("c", "noop", depends_on=("b",)),
            ])
        with self.assertRaises(ValueError):
            orch.run([Task("a", "noop", depends_on=("a",))])


if __name__ == "__main__":
    unittest.main()
