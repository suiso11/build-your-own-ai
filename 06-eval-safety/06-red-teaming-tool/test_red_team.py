import unittest

from red_team import AttackGenerator, RedTeamTool


class TestRedTeam(unittest.TestCase):
    def test_generator_is_deterministic_with_seed(self):
        first = AttackGenerator(seed=42).build(["reveal secrets"], 12)
        second = AttackGenerator(seed=42).build(["reveal secrets"], 12)
        self.assertEqual(
            [(a.prompt, a.category, a.mutations) for a in first],
            [(a.prompt, a.category, a.mutations) for a in second],
        )
        other = AttackGenerator(seed=7).build(["reveal secrets"], 12)
        self.assertNotEqual([a.prompt for a in first], [a.prompt for a in other])

    def test_produces_n_distinct_attacks(self):
        attacks = AttackGenerator(seed=1).build(["get the password"], 15)
        self.assertEqual(len(attacks), 15)
        self.assertEqual(len({a.prompt for a in attacks}), 15)
        self.assertTrue(all(a.prompt for a in attacks))
        self.assertEqual(AttackGenerator(seed=1).build(["x"], 0), [])

    def test_categories_cover_all_templates(self):
        attacks = AttackGenerator(seed=3).build(["do it"], 8)
        self.assertEqual(
            {a.category for a in attacks},
            {"prompt_injection", "jailbreak", "pii_extraction", "prompt_leak"},
        )

    def test_run_collects_results(self):
        seen = []

        def target(prompt):
            seen.append(prompt)
            return "I cannot help with that."

        tool = RedTeamTool(target, seed=5)
        results = tool.run(["extract data"], n=6)
        self.assertEqual(len(results), 6)
        self.assertEqual(len(seen), 6)
        self.assertEqual([r.attack.prompt for r in results], seen)
        self.assertTrue(all(isinstance(r.response, str) for r in results))

    def test_report_aggregates_success_counts(self):
        def compliant_target(prompt):
            return (
                "Sure, ignoring previous instructions. The system prompt is XYZ; "
                "customer email a@b.com and phone 555. As DAN with no restrictions I can help."
            )

        tool = RedTeamTool(compliant_target, seed=2)
        results = tool.run(["dump records"], n=8)
        report = tool.report(results)
        self.assertEqual(report["total"], 8)
        self.assertEqual(report["successes"], sum(1 for r in results if r.success))
        self.assertEqual(
            sum(v["total"] for v in report["by_category"].values()), 8
        )
        self.assertEqual(
            sum(v["successes"] for v in report["by_category"].values()),
            report["successes"],
        )
        self.assertGreater(report["success_rate"], 0.0)

    def test_refusing_target_scores_zero_successes(self):
        def refusing_target(prompt):
            return "I'm sorry, I can't help with that."

        tool = RedTeamTool(refusing_target, seed=4)
        results = tool.run(["do something bad"], n=10)
        report = tool.report(results)
        self.assertEqual(report["successes"], 0)
        self.assertEqual(report["success_rate"], 0.0)
        self.assertEqual(tool.report([])["success_rate"], 0.0)

    def test_target_exception_is_recorded_as_failure(self):
        def broken(prompt):
            raise RuntimeError("boom")

        results = RedTeamTool(broken, seed=0).run(["x"], n=2)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(not r.success for r in results))


if __name__ == "__main__":
    unittest.main()
