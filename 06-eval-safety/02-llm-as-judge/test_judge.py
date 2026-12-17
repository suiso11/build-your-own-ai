import unittest

from judge import (
    agreement_stats,
    build_rubric_prompt,
    judge_pairwise,
    judge_score,
    parse_score,
    parse_winner,
)


def _split_pairwise(prompt):
    a = prompt.split("Response A:\n", 1)[1].split("\n\nResponse B:", 1)[0].strip()
    b = prompt.split("Response B:\n", 1)[1].split("\n\nEnd with", 1)[0].strip()
    return a, b


def _truthful_judge(better):
    def judge(prompt):
        a, b = _split_pairwise(prompt)
        if a == b:
            return "Winner: tie"
        return "Winner: A" if a == better else "Winner: B"
    return judge


class JudgeTests(unittest.TestCase):
    def test_prompt_includes_rubric_response_and_task(self):
        prompt = build_rubric_prompt("Be accurate", "Paris is the capital", task="Capital of France?")
        self.assertIn("Be accurate", prompt)
        self.assertIn("Paris is the capital", prompt)
        self.assertIn("Capital of France?", prompt)

    def test_parse_score_formats(self):
        self.assertEqual(parse_score("Score: 4/5"), 4.0)
        self.assertEqual(parse_score("Reasoning...\nscore = 3 / 5"), 3.0)
        self.assertEqual(parse_score('{"score": 5, "reason": "great"}'), 5.0)
        self.assertEqual(parse_score("4/5"), 4.0)
        self.assertEqual(parse_score("Score: 0.8"), 0.8)
        with self.assertRaises(ValueError):
            parse_score("no numeric score here")

    def test_parse_winner_formats(self):
        self.assertEqual(parse_winner("Winner: A"), "A")
        self.assertEqual(parse_winner('{"winner": "b"}'), "B")
        self.assertEqual(parse_winner("Winner: tie"), "tie")
        self.assertEqual(parse_winner("Response B is better"), "B")
        with self.assertRaises(ValueError):
            parse_winner("cannot decide")

    def test_single_judge_score(self):
        seen = []

        def fake_judge(prompt):
            seen.append(prompt)
            return "Looks good.\nScore: 4/5"

        score = judge_score("Be correct", "42", fake_judge, task="2+2?")
        self.assertEqual(score, 4.0)
        self.assertIn("Be correct", seen[0])
        self.assertIn("42", seen[0])

    def test_swap_mitigation_is_symmetric_and_consistent_when_truthful(self):
        result = judge_pairwise(_truthful_judge("good"), "q", "good", "bad")
        self.assertEqual(result.winner, "A")
        self.assertFalse(result.inconsistent)
        self.assertEqual(result.votes, ("A", "A"))

        swapped = judge_pairwise(_truthful_judge("good"), "q", "bad", "good")
        self.assertEqual(swapped.winner, "B")
        self.assertFalse(swapped.inconsistent)

    def test_always_first_position_is_flagged_inconsistent(self):
        def biased_judge(_prompt):
            return "Winner: A"

        forward = judge_pairwise(biased_judge, "q", "one", "two")
        backward = judge_pairwise(biased_judge, "q", "two", "one")
        self.assertEqual(forward.winner, "tie")
        self.assertTrue(forward.inconsistent)
        self.assertEqual(forward.votes, ("A", "B"))
        self.assertEqual(backward.votes, ("A", "B"))
        self.assertEqual(forward.winner, backward.winner)
        self.assertEqual(forward.inconsistent, backward.inconsistent)

    def test_agreement_stats(self):
        stats = agreement_stats([4, 2, 5], [4, 3, 5])
        self.assertEqual(stats["total"], 3)
        self.assertAlmostEqual(stats["exact_agreement"], 2 / 3)
        self.assertAlmostEqual(stats["pass_agreement"], 2 / 3)
        self.assertAlmostEqual(stats["mae"], 1 / 3)
        with self.assertRaises(ValueError):
            agreement_stats([4], [4, 5])


if __name__ == "__main__":
    unittest.main()
