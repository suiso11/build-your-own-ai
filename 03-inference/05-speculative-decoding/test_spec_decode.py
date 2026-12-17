import random
import unittest

from spec_decode import DecodeResult, _argmax, speculative_decode


class TestSpecDecode(unittest.TestCase):
    def test_greedy_matches_target_for_seeds(self):
        target = [
            [0.1, 0.7, 0.2],
            [0.6, 0.3, 0.1],
            [0.2, 0.2, 0.6],
            [0.9, 0.05, 0.05],
        ]
        draft = [list(p) for p in target]
        plain = [_argmax(p) for p in target]
        for seed in range(5):
            res = speculative_decode(target, draft, rng=random.Random(seed), greedy=True)
            self.assertEqual(res.tokens, plain)
            self.assertEqual(res.accepted, 4)
            self.assertEqual(res.acceptance_rate, 1.0)

    def test_greedy_mismatch_still_matches_target_prefix(self):
        target = [[0.1, 0.9], [0.8, 0.2], [0.4, 0.6]]
        draft = [[0.1, 0.9], [0.2, 0.8], [0.1, 0.9]]  # second draft token disagrees
        res = speculative_decode(target, draft, rng=random.Random(1), greedy=True)
        self.assertEqual(res.tokens, [_argmax(p) for p in target[:2]])
        self.assertEqual(res.accepted, 1)

    def test_acceptance_rate_reported_and_rejection_resamples(self):
        target = [[0.0, 1.0], [0.0, 1.0]]
        draft = [[1.0, 0.0], [1.0, 0.0]]
        res = speculative_decode(target, draft, rng=random.Random(0))
        self.assertEqual(res.tokens, [1])
        self.assertEqual(res.accepted, 0)
        self.assertEqual(res.proposed, 2)
        self.assertEqual(res.acceptance_rate, 0.0)

        same = speculative_decode([[0.5, 0.5]] * 3, [[0.5, 0.5], [0.5, 0.5]],
                                  rng=random.Random(2))
        self.assertEqual(same.accepted, 2)
        self.assertEqual(same.proposed, 2)
        self.assertEqual(same.acceptance_rate, 1.0)
        self.assertEqual(len(same.tokens), 3)

    def test_outputs_valid_token_ids(self):
        target = [[0.2, 0.5, 0.3]] * 5
        draft = [[0.4, 0.3, 0.3]] * 4
        for seed in range(20):
            res = speculative_decode(target, draft, rng=random.Random(seed))
            self.assertIsInstance(res, DecodeResult)
            self.assertTrue(1 <= len(res.tokens) <= 5)
            self.assertTrue(all(isinstance(t, int) and 0 <= t < 3 for t in res.tokens))
            self.assertLessEqual(res.accepted, 4)

    def test_empty_draft(self):
        target = [[0.0, 0.2, 0.8]]
        greedy = speculative_decode(target, [], rng=random.Random(0), greedy=True)
        self.assertEqual(greedy.tokens, [2])
        self.assertEqual(greedy.accepted, 0)
        self.assertEqual(greedy.acceptance_rate, 0.0)
        sampled = speculative_decode(target, [], rng=random.Random(0))
        self.assertEqual(sampled.tokens, [2])
        self.assertEqual(sampled.accepted, 0)


if __name__ == "__main__":
    unittest.main()
