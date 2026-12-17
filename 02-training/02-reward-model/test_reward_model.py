import math
import unittest

from reward_model import RewardModel


class TestRewardModel(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            ([1.0, 0.0], [0.0, 1.0]),
            ([1.0, 0.5], [0.0, 1.0]),
            ([0.5, 0.0], [0.0, 0.5]),
        ]

    def test_learns_preference_ordering(self):
        model = RewardModel(dim=2)
        model.train(self.pairs, epochs=200, lr=0.5)
        self.assertGreater(model.score([1.0, 0.0]), model.score([0.0, 1.0]))
        self.assertEqual(model.preference_accuracy(self.pairs), 1.0)

    def test_loss_decreases(self):
        model = RewardModel(dim=2)
        losses = model.train(self.pairs, epochs=50, lr=0.1)
        self.assertAlmostEqual(losses[0], math.log(2), places=6)
        self.assertLess(losses[-1], losses[0])

    def test_score_is_scalar(self):
        model = RewardModel(dim=2)
        score = model.score([0.3, -0.7])
        self.assertIsInstance(score, float)

    def test_numeric_stability_on_large_margin(self):
        model = RewardModel(dim=2)
        model.weights = [-50.0, 0.0]
        losses = model.train([([1.0, 0.0], [0.0, 0.0])], epochs=1, lr=0.1)
        self.assertTrue(math.isfinite(losses[0]))
        self.assertAlmostEqual(losses[0], 50.0, places=5)
        self.assertLess(losses[-1], losses[0])

    def test_features_hook(self):
        model = RewardModel(dim=1, features=lambda x: [x])
        model.train([(2.0, 1.0), (3.0, 1.0)], epochs=50, lr=0.5)
        self.assertGreater(model.score(2.0), model.score(1.0))


if __name__ == "__main__":
    unittest.main()
