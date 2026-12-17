import math
import unittest

from dpo_trainer import DPOTrainer, dpo_loss


class TestDPOTrainer(unittest.TestCase):
    def test_hand_computed_loss(self):
        policy = {0: -0.5, 1: -1.5}
        ref = {0: -1.0, 1: -1.0}
        loss = dpo_loss(policy, ref, 0, 1, beta=1.0)
        expected = math.log1p(math.exp(-1.0))
        self.assertAlmostEqual(loss, expected, places=10)

    def test_zero_margin_and_numeric_stability(self):
        same = [0.0, 0.0]
        self.assertAlmostEqual(
            dpo_loss(same, same, 0, 1, beta=0.5), math.log(2), places=10
        )
        far = dpo_loss([-1000.0, 0.0], [0.0, 0.0], 0, 1, beta=1.0)
        self.assertTrue(math.isfinite(far))
        self.assertAlmostEqual(far, 1000.0, places=6)

    def test_loss_decreases_and_learns_preferred_response(self):
        trainer = DPOTrainer([[0.0, 0.0]], beta=0.5, lr=0.5)
        pairs = [(0, 0, 1)]
        initial_loss = trainer.loss(pairs)
        losses = trainer.train(pairs, epochs=100)
        self.assertAlmostEqual(initial_loss, math.log(2), places=10)
        self.assertLess(losses[-1], initial_loss)
        self.assertLess(trainer.loss(pairs), losses[0])
        probs = trainer.log_probs(0)
        prob_chosen, prob_rejected = math.exp(probs[0]), math.exp(probs[1])
        self.assertGreater(prob_chosen, 0.9)
        self.assertLess(prob_rejected, 0.1)
        self.assertGreater(
            trainer.policy_logits[0][0], trainer.policy_logits[0][1]
        )
        self.assertEqual(trainer.reference_logits, [[0.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
