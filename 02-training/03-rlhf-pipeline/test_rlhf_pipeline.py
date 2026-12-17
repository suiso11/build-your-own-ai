import unittest

from rlhf_pipeline import RLHFTrainer, TabularPolicy, kl_divergence, softmax


def reward_fn(state, action):
    return 1.0 if action != state else 0.0


class TestRLHFPipeline(unittest.TestCase):
    def test_softmax_and_kl_basics(self):
        probs = softmax([0.0, 0.0])
        self.assertAlmostEqual(probs[0], 0.5)
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertAlmostEqual(kl_divergence(probs, probs), 0.0)

    def test_training_improves_reward(self):
        policy = TabularPolicy(2, 2, seed=0)
        trainer = RLHFTrainer(policy, reward_fn, beta=0.01, lr=0.1, seed=0)
        initial = trainer.expected_reward()
        history = trainer.train(episodes=150, steps_per_episode=4)
        final = trainer.expected_reward()
        self.assertEqual(len(history), 150)
        self.assertGreater(final, initial)
        self.assertGreater(final, 0.9)

    def test_kl_penalty_limits_movement_from_reference(self):
        free_policy = TabularPolicy(2, 2, seed=1)
        free = RLHFTrainer(free_policy, reward_fn, beta=0.0, lr=0.2, seed=1)
        free.train(episodes=100, steps_per_episode=4)

        penalized_policy = TabularPolicy(2, 2, seed=1)
        penalized = RLHFTrainer(penalized_policy, reward_fn, beta=5.0, lr=0.2, seed=1)
        history = penalized.train(episodes=100, steps_per_episode=4)
        self.assertGreater(penalized.mean_kl(), 0.0)
        self.assertGreater(history[-1]["kl"], 0.0)
        self.assertLess(penalized.mean_kl(), free.mean_kl())

    def test_reference_policy_stays_frozen(self):
        policy = TabularPolicy(2, 2, seed=2)
        initial_logits = [row[:] for row in policy.logits]
        trainer = RLHFTrainer(policy, reward_fn, beta=0.05, lr=0.2, seed=2)
        trainer.train(episodes=30, steps_per_episode=4)
        self.assertEqual(trainer.reference.logits, initial_logits)
        self.assertNotEqual(trainer.policy.logits, initial_logits)


if __name__ == "__main__":
    unittest.main()
