import unittest

from rl_env import BanditEnv, GridWorldEnv, rollout


class TestRLEnv(unittest.TestCase):
    def test_bandit_reset_step_contract(self):
        env = BanditEnv([1.0, 2.0], noise=0.0, seed=3)
        obs = env.reset()
        self.assertEqual(obs, 0)
        next_obs, reward, done, info = env.step(1)
        self.assertEqual(next_obs, 0)
        self.assertEqual(reward, 2.0)
        self.assertFalse(done)
        self.assertIsInstance(info, dict)

    def test_gridworld_start_goal_and_wall(self):
        env = GridWorldEnv(["S#G", "..."], max_steps=10)
        self.assertEqual(env.reset(), (0, 0))
        # blocked by wall, still charges step cost
        obs, reward, done, info = env.step(1)
        self.assertEqual(obs, (0, 0))
        self.assertAlmostEqual(reward, -0.01)
        self.assertFalse(done)
        # go around the wall: down, right, right, up
        for action in (2, 1, 1, 0):
            obs, reward, done, info = env.step(action)
        self.assertEqual(obs, (0, 2))
        self.assertTrue(done)
        self.assertTrue(info["terminated"])
        self.assertEqual(reward, 1.0)

    def test_rollout_return_math(self):
        env = BanditEnv([0.5, 2.0], noise=0.0)
        results = rollout(env, lambda obs: 1, episodes=3, max_steps=4)
        self.assertEqual(len(results), 3)
        for episode in results:
            self.assertEqual(len(episode["trajectory"]), 4)
            self.assertAlmostEqual(episode["return"], 8.0)
            self.assertAlmostEqual(
                sum(step["reward"] for step in episode["trajectory"]), 8.0
            )

    def test_step_limit_termination(self):
        env = GridWorldEnv(["S..", "...", "..G"], max_steps=5)
        results = rollout(env, lambda obs: 3, episodes=1, max_steps=20)
        trajectory = results[0]["trajectory"]
        self.assertEqual(len(trajectory), 5)
        self.assertTrue(trajectory[-1]["done"])
        self.assertTrue(trajectory[-1]["info"]["truncated"])
        self.assertFalse(trajectory[-1]["info"]["terminated"])
        self.assertAlmostEqual(results[0]["return"], 5 * -0.01)

    def test_bandit_determinism(self):
        policy = lambda obs: 0
        a = rollout(
            BanditEnv([1.0, 0.0], noise=0.5, seed=7), policy, episodes=3, max_steps=1
        )
        b = rollout(
            BanditEnv([1.0, 0.0], noise=0.5, seed=7), policy, episodes=3, max_steps=1
        )
        self.assertEqual([e["return"] for e in a], [e["return"] for e in b])
        # reset reseeds, so every episode has identical seeded rewards
        self.assertEqual(a[0]["return"], a[1]["return"])


if __name__ == "__main__":
    unittest.main()
