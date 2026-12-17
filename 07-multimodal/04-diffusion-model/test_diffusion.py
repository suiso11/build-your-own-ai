import math
import random
import unittest

from diffusion import (
    Diffusion,
    linear_beta_schedule,
    make_gaussian_data,
)


class TestDiffusion(unittest.TestCase):
    def test_beta_schedule_and_alpha_bars(self):
        model = Diffusion(timesteps=50, seed=0)
        betas = linear_beta_schedule(50)
        self.assertEqual(len(betas), 50)
        self.assertAlmostEqual(betas[0], 1e-4)
        self.assertAlmostEqual(betas[-1], 0.05)
        self.assertTrue(all(a > b for a, b in zip(model.alpha_bars, model.alpha_bars[1:])))
        self.assertLess(model.alpha_bars[-1], 0.5)
        self.assertGreater(model.alpha_bars[-1], 0.0)

    def test_q_sample_shape_and_statistics(self):
        model = Diffusion(timesteps=100, seed=0)
        rng = random.Random(1)
        x0 = [1.0] * 4000
        noise = [rng.gauss(0.0, 1.0) for _ in x0]
        t = 50
        xt = model.q_sample(x0, t, noise)
        self.assertEqual(len(xt), len(x0))
        alpha_bar = model.alpha_bars[t]
        mean = sum(xt) / len(xt)
        var = sum((v - mean) ** 2 for v in xt) / len(xt)
        self.assertAlmostEqual(mean, math.sqrt(alpha_bar), delta=0.1)
        self.assertAlmostEqual(var, 1.0 - alpha_bar, delta=0.1)
        with self.assertRaises(ValueError):
            model.q_sample(x0[:5], t, noise[:4])

    def test_training_loss_decreases_and_samples_match_data(self):
        data = make_gaussian_data(256, mean=2.0, std=0.5, seed=1)
        model = Diffusion(seed=0)
        before = model.mse_loss(data, seed=11)
        losses = model.train(data, steps=1500, batch_size=32, lr=0.02, seed=12)
        after = model.mse_loss(data, seed=11)
        self.assertLess(after, before)
        self.assertLess(losses[-1], losses[0])

        samples = model.sample(200, seed=42)
        self.assertEqual(samples, model.sample(200, seed=42))
        self.assertTrue(all(math.isfinite(v) for v in samples))
        mean = sum(samples) / len(samples)
        std = math.sqrt(sum((v - mean) ** 2 for v in samples) / len(samples))
        self.assertAlmostEqual(mean, 2.0, delta=0.5)
        self.assertGreater(std, 0.15)
        self.assertLess(std, 1.2)


if __name__ == "__main__":
    unittest.main()
