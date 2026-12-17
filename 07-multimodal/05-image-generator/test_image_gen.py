import os
import tempfile
import unittest

import torch

import image_gen as ig


class ImageGenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ig.DDPM(seed=0)
        cls.initial_weight = cls.model.model.input_proj.weight.detach().clone()
        cls.model.train(steps=2500, seed=0)
        cls.circle_samples = [cls.model.sample("circle", seed=seed) for seed in range(6)]
        cls.square_samples = [cls.model.sample("square", seed=seed) for seed in range(6)]

    def test_training_updates_weights_and_reduces_loss(self):
        self.assertTrue(self.model.trained)
        self.assertEqual(len(self.model.losses), 2500)
        self.assertFalse(torch.allclose(self.initial_weight, self.model.model.input_proj.weight))
        first = sum(self.model.losses[:20]) / 20
        last = sum(self.model.losses[-20:]) / 20
        self.assertLess(last, first * 0.6)

    def test_sample_shape_and_value_range(self):
        grid = self.circle_samples[0]
        self.assertEqual(tuple(grid.shape), (ig.IMAGE_SIZE, ig.IMAGE_SIZE))
        self.assertGreaterEqual(grid.min().item(), 0.0)
        self.assertLessEqual(grid.max().item(), 1.0)
        self.assertGreater(grid.max().item() - grid.min().item(), 0.5)

    def test_sampling_is_deterministic_for_same_seed(self):
        first = self.model.sample("circle", seed=7)
        second = self.model.sample("circle", seed=7)
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, self.model.sample("circle", seed=8)))

    def test_class_conditioning_changes_samples(self):
        circle_mean = torch.stack(self.circle_samples).mean(dim=0)
        square_mean = torch.stack(self.square_samples).mean(dim=0)
        difference = (circle_mean - square_mean).abs().mean().item()
        self.assertGreater(difference, 0.04)
        same_seed_gap = (self.circle_samples[0] - self.square_samples[0]).abs().mean().item()
        self.assertGreater(same_seed_gap, 0.03)
        self.assertFalse(torch.allclose(circle_mean, square_mean, atol=0.01))

    def test_ppm_output(self):
        grid = self.circle_samples[0]
        data = ig.to_ppm_bytes(grid)
        header = b"P6\n8 8\n255\n"
        self.assertTrue(data.startswith(header))
        self.assertEqual(len(data), len(header) + 8 * 8 * 3)
        self.assertEqual(ig.to_ppm_bytes(grid.tolist()), data)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "sample.ppm")
            ig.save_ppm(grid, path)
            with open(path, "rb") as file:
                self.assertEqual(file.read(), data)

    def test_unknown_class_and_invalid_grid(self):
        with self.assertRaises(ValueError):
            self.model.sample("triangle", seed=0)
        with self.assertRaises(ValueError):
            ig.to_ppm_bytes([0.1, 0.2, 0.3])


if __name__ == "__main__":
    unittest.main()
