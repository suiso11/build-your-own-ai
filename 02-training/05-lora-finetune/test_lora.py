import unittest

from lora import LoRALinear, matmul, matvec, train_linear_regression


class TestLoRALinear(unittest.TestCase):
    def test_param_count_reduction(self):
        base = [[0.1 * (i + j) for j in range(8)] for i in range(4)]
        layer = LoRALinear(base, r=2, alpha=4.0, seed=0)
        self.assertEqual(len(base) * len(base[0]), 32)
        self.assertEqual(layer.param_count(), 2 * (8 + 4))
        self.assertLess(layer.param_count(), 32)

    def test_initial_output_equals_base(self):
        base = [[0.5, -1.0], [2.0, 0.25]]
        layer = LoRALinear(base, r=2, alpha=4.0, seed=1)
        x = [1.5, -0.5]
        self.assertEqual(layer.forward(x), layer.base_forward(x))
        self.assertEqual(layer.forward(x), matvec(base, x))

    def test_merged_weight_matches_delta(self):
        base = [[0.5, -1.0], [2.0, 0.25]]
        layer = LoRALinear(base, r=2, alpha=3.0, seed=2)
        layer.B = [[0.3, -0.2], [0.5, 0.1]]
        x = [0.7, -1.3]
        merged = layer.merged_weight()
        delta = matmul(layer.B, layer.A)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    merged[i][j],
                    base[i][j] + layer.scale * delta[i][j],
                    places=10,
                )
        expected = [
            b + d
            for b, d in zip(layer.base_forward(x), layer.delta_forward(x))
        ]
        for got, want in zip(matvec(merged, x), expected):
            self.assertAlmostEqual(got, want, places=10)
        for got, want in zip(layer.forward(x), expected):
            self.assertAlmostEqual(got, want, places=10)

    def test_regression_loss_decreases(self):
        X = [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [-1.0, 0.5],
            [0.5, -1.0],
        ]
        y = [3.0 * x[0] - 2.0 * x[1] for x in X]
        layer, history = train_linear_regression(
            X, y, r=2, alpha=2.0, epochs=300, lr=0.05, seed=0
        )
        self.assertEqual(len(history), 301)
        self.assertLess(history[-1], history[0])
        for x, target in zip(X, y):
            pred = layer.forward(x)[0]
            self.assertAlmostEqual(pred, target, places=2)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            LoRALinear([[1.0, 2.0]], r=0, alpha=1.0)
        with self.assertRaises(ValueError):
            train_linear_regression([], [], epochs=1)


if __name__ == "__main__":
    unittest.main()
