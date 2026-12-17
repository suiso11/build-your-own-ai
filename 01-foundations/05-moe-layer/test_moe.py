import unittest

import torch

from moe import MoELayer


class TestMoE(unittest.TestCase):
    def setUp(self):
        self.layer = MoELayer(d_model=8, d_ff=16, n_experts=4, seed=0)

    def test_output_shapes(self):
        x = torch.randn(3, 5, 8)
        out = self.layer(x, top_k=2)
        self.assertEqual(tuple(out.shape), (3, 5, 8))
        out2 = self.layer(torch.randn(6, 8))
        self.assertEqual(tuple(out2.shape), (6, 8))

    def test_top_k_routes_distinct_experts(self):
        x = torch.randn(10, 8)
        self.layer(x, top_k=2)
        routing = self.layer.last_routing
        self.assertEqual(tuple(routing.shape), (10, 2))
        for row in routing:
            self.assertEqual(len(set(row.tolist())), 2)

    def test_aux_loss_positive_and_differentiable(self):
        x = torch.randn(12, 8, requires_grad=True)
        out = self.layer(x, top_k=1)
        aux = self.layer.aux_loss
        self.assertGreater(aux.item(), 0.0)
        (out.sum() + aux).backward()
        self.assertIsNotNone(self.layer.gate.weight.grad)
        self.assertGreater(self.layer.gate.weight.grad.abs().sum().item(), 0.0)

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.layer(torch.randn(2, 8), top_k=0)
        with self.assertRaises(ValueError):
            self.layer(torch.randn(2, 8), top_k=5)

    def test_determinism(self):
        other = MoELayer(d_model=8, d_ff=16, n_experts=4, seed=0)
        x = torch.randn(4, 8)
        self.assertTrue(torch.allclose(self.layer(x), other(x)))

    def test_balanced_routing_gives_low_aux_loss(self):
        with torch.no_grad():
            self.layer.gate.weight.zero_()
            self.layer.gate.bias.zero_()
        x = torch.randn(8, 8)
        self.layer(x, top_k=1)
        self.assertAlmostEqual(self.layer.aux_loss.item(), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
