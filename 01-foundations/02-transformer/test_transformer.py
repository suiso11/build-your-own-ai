import unittest

import torch

from transformer import Transformer


class TestTransformer(unittest.TestCase):
    def setUp(self):
        self.model = Transformer(vocab_size=32, d_model=16, n_heads=2, n_layers=2,
                                 d_ff=32, max_len=16, seed=0)
        self.model.eval()

    def test_logits_shape(self):
        logits = self.model(torch.tensor([1, 2, 3]))
        self.assertEqual(tuple(logits.shape), (3, 32))

    def test_batch_shape(self):
        logits = self.model(torch.tensor([[1, 2], [3, 4]]))
        self.assertEqual(tuple(logits.shape), (2, 2, 32))

    def test_causality(self):
        with torch.no_grad():
            a = self.model(torch.tensor([1, 2, 3, 4]))
            b = self.model(torch.tensor([1, 2, 3, 9]))
        self.assertTrue(torch.allclose(a[:3], b[:3], atol=1e-6))
        self.assertFalse(torch.allclose(a[3], b[3], atol=1e-6))

    def test_attention_weights_causal_and_normalized(self):
        with torch.no_grad():
            self.model(torch.tensor([4, 5, 6]))
        att = self.model.last_attention[0]  # (heads, T, T)
        sums = att.sum(-1)
        self.assertTrue(torch.allclose(sums, torch.ones_like(sums), atol=1e-5))
        upper = torch.triu(torch.ones(3, 3), diagonal=1).bool()
        self.assertTrue(torch.all(att[:, upper] == 0))

    def test_seed_determinism(self):
        other = Transformer(vocab_size=32, d_model=16, n_heads=2, n_layers=2,
                            d_ff=32, max_len=16, seed=0)
        other.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(self.model(torch.tensor([1, 2])),
                                           other(torch.tensor([1, 2]))))

    def test_sequence_too_long_rejected(self):
        with self.assertRaises(ValueError):
            self.model(torch.zeros(17, dtype=torch.long))

    def test_empty_input(self):
        self.assertEqual(tuple(self.model(torch.zeros(0, dtype=torch.long)).shape), (0, 32))

    def test_gradients_flow(self):
        self.model.train()
        logits = self.model(torch.tensor([1, 2, 3]))
        logits.sum().backward()
        self.assertIsNotNone(self.model.tok_emb.weight.grad)
        self.assertGreater(self.model.tok_emb.weight.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
