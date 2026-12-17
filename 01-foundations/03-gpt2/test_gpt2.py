import tempfile
import unittest
from pathlib import Path

import torch

from gpt2 import BPETokenizer, Transformer, generate, load, save, train

CORPUS = "the cat sat on the mat. the cat sat on the mat. the dog sat on the log. " * 20


class TestGPT2(unittest.TestCase):
    def setUp(self):
        self.tok = BPETokenizer().train(CORPUS, 300)
        self.ids = self.tok.encode(CORPUS)
        self.model = Transformer(vocab_size=self.tok.vocab_size, d_model=16,
                                 n_heads=2, n_layers=1, d_ff=32, max_len=32, seed=0)

    def test_training_reduces_loss(self):
        losses = train(self.model, self.ids, steps=30, seq_len=16, batch_size=4, seed=0)
        self.assertLess(losses[-1], losses[0])

    def test_generate_length_and_range(self):
        train(self.model, self.ids, steps=5, seq_len=16, batch_size=2, seed=0)
        out = generate(self.model, self.tok.encode("the cat"), max_new_tokens=5,
                       temperature=0.8, top_k=5, seed=1)
        self.assertEqual(len(out), len(self.tok.encode("the cat")) + 5)
        self.assertTrue(all(0 <= i < self.tok.vocab_size for i in out))
        text = self.tok.decode(out)
        self.assertIsInstance(text, str)

    def test_greedy_is_deterministic(self):
        a = generate(self.model, [1, 2, 3], 4, temperature=0.0)
        b = generate(self.model, [1, 2, 3], 4, temperature=0.0)
        self.assertEqual(a, b)

    def test_generate_crops_long_prompt(self):
        prompt = list(range(1, 40))
        out = generate(self.model, prompt, 2, temperature=0.0)
        self.assertEqual(len(out), len(prompt) + 2)

    def test_save_load_roundtrip(self):
        kwargs = dict(vocab_size=self.tok.vocab_size, d_model=16, n_heads=2,
                      n_layers=1, d_ff=32, max_len=32, seed=0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pt"
            save(self.model, path)
            loaded = load(path, **kwargs)
        with torch.no_grad():
            self.assertTrue(torch.allclose(self.model(torch.tensor([1, 2])),
                                           loaded(torch.tensor([1, 2]))))

    def test_short_corpus_rejected(self):
        with self.assertRaises(ValueError):
            train(self.model, [1, 2, 3], steps=1, seq_len=8)


if __name__ == "__main__":
    unittest.main()
