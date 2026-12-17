import tempfile
import unittest
from pathlib import Path

from embedding_model import (cosine_similarity, load, nearest_neighbors, save,
                             train_skipgram)

# 1=the 2=king 3=queen 4=rules 5=apple 6=orange 7=tastes
# king/queen share contexts (the, rules); apple/orange share (the, tastes).
STREAM = [1, 2, 4, 1, 3, 4, 1, 5, 7, 1, 6, 7] * 50


class TestEmbeddingModel(unittest.TestCase):
    def setUp(self):
        self.model, self.losses = train_skipgram(
            STREAM, vocab_size=8, dim=8, window=1, negatives=2, epochs=40, lr=0.05, seed=0
        )

    def test_loss_decreases(self):
        self.assertLess(self.losses[-1], self.losses[0])

    def test_nearest_neighbor(self):
        self.assertEqual(nearest_neighbors(self.model, 2, k=1)[0][0], 3)
        self.assertEqual(nearest_neighbors(self.model, 3, k=1)[0][0], 2)
        self.assertEqual(nearest_neighbors(self.model, 5, k=1)[0][0], 6)
        self.assertEqual(nearest_neighbors(self.model, 6, k=1)[0][0], 5)

    def test_similarity_symmetric_and_bounded(self):
        ab = cosine_similarity(self.model, 2, 3)
        ba = cosine_similarity(self.model, 3, 2)
        self.assertAlmostEqual(ab, ba, places=5)
        self.assertLessEqual(ab, 1.0 + 1e-6)
        self.assertGreaterEqual(ab, -1.0 - 1e-6)

    def test_excludes_self_and_limits_k(self):
        neighbors = nearest_neighbors(self.model, 2, k=3)
        self.assertEqual(len(neighbors), 3)
        self.assertNotIn(2, [i for i, _ in neighbors])

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "emb.pt"
            save(self.model, path)
            loaded = load(path, vocab_size=8, dim=8)
            self.assertAlmostEqual(cosine_similarity(self.model, 2, 3),
                                   cosine_similarity(loaded, 2, 3), places=5)

    def test_too_few_tokens(self):
        with self.assertRaises(ValueError):
            train_skipgram([1], vocab_size=8, dim=4, epochs=1)


if __name__ == "__main__":
    unittest.main()
