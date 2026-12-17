import random
import unittest

import engine


def toy_logits(ids):
    last = ids[-1] if ids else 0
    return [((t * 5 + last * 3 + len(ids)) % 7) / 3.0 for t in range(6)]


def manual_greedy(logits_fn, prompt, steps):
    ids = list(prompt)
    out = []
    for _ in range(steps):
        logits = logits_fn(ids)
        token = max(range(len(logits)), key=lambda i: logits[i])
        out.append(token)
        ids.append(token)
    return out


class TestEngine(unittest.TestCase):
    def test_greedy_deterministic(self):
        first = engine.generate(toy_logits, [1, 2, 3], max_tokens=8, temperature=0)
        second = engine.generate(toy_logits, [1, 2, 3], max_tokens=8, temperature=0, seed=99)
        self.assertEqual(first, second)
        self.assertEqual(first, manual_greedy(toy_logits, [1, 2, 3], 8))
        self.assertEqual(engine.generate(toy_logits, [1, 2], max_tokens=0), [])

    def test_sampling_reproducible_with_seed(self):
        a = engine.generate(toy_logits, [0], max_tokens=12, temperature=1.0, seed=7)
        b = engine.generate(toy_logits, [0], max_tokens=12, temperature=1.0, seed=7)
        c = engine.generate(toy_logits, [0], max_tokens=12, temperature=1.0, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

        flat = [0.1 * i for i in range(10)]
        rng_a = random.Random(123)
        rng_b = random.Random(123)
        draws_a = [engine.sample_token(flat, temperature=1.0, rng=rng_a) for _ in range(10)]
        draws_b = [engine.sample_token(flat, temperature=1.0, rng=rng_b) for _ in range(10)]
        self.assertEqual(draws_a, draws_b)

    def test_top_k_constrains_samples(self):
        logits = [5.0, 4.0, 0.5, 0.2, 0.1]
        allowed = {0, 1}
        for seed in range(40):
            token = engine.sample_token(logits, temperature=1.0, top_k=2, rng=random.Random(seed))
            self.assertIn(token, allowed)
        self.assertEqual(engine.sample_token(logits, temperature=1.0, top_k=1, rng=random.Random(0)), 0)

    def test_top_p_nucleus(self):
        logits = [10.0, 0.0, 0.0, 0.0]
        for seed in range(20):
            token = engine.sample_token(logits, temperature=1.0, top_p=0.5, rng=random.Random(seed))
            self.assertEqual(token, 0)
        with self.assertRaises(ValueError):
            engine.sample_token(logits, top_p=0.0)
        with self.assertRaises(ValueError):
            engine.sample_token([], temperature=1.0)

    def test_stop_token_halts(self):
        def cycle(ids):
            nxt = len(ids) % 4
            logits = [0.0] * 4
            logits[nxt] = 5.0
            return logits

        # prompt len 1 -> tokens 1, 2 then stop at 3 after two generated tokens.
        out = engine.generate(cycle, [0], max_tokens=10, stop=[3], temperature=0)
        self.assertEqual(out, [1, 2])
        out_none = engine.generate(cycle, [0], max_tokens=10, temperature=0)
        self.assertEqual(out_none, [1, 2, 3, 0, 1, 2, 3, 0, 1, 2])

    def test_temperature_zero_behaves_greedy(self):
        prompt = [2, 0, 1]
        greedy = engine.generate(toy_logits, prompt, max_tokens=10, temperature=0)
        for seed in (0, 1, 42):
            self.assertEqual(
                engine.generate(toy_logits, prompt, max_tokens=10, temperature=0.0, seed=seed),
                greedy,
            )
        self.assertEqual(
            engine.generate(toy_logits, prompt, max_tokens=10, temperature=0, top_k=3),
            greedy,
        )


if __name__ == "__main__":
    unittest.main()
