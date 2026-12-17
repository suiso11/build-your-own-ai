import unittest

from prompt_cache import PromptCache, canonical_key


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TestPromptCache(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.turns = [
            {"role": "system", "content": "you are helpful"},
            {"role": "user", "content": "hi"},
        ]

    def test_exact_hit_and_miss(self):
        cache = PromptCache(clock=self.clock)
        self.assertIsNone(cache.get(self.turns))
        cache.put(self.turns, "hello")
        self.assertEqual(cache.get([dict(m) for m in self.turns]), "hello")
        other = self.turns + [{"role": "user", "content": "again"}]
        self.assertIsNone(cache.get(other))
        self.assertEqual((cache.hits, cache.misses), (1, 2))
        self.assertEqual(cache.hit_rate, 1 / 3)

    def test_canonical_key_dict_order_insensitive(self):
        a = [{"role": "user", "content": "hi"}, {"content": "ok", "role": "assistant"}]
        b = [{"content": "hi", "role": "user"}, {"role": "assistant", "content": "ok"}]
        self.assertEqual(canonical_key(a), canonical_key(b))
        # message order still matters
        self.assertNotEqual(canonical_key(a), canonical_key(list(reversed(a))))
        cache = PromptCache(clock=self.clock)
        entry = cache.put(a, "done")
        self.assertEqual(cache.get(b), "done")
        full = cache.get_entry(b)
        self.assertEqual(full.prefix, a)
        self.assertEqual(full.response, "done")

    def test_lru_eviction_by_entries_and_tokens(self):
        cache = PromptCache(max_entries=2, clock=self.clock)
        cache.put([{"role": "user", "content": "a"}], "A", tokens=1)
        cache.put([{"role": "user", "content": "b"}], "B", tokens=1)
        self.assertEqual(cache.get([{"role": "user", "content": "a"}]), "A")  # a is now MRU
        cache.put([{"role": "user", "content": "c"}], "C", tokens=1)
        self.assertIsNone(cache.get([{"role": "user", "content": "b"}]))
        self.assertEqual(cache.get([{"role": "user", "content": "a"}]), "A")
        self.assertEqual(cache.evictions, 1)

        token_cache = PromptCache(max_entries=10, max_tokens=5, clock=self.clock)
        token_cache.put([{"role": "user", "content": "x"}], "X", tokens=3)
        token_cache.put([{"role": "user", "content": "y"}], "Y", tokens=3)
        self.assertEqual(len(token_cache), 1)
        self.assertEqual(token_cache.total_tokens, 3)
        self.assertIsNone(token_cache.get([{"role": "user", "content": "x"}]))

    def test_ttl_expiry(self):
        cache = PromptCache(ttl=10.0, clock=self.clock)
        cache.put(self.turns, "v")
        self.clock.advance(9.5)
        self.assertEqual(cache.get(self.turns), "v")
        self.clock.advance(0.5)
        self.assertIsNone(cache.get(self.turns))
        self.assertEqual(cache.expirations, 1)
        self.assertEqual(cache.misses, 1)
        self.assertNotIn(canonical_key(self.turns), cache._entries)

    def test_stats_counts(self):
        cache = PromptCache(max_entries=1, clock=self.clock)
        m1 = [{"role": "user", "content": "1"}]
        m2 = [{"role": "user", "content": "2"}]
        cache.put(m1, "one")
        cache.get(m1)
        cache.get(m1)
        cache.get(m2)
        cache.put(m2, "two")
        cache.get(m1)  # evicted miss
        cache.get(m2)
        self.assertEqual(cache.hits, 3)
        self.assertEqual(cache.misses, 2)
        self.assertEqual(cache.evictions, 1)
        self.assertAlmostEqual(cache.hit_rate, 0.6)


if __name__ == "__main__":
    unittest.main()
