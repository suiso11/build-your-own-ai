import unittest

import kv_cache


def vec(seed, width=4):
    return [((seed * (i + 3) * 7) % 11 - 5) / 5.0 for i in range(width)]


def layer_projection(token, layer, kind):
    # kind: 0 = query, 1 = key, 2 = value
    return vec(1000 * layer + 100 * kind + token + 1)


class TestKVCache(unittest.TestCase):
    def test_incremental_matches_full_recompute(self):
        cache = kv_cache.KVCache(num_layers=2)
        tokens = range(4)
        for t in tokens:
            for layer in (0, 1):
                cache.append(layer, layer_projection(t, layer, 1), layer_projection(t, layer, 2))
            self.assertEqual(len(cache), t + 1)
            self.assertEqual(cache.length(1), t + 1)
            for layer in (0, 1):
                query = layer_projection(t, layer, 0)
                incremental = cache.attention(layer, query)
                full = kv_cache.attention(
                    query,
                    [layer_projection(s, layer, 1) for s in range(t + 1)],
                    [layer_projection(s, layer, 2) for s in range(t + 1)],
                )
                for a, b in zip(incremental, full):
                    self.assertAlmostEqual(a, b, places=12)

    def test_cache_length_grows_and_clear_works(self):
        cache = kv_cache.KVCache(num_layers=2)
        cache.append(0, [1.0, 2.0], [0.5, -0.5])
        cache.append(1, [3.0, 4.0], [1.0, 0.0])
        self.assertEqual(cache.length(0), 1)
        self.assertEqual(cache.length(1), 1)
        cache.append(0, [0.0, 1.0], [2.0, 2.0])
        self.assertEqual(cache.length(0), 2)
        out = cache.attention(0, [1.0, 0.0])
        self.assertEqual(len(out), 2)

        cache.clear(0)
        self.assertEqual(cache.length(0), 0)
        self.assertEqual(cache.length(1), 1)
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.length(1), 0)

    def test_empty_cache_and_bad_layer_raise(self):
        cache = kv_cache.KVCache(num_layers=1)
        with self.assertRaises(ValueError):
            cache.attention(0, [1.0, 0.0])
        with self.assertRaises(IndexError):
            cache.append(1, [1.0], [1.0])
        with self.assertRaises(ValueError):
            kv_cache.attention([1.0], [[1.0], [2.0]], [[1.0]])


if __name__ == "__main__":
    unittest.main()
