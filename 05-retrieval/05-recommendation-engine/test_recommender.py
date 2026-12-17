import unittest

from recommender import Recommender, precision_at_k


class RecommenderTests(unittest.TestCase):
    def setUp(self):
        self.ratings = {
            "u1": {"a": 5, "b": 4},
            "u2": {"a": 4, "b": 5, "c": 4},
            "u3": {"a": 5, "b": 4, "c": 5},
            "u4": {"d": 3},
        }

    def test_recommends_unseen_items(self):
        rec = Recommender(self.ratings)
        items = rec.recommend("u1", top_k=5)
        self.assertNotIn("a", items)
        self.assertNotIn("b", items)
        self.assertIn("c", items)
        self.assertEqual(items[0], "c")

    def test_cold_start_uses_popularity(self):
        rec = Recommender(self.ratings)
        self.assertEqual(rec.recommend("new-user", top_k=2), ["a", "c"])
        self.assertEqual(rec.recommend("new-user", top_k=1), ["a"])

    def test_popularity_not_shared_similarity_fallback(self):
        rec = Recommender({"u1": {"a": 5}, "u2": {"b": 2}, "u3": {"b": 4}})
        # u1 has no similarity with b, so popular unseen item b fills the slot.
        self.assertEqual(rec.recommend("u1", top_k=1), ["b"])

    def test_precision_at_k(self):
        predictions = {"u1": ["c", "d", "x"], "u2": ["a", "c"]}
        truth = {"u1": {"c"}, "u2": {"a", "c"}, "u3": set()}
        self.assertAlmostEqual(precision_at_k(predictions, truth, 2), (0.5 + 1.0) / 2)
        self.assertEqual(precision_at_k(predictions, {}, 2), 0.0)

    def test_deterministic(self):
        rec = Recommender(self.ratings)
        self.assertEqual(rec.recommend("u1", top_k=3), rec.recommend("u1", top_k=3))
        ties = Recommender({"u1": {"a": 1}, "u2": {"b": 3}, "u3": {"c": 3}})
        self.assertEqual(ties.recommend("u1", top_k=2), ["b", "c"])

    def test_unknown_items_in_truth_count_as_misses(self):
        self.assertAlmostEqual(precision_at_k({"u": ["x", "y"]}, {"u": {"a"}}, 2), 0.0)


if __name__ == "__main__":
    unittest.main()
