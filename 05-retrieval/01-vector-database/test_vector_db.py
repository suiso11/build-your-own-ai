import os
import tempfile
import unittest

from vector_db import VectorDB


class VectorDBTest(unittest.TestCase):
    def setUp(self):
        self.db = VectorDB()
        self.db.add("a", [1.0, 0.0], {"tag": "x", "score": 0.2})
        self.db.add("b", [0.0, 1.0], {"tag": "y", "score": 0.8})
        self.db.add("c", [1.0, 1.0], {"tag": "x", "score": 0.9})

    def test_cosine_ordering_hand_computed(self):
        hits = self.db.search([1.0, 0.0], top_k=3)
        self.assertEqual([h[0] for h in hits], ["a", "c", "b"])
        self.assertAlmostEqual(hits[0][1], 0.0, places=6)
        self.assertAlmostEqual(hits[1][1], 1.0 - 2 ** -0.5, places=6)
        self.assertAlmostEqual(hits[2][1], 1.0, places=6)

    def test_l2_ordering_hand_computed(self):
        hits = self.db.search([0.9, 0.1], metric="l2", top_k=2)
        self.assertEqual(hits[0][0], "a")
        self.assertAlmostEqual(hits[0][1], 0.02 ** 0.5, places=6)

    def test_metadata_filters(self):
        hits = self.db.search([1.0, 1.0], top_k=5, filter={"tag": "x", "score": {"$gte": 0.5}})
        self.assertEqual([h[0] for h in hits], ["c"])
        hits = self.db.search([1.0, 1.0], top_k=5, filter={"score": {"$lt": 0.5}})
        self.assertEqual([h[0] for h in hits], ["a"])

    def test_update_and_delete(self):
        self.db.update("a", vector=[0.0, 1.0], metadata={"tag": "old", "score": 0.2})
        self.db.update("b", metadata={"tag": "x", "score": 0.8})
        hits = self.db.search([0.0, 1.0], top_k=3)
        self.assertAlmostEqual(hits[0][1], 0.0, places=6)
        self.assertTrue(self.db.delete("c"))
        self.assertFalse(self.db.delete("c"))
        self.assertEqual(len(self.db), 2)
        self.assertEqual([h[0] for h in self.db.search([1.0, 1.0], top_k=5, filter={"tag": "x"})], ["b"])

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.json")
            self.db.save(path)
            loaded = VectorDB.load(path)
            self.assertEqual(len(loaded), 3)
            self.assertEqual(
                loaded.search([1.0, 0.0], top_k=3, filter={"tag": "x"}),
                self.db.search([1.0, 0.0], top_k=3, filter={"tag": "x"}),
            )

    def test_validation_edge_cases(self):
        with self.assertRaises(ValueError):
            self.db.add("bad", [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            self.db.search([1.0, 2.0], filter={"score": {"$bad": 1}})

    def test_ivf_matches_brute_force(self):
        db = VectorDB()
        for i in range(20):
            db.add(f"v{i}", [float(i), float(20 - i), float(i % 5)])
        query = [3.0, 17.0, 1.0]
        brute = db.search(query, top_k=5)
        db.build_index(nlist=4)
        approx = db.search(query, top_k=5, use_ivf=True, nprobe=4)
        self.assertEqual([h[0] for h in approx], [h[0] for h in brute])
        for a, b in zip(approx, brute):
            self.assertAlmostEqual(a[1], b[1], places=9)
        partial = db.search(query, top_k=5, use_ivf=True, nprobe=1)
        self.assertLessEqual({h[0] for h in partial}, {h[0] for h in brute})


if __name__ == "__main__":
    unittest.main()
