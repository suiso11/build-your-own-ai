import os
import tempfile
import unittest

from semantic_search import TfidfIndex, tokenize


class SemanticSearchTest(unittest.TestCase):
    def setUp(self):
        self.index = TfidfIndex()
        self.index.add_document("d1", "The cat sat on the mat")
        self.index.add_document("d2", "Dogs chase cats in the park")
        self.index.add_document("d3", "Python programming language for data science")

    def test_tokenize_lowercases(self):
        self.assertEqual(tokenize("Hello, WORLD! hello"), ["hello", "world", "hello"])

    def test_and_query_ranking(self):
        self.assertEqual([r[0] for r in self.index.search("CAT mat", top_k=5)], ["d1"])
        self.assertEqual(self.index.search("cat dogs"), [])
        results = self.index.search("python data", top_k=5)
        self.assertEqual([r[0] for r in results], ["d3"])
        self.assertGreater(results[0][1], 0.0)

    def test_idf_rare_term_weights_higher(self):
        idx = TfidfIndex()
        idx.add_document("a", "shared rare")
        idx.add_document("b", "shared common")
        idx.add_document("c", "shared common")
        self.assertGreater(idx.idf("rare"), idx.idf("common"))
        self.assertGreater(idx.idf("common"), idx.idf("shared"))

    def test_incremental_add_update_and_remove(self):
        idx = TfidfIndex()
        idx.add_document("a", "alpha beta")
        idx.add_document("b", "beta gamma")
        self.assertEqual({r[0] for r in idx.search("beta", top_k=5)}, {"a", "b"})
        self.assertEqual(len(idx), 2)
        idx.add_document("a", "delta")
        self.assertEqual([r[0] for r in idx.search("beta", top_k=5)], ["b"])
        self.assertEqual(idx.search("alpha"), [])
        self.assertTrue(idx.remove_document("b"))
        self.assertFalse(idx.remove_document("b"))
        self.assertEqual(len(idx), 1)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "index.json")
            self.index.save(path)
            loaded = TfidfIndex.load(path)
            self.assertEqual(len(loaded), 3)
            self.assertEqual(loaded.search("python data"), self.index.search("python data"))
            self.assertEqual(loaded.search("nonexistent"), [])
            self.assertEqual(loaded.search("   "), [])


if __name__ == "__main__":
    unittest.main()
