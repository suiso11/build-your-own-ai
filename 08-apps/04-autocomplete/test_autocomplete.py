"""Tests for the n-gram code autocomplete model."""

import tempfile
import unittest
from pathlib import Path

from autocomplete import AutocompleteModel, tokenize

# "value" is globally more frequent; after "let", "valid" is more likely.
CORPUS = (
    "print value\n" * 6
    + "let valid = compute()\n" * 2
    + "let value = 1\n"
)


class AutocompleteTest(unittest.TestCase):
    def test_tokenize_identifiers_and_operators(self):
        self.assertEqual(
            tokenize("def add(a, b): return a + b"),
            ["def", "add", "(", "a", ",", "b", ")", ":", "return", "a", "+", "b"],
        )

    def test_suggests_completion_for_prefix(self):
        model = AutocompleteModel(order=2).train(CORPUS)
        self.assertIn("value", model.suggest("val"))
        self.assertIn("valid", model.suggest("val"))

    def test_context_ranks_better_candidate_first(self):
        model = AutocompleteModel(order=2).train(CORPUS)
        self.assertEqual(model.suggest("val")[:2], ["value", "valid"])
        self.assertEqual(model.suggest("val", "let"), ["valid", "value"])
        self.assertEqual(model.suggest("val", ["let"]), ["valid", "value"])

    def test_unseen_prefix_returns_empty(self):
        model = AutocompleteModel(order=2).train(CORPUS)
        self.assertEqual(model.suggest("zzz"), [])
        self.assertEqual(model.suggest(""), [])

    def test_top_k_limit(self):
        model = AutocompleteModel(order=2).train(CORPUS)
        self.assertEqual(model.suggest("v", top_k=1), ["value"])
        self.assertEqual(len(model.suggest("v", "let", top_k=1)), 1)
        self.assertEqual(model.suggest("v", top_k=0), [])

    def test_save_load_roundtrip(self):
        model = AutocompleteModel(order=2).train(CORPUS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            loaded = AutocompleteModel.load(path)
        self.assertEqual(loaded.suggest("val", "let"), model.suggest("val", "let"))
        self.assertEqual(loaded.suggest("val"), ["value", "valid"])


if __name__ == "__main__":
    unittest.main()
