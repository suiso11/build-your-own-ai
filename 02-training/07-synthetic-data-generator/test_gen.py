import json
import os
import re
import tempfile
import unittest

from gen import generate, load_jsonl, save_jsonl, split


class TestGenerator(unittest.TestCase):
    def test_deterministic_for_same_seed(self):
        self.assertEqual(generate(25, seed=7), generate(25, seed=7))
        self.assertNotEqual(generate(25, seed=7), generate(25, seed=8))

    def test_schema_and_json_serializable(self):
        records = generate(30, seed=1)
        self.assertEqual(len(records), 30)
        for record in records:
            self.assertEqual(
                set(record),
                {"id", "text", "question", "answer", "operation"},
            )
            self.assertIsInstance(record["id"], str)
            self.assertIsInstance(record["text"], str)
            self.assertIsInstance(record["question"], str)
            self.assertIsInstance(record["answer"], int)
            self.assertIn(record["operation"], {"add", "sub", "mul"})
            self.assertTrue(record["text"] and record["question"])
            self.assertEqual(json.loads(json.dumps(record)), record)

    def test_answers_are_arithmetically_correct(self):
        records = generate(60, seed=3)
        self.assertTrue({r["operation"] for r in records} >= {"add", "sub"})
        for record in records:
            numbers = [int(n) for n in re.findall(r"\d+", record["text"])]
            self.assertEqual(len(numbers), 2)
            a, b = numbers
            expected = {
                "add": a + b,
                "sub": a - b,
                "mul": a * b,
            }[record["operation"]]
            self.assertEqual(record["answer"], expected)

    def test_train_val_split_disjoint_and_deterministic(self):
        records = generate(20, seed=5)
        train, val = split(records, val_fraction=0.2, seed=11)
        self.assertEqual(len(val), 4)
        self.assertEqual(len(train), 16)
        train_ids = {r["id"] for r in train}
        val_ids = {r["id"] for r in val}
        self.assertFalse(train_ids & val_ids)
        self.assertEqual(sorted(train_ids | val_ids), sorted(r["id"] for r in records))
        self.assertEqual(split(records, val_fraction=0.2, seed=11), (train, val))
        single_train, single_val = split(records[:1], val_fraction=0.2, seed=0)
        self.assertEqual(len(single_train), 1)
        self.assertEqual(single_val, [])

    def test_jsonl_roundtrip(self):
        records = generate(10, seed=9)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.jsonl")
            save_jsonl(records, path)
            with open(path, encoding="utf-8") as handle:
                lines = [line for line in handle if line.strip()]
            self.assertEqual(len(lines), 10)
            self.assertEqual(load_jsonl(path), records)


if __name__ == "__main__":
    unittest.main()
