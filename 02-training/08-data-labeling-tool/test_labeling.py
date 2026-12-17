import json
import os
import tempfile
import unittest

from labeling import LabelingQueue, entropy


class TestLabelingQueue(unittest.TestCase):
    def test_queue_order_and_submission(self):
        queue = LabelingQueue()
        queue.add_item("a", "first")
        queue.add_item("b", "second")
        queue.add_item("c", "third")
        self.assertEqual([item["id"] for item in queue.pending], ["a", "b", "c"])
        record = queue.submit_label("b", "pos")
        self.assertEqual(record, {"id": "b", "text": "second", "label": "pos"})
        self.assertEqual([item["id"] for item in queue.pending], ["a", "c"])
        self.assertEqual(queue.labeled, [record])

    def test_uncertainty_ranking_picks_highest_entropy(self):
        queue = LabelingQueue()
        for item_id in ("a", "b", "c", "d"):
            queue.add_item(item_id, item_id)
        predictions = {
            "a": [0.9, 0.1],
            "b": [0.6, 0.4],
            "c": [0.5, 0.5],
            "d": [0.5, 0.5],
        }
        top = queue.select_uncertain(predictions, k=1)
        self.assertEqual([item["id"] for item in top], ["c"])
        top3 = queue.select_uncertain(predictions, k=3)
        self.assertEqual([item["id"] for item in top3], ["c", "d", "b"])
        self.assertAlmostEqual(entropy([0.5, 0.5]), 0.6931471805599453, places=10)
        self.assertEqual(entropy([1.0, 0.0]), 0.0)
        queue.add_item("e", "no prediction")
        self.assertEqual(
            len(queue.select_uncertain(predictions, k=10)),
            4,
        )

    def test_persistence_roundtrip_and_stats(self):
        queue = LabelingQueue()
        for item_id in ("a", "b", "c", "d"):
            queue.add_item(item_id, f"text-{item_id}")
        queue.submit_label("a", "pos")
        queue.submit_label("b", "neg")
        queue.submit_label("c", "pos")
        expected_stats = {
            "total": 4,
            "pending": 1,
            "labeled": 3,
            "label_counts": {"pos": 2, "neg": 1},
        }
        self.assertEqual(queue.stats(), expected_stats)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "labels.jsonl")
            queue.save(path)
            with open(path, encoding="utf-8") as handle:
                lines = [json.loads(line) for line in handle if line.strip()]
            self.assertEqual(len(lines), 3)
            reloaded = LabelingQueue.load(path)
        self.assertEqual(reloaded.labeled, queue.labeled)
        self.assertEqual(reloaded.pending, [])
        self.assertEqual(reloaded.stats()["labeled"], 3)
        self.assertEqual(reloaded.stats()["label_counts"], {"pos": 2, "neg": 1})
        with self.assertRaises(ValueError):
            reloaded.add_item("a", "duplicate of labeled id")

    def test_invalid_label_submission(self):
        queue = LabelingQueue()
        queue.add_item("a", "text")
        with self.assertRaises(KeyError):
            queue.submit_label("missing", "pos")
        queue.submit_label("a", "pos")
        with self.assertRaises(ValueError):
            queue.submit_label("a", "neg")


if __name__ == "__main__":
    unittest.main()
