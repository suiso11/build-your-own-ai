"""Labeling queue with entropy-based active-learning selection and JSONL storage."""

import json
import math


def entropy(probs):
    """Shannon entropy in nats of a probability distribution."""
    return -sum(p * math.log(p) for p in probs if p > 0.0)


class LabelingQueue:
    """FIFO queue of unlabeled items with entropy-ranked selection and labeled JSONL store."""

    def __init__(self):
        self._pending = []
        self._labeled = []
        self._label_by_id = {}

    @property
    def pending(self):
        return list(self._pending)

    @property
    def labeled(self):
        return list(self._labeled)

    def add_item(self, item_id, text):
        if item_id in self._label_by_id or any(
            item["id"] == item_id for item in self._pending
        ):
            raise ValueError(f"duplicate item id: {item_id}")
        item = {"id": item_id, "text": text}
        self._pending.append(item)
        return item

    def submit_label(self, item_id, label):
        for index, item in enumerate(self._pending):
            if item["id"] == item_id:
                self._pending.pop(index)
                record = {"id": item_id, "text": item["text"], "label": label}
                self._labeled.append(record)
                self._label_by_id[item_id] = record
                return record
        if item_id in self._label_by_id:
            raise ValueError(f"item already labeled: {item_id}")
        raise KeyError(item_id)

    def select_uncertain(self, predictions, k=1):
        """Return up to k pending items with highest prediction entropy.

        predictions maps item id to a probability distribution; items without a
        prediction are skipped. Ties keep queue order.
        """
        scored = [
            (entropy(predictions[item["id"]]), index, item)
            for index, item in enumerate(self._pending)
            if item["id"] in predictions
        ]
        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        return [item for _, _, item in scored[: max(k, 0)]]

    def stats(self):
        label_counts = {}
        for record in self._labeled:
            label_counts[record["label"]] = label_counts.get(record["label"], 0) + 1
        return {
            "total": len(self._pending) + len(self._labeled),
            "pending": len(self._pending),
            "labeled": len(self._labeled),
            "label_counts": label_counts,
        }

    def save(self, path):
        with open(path, "w", encoding="utf-8") as handle:
            for record in self._labeled:
                handle.write(json.dumps(record) + "\n")

    @classmethod
    def load(cls, path):
        queue = cls()
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                queue._labeled.append(record)
                queue._label_by_id[record["id"]] = record
        return queue
