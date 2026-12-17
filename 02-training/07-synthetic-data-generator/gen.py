"""Seeded template generator for arithmetic word problems with JSONL I/O."""

import json
import random

NAMES = ["Ada", "Ben", "Cleo", "Dara", "Eli", "Fay", "Gus", "Hana"]
ITEMS = [
    "apples",
    "pencils",
    "marbles",
    "books",
    "stickers",
    "cookies",
    "coins",
    "cards",
]
OPERATIONS = ("add", "sub", "mul")


def generate(n, seed=0):
    """Generate n arithmetic word problems deterministically from seed."""
    if n < 0:
        raise ValueError("n must be non-negative")
    rng = random.Random(seed)
    records = []
    for index in range(n):
        operation = rng.choice(OPERATIONS)
        name = rng.choice(NAMES)
        item = rng.choice(ITEMS)
        if operation == "add":
            a = rng.randint(2, 50)
            b = rng.randint(2, 50)
            text = f"{name} has {a} {item}. {name} gets {b} more {item}."
            question = f"How many {item} does {name} have now?"
            answer = a + b
        elif operation == "sub":
            a = rng.randint(10, 60)
            b = rng.randint(1, a - 1)
            text = f"{name} has {a} {item}. {name} gives away {b} {item}."
            question = f"How many {item} does {name} have left?"
            answer = a - b
        else:
            a = rng.randint(2, 12)
            b = rng.randint(2, 12)
            text = f"{name} has {a} boxes of {item}. Each box holds {b} {item}."
            question = f"How many {item} are there in total?"
            answer = a * b
        records.append(
            {
                "id": f"synth-{index:05d}",
                "text": text,
                "question": question,
                "answer": answer,
                "operation": operation,
            }
        )
    return records


def split(records, val_fraction=0.25, seed=0):
    """Shuffle deterministically and split records into (train, val)."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    if n < 2:
        return shuffled, []
    val_size = min(n - 1, max(1, int(n * val_fraction)))
    return shuffled[val_size:], shuffled[:val_size]


def save_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records
