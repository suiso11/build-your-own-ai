"""Small deterministic benchmark suite with per-task scoring, timing, and candidate/baseline comparison."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Item:
    prompt: str
    expected: str


@dataclass(frozen=True)
class Task:
    name: str
    generate: Callable[[int], list[Item]]


def _arithmetic(seed: int) -> list[Item]:
    rng = random.Random(seed)
    items = []
    for _ in range(20):
        a, b = rng.randint(1, 20), rng.randint(1, 20)
        op = rng.choice(["+", "-", "*"])
        result = {"+": a + b, "-": a - b, "*": a * b}[op]
        items.append(Item(f"Compute: {a} {op} {b}", str(result)))
    return items


def _multiple_choice(seed: int) -> list[Item]:
    rng = random.Random(seed)
    items = []
    for _ in range(20):
        a, b = rng.randint(2, 10), rng.randint(2, 10)
        result = a * b
        distractors = rng.sample([x for x in range(max(0, result - 5), result + 6) if x != result], 3)
        options = [result] + distractors
        rng.shuffle(options)
        expected = "ABCD"[options.index(result)]
        letters = " ".join(f"{'ABCD'[i]}) {v}" for i, v in enumerate(options))
        items.append(Item(f"Multiple choice: what is {a} * {b}? {letters}", expected))
    return items


def _string_functions(seed: int) -> list[Item]:
    rng = random.Random(seed)
    words = ["hello", "world", "python", "benchmark", "guardrail", "safety", "evaluation", "judge"]
    templates = {
        "reverse": ("Reverse the string '{w}'", lambda w: w[::-1]),
        "upper": ("Uppercase the string '{w}'", lambda w: w.upper()),
        "length": ("Length of the string '{w}'", lambda w: str(len(w))),
        "first": ("First character of '{w}'", lambda w: w[0]),
    }
    items = []
    for _ in range(20):
        word = rng.choice(words)
        template, fn = templates[rng.choice(sorted(templates))]
        items.append(Item(template.format(w=word), fn(word)))
    return items


DEFAULT_TASKS = (
    Task("arithmetic", _arithmetic),
    Task("multiple_choice", _multiple_choice),
    Task("string_functions", _string_functions),
)


def run_benchmark(
    model_fn: Callable[[str], str],
    tasks: tuple[Task, ...] | list[Task] | None = None,
    seed: int = 0,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, dict[str, float | int]]:
    """Run each task's dataset and return score, counts, and elapsed clock time."""
    tasks = DEFAULT_TASKS if tasks is None else tasks
    report: dict[str, dict[str, float | int]] = {}
    for index, task in enumerate(tasks):
        start = clock()
        items = task.generate(seed + index)
        passed = 0
        for item in items:
            try:
                answer = str(model_fn(item.prompt)).strip()
            except Exception:
                answer = ""
            if answer == str(item.expected).strip():
                passed += 1
        elapsed = clock() - start
        total = len(items)
        report[task.name] = {
            "score": passed / total if total else 0.0,
            "passed": passed,
            "total": total,
            "elapsed": elapsed,
        }
    return report


def _score_of(entry) -> float:
    return float(entry["score"]) if isinstance(entry, dict) else float(entry)


def compare(candidate: dict, baseline: dict) -> dict:
    """Compare candidate vs baseline reports; list regressions, improvements, unchanged, deltas."""
    regressions, improvements, unchanged = [], [], []
    deltas: dict[str, float] = {}
    for name in sorted(set(candidate) | set(baseline)):
        delta = _score_of(candidate.get(name, 0.0)) - _score_of(baseline.get(name, 0.0))
        deltas[name] = delta
        if delta < -1e-9:
            regressions.append(name)
        elif delta > 1e-9:
            improvements.append(name)
        else:
            unchanged.append(name)
    return {
        "regressions": regressions,
        "improvements": improvements,
        "unchanged": unchanged,
        "deltas": deltas,
    }
