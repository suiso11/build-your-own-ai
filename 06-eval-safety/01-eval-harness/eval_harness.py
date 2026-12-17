"""Tiny evaluation harness: run cases through a model, check outputs, summarize, export JSON."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    expected: Any
    checker: str | Callable[[str], bool] = "exact"
    tags: tuple[str, ...] = ()


@dataclass
class Result:
    name: str
    passed: bool
    output: str | None
    error: str | None = None
    tags: tuple[str, ...] = ()


def check_output(output: str, expected: Any, checker: str | Callable[[str], bool] = "exact") -> bool:
    """Check model output against expected value using exact/contains/regex or a callable."""
    if callable(checker):
        return bool(checker(output))
    if checker == "exact":
        return output.strip() == str(expected).strip()
    if checker == "contains":
        return str(expected) in output
    if checker == "regex":
        return re.search(str(expected), output) is not None
    raise ValueError(f"unknown checker: {checker!r}")


def run_eval(model_fn: Callable[[str], Any], cases: Iterable[Case]) -> list[Result]:
    """Run every case; exceptions from the model or checker are recorded as failures."""
    results = []
    for case in cases:
        tags = tuple(case.tags)
        try:
            raw = model_fn(case.prompt)
        except Exception as exc:
            results.append(Result(case.name, False, None, f"{type(exc).__name__}: {exc}", tags))
            continue
        output = "" if raw is None else str(raw)
        try:
            passed = check_output(output, case.expected, case.checker)
            error = None
        except Exception as exc:
            passed, error = False, f"{type(exc).__name__}: {exc}"
        results.append(Result(case.name, passed, output, error, tags))
    return results


def summarize(results: Iterable[Result]) -> dict[str, Any]:
    """Aggregate pass counts, overall pass rate, and per-tag pass rates."""
    results = list(results)
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    by_tag: dict[str, dict[str, Any]] = {}
    for r in results:
        for tag in r.tags:
            bucket = by_tag.setdefault(tag, {"total": 0, "passed": 0})
            bucket["total"] += 1
            bucket["passed"] += int(r.passed)
    for bucket in by_tag.values():
        bucket["pass_rate"] = bucket["passed"] / bucket["total"]
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total if total else 0.0,
        "by_tag": by_tag,
    }


def export_json(results: Iterable[Result], path: str | Path | None = None) -> str:
    """Serialize results to JSON text; optionally also write it to path."""
    payload = [
        {"name": r.name, "passed": r.passed, "output": r.output, "error": r.error, "tags": list(r.tags)}
        for r in results
    ]
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text
