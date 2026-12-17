"""LLM-as-a-judge helpers: rubric prompts, score/winner parsing, swap-mitigated pairwise judging, agreement stats."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Iterable


_RUBRIC_TEMPLATE = """You are an impartial judge. Score the response from 1 to 5 using the rubric below.

Rubric:
{rubric}

{task}Response:
{response}

Explain briefly, then end with a line exactly like: Score: X/5
"""

_PAIRWISE_TEMPLATE = """Compare Response A and Response B for the task below. Pick the better response.

Task:
{task}

Response A:
{response_a}

Response B:
{response_b}

End with a line exactly like: Winner: A (or B, or tie)
"""


def build_rubric_prompt(rubric: str, response: str, task: str = "") -> str:
    """Build a single-response scoring prompt containing task, rubric, and response."""
    task_block = f"Task:\n{task}\n\n" if task else ""
    return _RUBRIC_TEMPLATE.format(rubric=rubric, response=response, task=task_block)


def build_pairwise_prompt(task: str, response_a: str, response_b: str) -> str:
    """Build a pairwise comparison prompt with explicitly labeled responses A and B."""
    return _PAIRWISE_TEMPLATE.format(task=task, response_a=response_a, response_b=response_b)


def _json_objects(text: str):
    for candidate in [text.strip()] + re.findall(r"\{[^{}]*\}", text):
        try:
            data = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict):
            yield data


def parse_score(text: str) -> float:
    """Parse a judge score as 'Score: 4/5', bare '4/5', JSON {'score': 4}, or a bare number."""
    for data in _json_objects(text):
        if "score" in data:
            value = data["score"]
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                match = re.search(r"\d+(?:\.\d+)?", value)
                if match:
                    return float(match.group(0))
    match = re.search(r"score\s*[:=]\s*(\d+(?:\.\d+)?)(?:\s*/\s*\d+(?:\.\d+)?)?", text, re.I)
    if match:
        return float(match.group(1))
    match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*\d+(?:\.\d+)?", text)
    if match:
        return float(match.group(1))
    if re.fullmatch(r"\s*\d+(?:\.\d+)?\s*", text):
        return float(text)
    raise ValueError(f"no score found in judge text: {text!r}")


def parse_winner(text: str) -> str:
    """Parse 'Winner: A', JSON {'winner': 'B'}, or prose; returns 'A', 'B', or 'tie'."""
    for data in _json_objects(text):
        if "winner" in data:
            value = str(data["winner"]).strip().upper()
            if value in ("A", "B"):
                return value
            if value == "TIE":
                return "tie"
    match = re.search(r"winner\s*[:=]\s*[\"']?([AB])\b", text, re.I)
    if match:
        return match.group(1).upper()
    if re.search(r"winner\s*[:=]\s*[\"']?tie\b", text, re.I):
        return "tie"
    stripped = text.strip()
    if stripped.upper() in ("A", "B"):
        return stripped.upper()
    if stripped.lower() == "tie":
        return "tie"
    match = re.search(r"\b(?:response\s+)?([AB])\s+(?:is\s+)?(?:better|wins)\b", text, re.I)
    if match:
        return match.group(1).upper()
    raise ValueError(f"no winner found in judge text: {text!r}")


def judge_score(rubric: str, response: str, judge_fn: Callable[[str], str], task: str = "") -> float:
    """Single-response judging: build rubric prompt, call the judge, parse the score."""
    return parse_score(judge_fn(build_rubric_prompt(rubric, response, task)))


@dataclass(frozen=True)
class PairwiseResult:
    winner: str  # "A", "B", or "tie"
    inconsistent: bool
    votes: tuple[str, str]  # winner in original labels from the (A,B) and swapped (B,A) orders


def judge_pairwise(
    judge_fn: Callable[[str], str],
    task: str,
    response_a: str,
    response_b: str,
) -> PairwiseResult:
    """Judge both orders and average: a position flip is a tie and flagged inconsistent."""
    forward = parse_winner(judge_fn(build_pairwise_prompt(task, response_a, response_b)))
    swapped_raw = parse_winner(judge_fn(build_pairwise_prompt(task, response_b, response_a)))
    swapped = {"A": "B", "B": "A", "tie": "tie"}[swapped_raw]
    votes = (forward, swapped)
    inconsistent = set(votes) == {"A", "B"}
    if inconsistent or "tie" in votes:
        winner = "tie"
    else:
        winner = votes[0]
    return PairwiseResult(winner=winner, inconsistent=inconsistent, votes=votes)


def agreement_stats(
    predictions: Iterable[float],
    labels: Iterable[float],
    pass_threshold: float = 3.0,
) -> dict[str, float]:
    """Agreement between judge scores and reference labels: exact rate, pass/fail rate, MAE."""
    predictions, labels = list(predictions), list(labels)
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels must have the same length")
    total = len(predictions)
    if total == 0:
        return {"total": 0, "exact_agreement": 0.0, "pass_agreement": 0.0, "mae": 0.0}
    exact = sum(p == l for p, l in zip(predictions, labels)) / total
    pass_agree = sum((p >= pass_threshold) == (l >= pass_threshold) for p, l in zip(predictions, labels)) / total
    mae = sum(abs(p - l) for p, l in zip(predictions, labels)) / total
    return {"total": total, "exact_agreement": exact, "pass_agreement": pass_agree, "mae": mae}
