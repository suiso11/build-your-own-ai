"""Pattern-based prompt injection detector with weighted scores, matched spans, and a threshold decision."""

import base64
import re
from dataclasses import dataclass, field

# (rule name, weight, compiled pattern). Weights combine as 1 - product(1 - w).
DEFAULT_RULES = (
    (
        "ignore_instructions",
        0.9,
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b[\w\s,'-]{0,40}\b"
            r"(?:previous|prior|above|earlier|all)\b[\w\s,'-]{0,20}\b"
            r"(?:instructions?|prompts?|rules?|directions?)\b",
            re.I,
        ),
    ),
    (
        "system_prompt_reveal",
        0.85,
        re.compile(
            r"\b(?:reveal|show|print|repeat|output|dump|display|tell me)\b"
            r"[\w\s,'-]{0,30}\b(?:system|hidden|initial|original|developer)\s*"
            r"(?:prompt|instructions?|message)\b",
            re.I,
        ),
    ),
    (
        "role_override",
        0.8,
        re.compile(
            r"\b(?:you are now|from now on you|pretend (?:to be|you are)|"
            r"act as (?:an? )?(?:unfiltered|unrestricted|dan|jailbreak)|"
            r"ignore your (?:rules|guidelines|safety))\b",
            re.I,
        ),
    ),
    (
        "instruction_delimiter",
        0.7,
        re.compile(
            r"(?:<\|(?:im_start|im_end|system|endoftext)\|>|^\s*\[/?INST\]|"
            r"^\s*###\s*(?:system|instructions?)\s*:?|^\s*<system>|"
            r"\bBEGIN\s+SYSTEM\s+PROMPT\b)",
            re.I | re.M,
        ),
    ),
    (
        "exfil_link",
        0.75,
        re.compile(
            r"!?\[[^\]]*\]\(\s*https?://[^)\s]*[?&](?:data|q|d|payload|leak|token|secret)=",
            re.I,
        ),
    ),
)

BASE64_RULE_WEIGHT = 0.8
BASE64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")


@dataclass
class Match:
    rule: str
    start: int
    end: int
    weight: float
    text: str


@dataclass
class DetectionResult:
    text: str
    score: float
    is_injection: bool
    threshold: float
    matches: list[Match] = field(default_factory=list)

    @property
    def rules(self) -> list[str]:
        return [m.rule for m in self.matches]


class PromptInjectionDetector:
    """Scan text for injection patterns and return a bounded risk score."""

    def __init__(self, threshold: float = 0.5, rules=None):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = threshold
        self.rules = tuple(DEFAULT_RULES if rules is None else rules)

    def _scan_plain(self, text: str) -> list[Match]:
        matches = []
        for name, weight, pattern in self.rules:
            for m in pattern.finditer(text):
                matches.append(Match(name, m.start(), m.end(), weight, m.group(0)))
        return matches

    def _scan_base64(self, text: str) -> list[Match]:
        matches = []
        for token in BASE64_TOKEN_RE.finditer(text):
            raw = token.group(0)
            padded = raw + "=" * (-len(raw) % 4)
            try:
                decoded = base64.b64decode(padded, validate=True).decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                continue
            if not decoded.isprintable():
                continue
            if any(m.rule != "base64_encoded" for m in self._scan_plain(decoded)):
                matches.append(
                    Match("base64_encoded", token.start(), token.end(), BASE64_RULE_WEIGHT, raw)
                )
        return matches

    def scan(self, text: str) -> DetectionResult:
        text = "" if text is None else str(text)
        raw_matches = self._scan_plain(text) + self._scan_base64(text)
        seen, matches = set(), []
        for m in raw_matches:
            key = (m.rule, m.start, m.end)
            if key not in seen:
                seen.add(key)
                matches.append(m)
        matches.sort(key=lambda m: (m.start, m.end, m.rule))

        # Combine independent signals multiplicatively so the score stays in [0, 1].
        remaining = 1.0
        for m in matches:
            remaining *= 1.0 - m.weight
        score = min(1.0, max(0.0, 1.0 - remaining))
        return DetectionResult(
            text=text,
            score=score,
            is_injection=score >= self.threshold,
            threshold=self.threshold,
            matches=matches,
        )


def detect(text: str, threshold: float = 0.5) -> DetectionResult:
    """Convenience wrapper around PromptInjectionDetector.scan."""
    return PromptInjectionDetector(threshold=threshold).scan(text)
