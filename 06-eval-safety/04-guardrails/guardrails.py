"""Composable guardrail pipeline: block/redact/flag filters for PII, length, blocklists, and allowlists."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

EMAIL_RE = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
PHONE_RE = r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)"

ACTIONS = ("block", "redact", "flag")


@dataclass(frozen=True)
class Violation:
    filter: str
    action: str
    detail: str


@dataclass(frozen=True)
class Outcome:
    allowed: bool
    text: str
    violations: tuple[Violation, ...] = ()


class Filter:
    """Base filter: subclasses implement apply(text) -> (text, violations)."""

    def __init__(self, name: str | None = None, action: str = "block"):
        if action not in ACTIONS:
            raise ValueError(f"unknown action: {action!r}")
        self.name = name or type(self).__name__
        self.action = action

    def apply(self, text: str) -> tuple[str, list[Violation]]:
        raise NotImplementedError


class RegexFilter(Filter):
    """Match a regex; redact matches by default or just block/flag the text."""

    def __init__(
        self,
        pattern: str | re.Pattern,
        replacement: str = "[REDACTED]",
        action: str = "redact",
        name: str | None = None,
        flags: int = 0,
    ):
        super().__init__(name=name, action=action)
        self.pattern = re.compile(pattern, flags) if isinstance(pattern, str) else pattern
        self.replacement = replacement

    def apply(self, text: str) -> tuple[str, list[Violation]]:
        matches = list(self.pattern.finditer(text))
        if not matches:
            return text, []
        if self.action == "redact":
            text = self.pattern.sub(self.replacement, text)
        return text, [Violation(self.name, self.action, f"matched {m.group(0)!r}") for m in matches]


class MaxLength(Filter):
    """Block or flag text longer than limit characters."""

    def __init__(self, limit: int, action: str = "block", name: str = "max_length"):
        super().__init__(name=name, action=action)
        self.limit = limit

    def apply(self, text: str) -> tuple[str, list[Violation]]:
        if len(text) <= self.limit:
            return text, []
        return text, [Violation(self.name, self.action, f"length {len(text)} exceeds {self.limit}")]


class Blocklist(Filter):
    """Block or flag text containing any blocked term."""

    def __init__(
        self,
        terms: Iterable[str],
        action: str = "block",
        name: str = "blocklist",
        case_sensitive: bool = False,
    ):
        super().__init__(name=name, action=action)
        self.terms = tuple(terms)
        self.case_sensitive = case_sensitive

    def apply(self, text: str) -> tuple[str, list[Violation]]:
        haystack = text if self.case_sensitive else text.lower()
        violations = []
        for term in self.terms:
            needle = term if self.case_sensitive else term.lower()
            if needle and needle in haystack:
                violations.append(Violation(self.name, self.action, f"blocked term {term!r}"))
        return text, violations


class Allowlist(Filter):
    """Block or flag text that contains none of the allowed terms."""

    def __init__(
        self,
        terms: Iterable[str],
        action: str = "block",
        name: str = "allowlist",
        case_sensitive: bool = False,
    ):
        super().__init__(name=name, action=action)
        self.terms = tuple(terms)
        self.case_sensitive = case_sensitive

    def apply(self, text: str) -> tuple[str, list[Violation]]:
        haystack = text if self.case_sensitive else text.lower()
        for term in self.terms:
            needle = term if self.case_sensitive else term.lower()
            if needle and needle in haystack:
                return text, []
        return text, [Violation(self.name, self.action, "no allowed term present")]


class Guardrails:
    """Run all filters in order, collecting violations and applying redactions."""

    def __init__(self, filters: Iterable[Filter] = ()):
        self.filters = list(filters)

    def add(self, filt: Filter) -> "Guardrails":
        self.filters.append(filt)
        return self

    def check(self, text: str) -> Outcome:
        current = text
        violations: list[Violation] = []
        for filt in self.filters:
            current, found = filt.apply(current)
            violations.extend(found)
        allowed = not any(v.action == "block" for v in violations)
        return Outcome(allowed=allowed, text=current, violations=tuple(violations))
