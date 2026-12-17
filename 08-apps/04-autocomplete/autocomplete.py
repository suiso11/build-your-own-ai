"""Code autocomplete: n-gram token language model with context backoff and JSON persistence."""

import json
import re
from collections import Counter
from pathlib import Path

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\w\s]")
_SMOOTHING = 1.0


def tokenize(text):
    """Split source-like text into identifiers, numbers and single-char operators."""
    return _TOKEN_RE.findall(text)


class AutocompleteModel:
    """Rank identifier completions by interpolated backoff n-gram probabilities.

    Contexts are stored for token lengths 1..order-1. Scoring starts from the
    unigram probability and interpolates each longer matching context suffix
    with add-one smoothing, so a strong context can outrank global frequency.
    """

    def __init__(self, order=2):
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = int(order)
        self.total_tokens = 0
        self.unigram = Counter()
        self.contexts = {}

    def train(self, corpus):
        """Accumulate n-gram counts from a source-like text corpus."""
        tokens = tokenize(corpus)
        max_context = self.order - 1
        for i, token in enumerate(tokens):
            self.total_tokens += 1
            self.unigram[token] += 1
            for k in range(1, min(max_context, i) + 1):
                ctx = tuple(tokens[i - k:i])
                self.contexts.setdefault(ctx, Counter())[token] += 1
        return self

    def _probability(self, token, ctx):
        p = self.unigram.get(token, 0) / self.total_tokens if self.total_tokens else 0.0
        max_context = min(self.order - 1, len(ctx))
        for k in range(1, max_context + 1):
            dist = self.contexts.get(tuple(ctx[-k:]))
            if not dist:
                continue
            total = sum(dist.values())
            p = (dist.get(token, 0) + _SMOOTHING * p) / (total + _SMOOTHING)
        return p

    def suggest(self, prefix, context="", top_k=5):
        """Return up to top_k vocabulary tokens completing prefix, best first.

        Exact matches and unseen prefixes yield no candidates. ``context`` is
        either preceding source text or a sequence of preceding tokens.
        """
        if not prefix or top_k <= 0 or self.total_tokens == 0:
            return []
        if isinstance(context, str):
            ctx = tokenize(context)
        else:
            ctx = list(context or ())
        scored = []
        for token, count in self.unigram.items():
            if len(token) > len(prefix) and token.startswith(prefix):
                prob = self._probability(token, ctx)
                scored.append((-prob, -count, token))
        scored.sort()
        return [token for _, _, token in scored[:top_k]]

    def to_dict(self):
        contexts = [
            {"tokens": list(ctx), "next": dict(sorted(dist.items()))}
            for ctx, dist in sorted(self.contexts.items())
        ]
        return {
            "order": self.order,
            "total_tokens": self.total_tokens,
            "unigram": dict(sorted(self.unigram.items())),
            "contexts": contexts,
        }

    @classmethod
    def from_dict(cls, data):
        model = cls(order=data["order"])
        model.total_tokens = data["total_tokens"]
        model.unigram = Counter(data["unigram"])
        model.contexts = {
            tuple(entry["tokens"]): Counter(entry["next"])
            for entry in data["contexts"]
        }
        return model

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
