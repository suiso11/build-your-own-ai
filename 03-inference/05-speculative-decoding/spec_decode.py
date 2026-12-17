"""Speculative decoding: draft proposes tokens, target verifies with rejection sampling."""

import random
from dataclasses import dataclass


@dataclass
class DecodeResult:
    tokens: list
    accepted: int
    proposed: int

    @property
    def acceptance_rate(self):
        return self.accepted / self.proposed if self.proposed else 0.0


def _argmax(probs):
    return max(range(len(probs)), key=lambda i: (probs[i], -i))


def _sample(probs, rng):
    total = sum(probs)
    if total <= 0:
        raise ValueError("probabilities must have positive mass")
    r = rng.random() * total
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r < acc:
            return i
    return len(probs) - 1


def _residual(target, draft):
    n = max(len(target), len(draft))
    raw = [max(0.0, (target[i] if i < len(target) else 0.0) - (draft[i] if i < len(draft) else 0.0))
           for i in range(n)]
    return raw if sum(raw) > 0 else list(target)


def verify(target_probs, draft_probs, draft_tokens, rng=None, greedy=False):
    """Verify drafted tokens; on first rejection resample from the residual and stop."""
    rng = rng or random.Random(0)
    k = len(draft_tokens)
    if len(target_probs) < k or len(draft_probs) < k:
        raise ValueError("need a distribution per drafted token")
    tokens = []
    for i in range(k):
        p, q, d = target_probs[i], draft_probs[i], draft_tokens[i]
        if greedy:
            best = _argmax(p)
            tokens.append(best)
            if d != best:
                return DecodeResult(tokens, i, k)
            continue
        pd = p[d] if d < len(p) else 0.0
        qd = q[d] if d < len(q) else 0.0
        accept = (pd > 0) if qd <= 0 else rng.random() < min(1.0, pd / qd)
        if accept:
            tokens.append(d)
        else:
            tokens.append(_sample(_residual(p, q), rng))
            return DecodeResult(tokens, i, k)
    if len(target_probs) > k:
        nxt = target_probs[k]
        tokens.append(_argmax(nxt) if greedy else _sample(nxt, rng))
    return DecodeResult(tokens, k, k)


def propose(draft_probs, rng=None, greedy=False):
    """Draw one token per draft distribution."""
    rng = rng or random.Random(0)
    return [_argmax(q) if greedy else _sample(q, rng) for q in draft_probs]


def speculative_decode(target_probs, draft_probs, rng=None, greedy=False):
    """Run one speculative step: draft k tokens, verify against target distributions.

    target_probs needs at least len(draft_probs) entries, plus one extra for the
    bonus token after full acceptance. Empty draft returns a single target token.
    """
    rng = rng or random.Random(0)
    k = len(draft_probs)
    if len(target_probs) < k:
        raise ValueError("target_probs shorter than draft_probs")
    if k == 0:
        if not target_probs:
            raise ValueError("need at least one target distribution")
        nxt = target_probs[0]
        token = _argmax(nxt) if greedy else _sample(nxt, rng)
        return DecodeResult([token], 0, 0)
    draft_tokens = propose(draft_probs, rng, greedy=greedy)
    return verify(target_probs, draft_probs, draft_tokens, rng, greedy=greedy)
