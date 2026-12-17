"""Minimal autoregressive decoding: greedy, temperature, top-k and top-p sampling with seeded RNG."""

import math
import random


def _probabilities(logits, temperature, top_k, top_p):
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    scaled = [v / temperature for v in logits]
    order = sorted(range(len(scaled)), key=lambda i: (-scaled[i], i))
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        order = order[:top_k]
    if top_p is not None:
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        peak = scaled[order[0]]
        total = sum(math.exp(scaled[i] - peak) for i in order)
        kept = []
        cumulative = 0.0
        for i in order:
            kept.append(i)
            cumulative += math.exp(scaled[i] - peak) / total
            if cumulative >= top_p:
                break
        order = kept
    peak = scaled[order[0]]
    masses = {i: math.exp(scaled[i] - peak) for i in order}
    total = sum(masses.values())
    probs = [0.0] * len(logits)
    for i, mass in masses.items():
        probs[i] = mass / total
    return probs


def sample_token(logits, temperature=1.0, top_k=None, top_p=None, rng=None):
    """Sample one token id from logits; temperature=0 is greedy argmax."""
    if not logits:
        raise ValueError("logits must be non-empty")
    if temperature == 0:
        return max(range(len(logits)), key=lambda i: logits[i])
    probs = _probabilities(logits, temperature, top_k, top_p)
    r = (rng or random).random()
    cumulative = 0.0
    last = 0
    for i, p in enumerate(probs):
        if p <= 0.0:
            continue
        cumulative += p
        last = i
        if r < cumulative:
            return i
    return last


def generate(logits_fn, prompt_ids, max_tokens, stop=None, temperature=1.0,
             top_k=None, top_p=None, seed=0):
    """Generate up to max_tokens ids after prompt_ids; halts before emitting a stop token.

    logits_fn(ids) returns next-token logits for the full sequence ids (prompt + generated).
    """
    stop_tokens = set(stop or ())
    ids = list(prompt_ids)
    generated = []
    rng = random.Random(seed)
    for _ in range(max_tokens):
        logits = logits_fn(ids)
        token = sample_token(logits, temperature, top_k, top_p, rng)
        if token in stop_tokens:
            break
        generated.append(token)
        ids.append(token)
    return generated
