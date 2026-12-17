"""Prefix prompt cache: canonical hashing, LRU eviction by entries/tokens, TTL, stats."""

import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass


def canonical_key(messages):
    """Hash a message list; dict key insertion order is ignored, message order is not."""
    blob = json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def estimate_tokens(messages):
    blob = json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return max(1, (len(blob) + 3) // 4)


@dataclass
class CacheEntry:
    key: str
    prefix: list
    response: object
    tokens: int
    created_at: float

    def to_dict(self):
        return {
            "key": self.key,
            "prefix": self.prefix,
            "response": self.response,
            "tokens": self.tokens,
            "created_at": self.created_at,
        }


class PromptCache:
    def __init__(self, max_entries=128, max_tokens=100_000, ttl=None, clock=None):
        self.max_entries = max_entries
        self.max_tokens = max_tokens
        self.ttl = ttl
        self.clock = clock or time.monotonic
        self._entries = OrderedDict()  # key -> CacheEntry, oldest first
        self.total_tokens = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0

    def __len__(self):
        return len(self._entries)

    def _expired(self, entry, now):
        return self.ttl is not None and (now - entry.created_at) >= self.ttl

    def put(self, messages, response, tokens=None):
        """Store response for a message prefix; returns the cache key."""
        key = canonical_key(messages)
        if key in self._entries:
            self.total_tokens -= self._entries.pop(key).tokens
        tokens = estimate_tokens(messages) if tokens is None else int(tokens)
        if self.max_entries <= 0 or self.max_tokens < tokens:
            self._entries.pop(key, None)
            return key
        entry = CacheEntry(key, messages, response, tokens, self.clock())
        self._entries[key] = entry
        self.total_tokens += tokens
        self._evict()
        return key

    def get(self, messages):
        """Return cached response or None; expired entries count as misses."""
        key = canonical_key(messages)
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        if self._expired(entry, self.clock()):
            del self._entries[key]
            self.total_tokens -= entry.tokens
            self.expirations += 1
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry.response

    def get_entry(self, messages):
        """Like get() but returns the full CacheEntry (prefix + response)."""
        key = canonical_key(messages)
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._expired(entry, self.clock()):
            del self._entries[key]
            self.total_tokens -= entry.tokens
            self.expirations += 1
            return None
        self._entries.move_to_end(key)
        return entry

    def _evict(self):
        while self._entries and (len(self._entries) > self.max_entries or
                                 self.total_tokens > self.max_tokens):
            _, old = self._entries.popitem(last=False)
            self.total_tokens -= old.tokens
            self.evictions += 1

    def clear(self):
        self._entries.clear()
        self.total_tokens = 0

    @property
    def hit_rate(self):
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
