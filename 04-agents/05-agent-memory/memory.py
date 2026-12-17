"""Agent memory: short-term buffer, JSON episodic store, scored recall, budget compaction."""
import json
import math
import os
import re
import time
from collections import deque
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")


def _keywords(text):
    return set(_WORD.findall(text.lower()))


class AgentMemory:
    def __init__(self, path=None, *, short_term_limit=8, token_budget=120,
                 half_life=7 * 86400, clock=time.time):
        self.path = Path(path) if path else None
        self.short_term_limit = short_term_limit
        self.token_budget = token_budget
        self.half_life = half_life
        self.clock = clock
        self.short_term = deque()
        self.summary = ""
        self.episodes = self._load()

    def _load(self):
        if self.path and self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return []

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.episodes, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    @staticmethod
    def _token_count(text):
        return len(text.split())

    def _compact(self):
        tokens = sum(self._token_count(t) for t in self.short_term)
        while self.short_term and (
            len(self.short_term) > self.short_term_limit or tokens > self.token_budget
        ):
            evicted = self.short_term.popleft()
            tokens -= self._token_count(evicted)
            line = " ".join(evicted.split()[:6])
            if line:
                self.summary = f"{self.summary}; {line}".strip("; ")
        cap = max(1, self.token_budget // 2)
        words = self.summary.split()
        if len(words) > cap:
            self.summary = " ".join(words[-cap:])

    def remember(self, text, importance=1.0, timestamp=None):
        ts = self.clock() if timestamp is None else timestamp
        episode = {
            "text": text,
            "importance": float(importance),
            "timestamp": float(ts),
            "keywords": sorted(_keywords(text)),
        }
        self.episodes.append(episode)
        self.short_term.append(text)
        self._compact()
        self.save()
        return episode

    def recall(self, query, k=5, now=None):
        now = self.clock() if now is None else now
        query_words = _keywords(query)
        scored = []
        for episode in self.episodes:
            overlap = len(query_words & set(episode["keywords"]))
            relevance = overlap / len(query_words) if query_words else 0.0
            age = max(0.0, now - episode["timestamp"])
            if self.half_life > 0:
                recency = math.exp(-math.log(2) * age / self.half_life)
            else:
                recency = 1.0 if age == 0 else 0.0
            score = 2.0 * relevance + 0.5 * episode["importance"] + recency
            scored.append({**episode, "score": round(score, 6)})
        scored.sort(key=lambda e: (-e["score"], -e["timestamp"], e["text"]))
        return scored[:k]
