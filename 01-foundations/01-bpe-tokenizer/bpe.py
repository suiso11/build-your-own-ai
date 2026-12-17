"""Byte-level BPE tokenizer, stdlib only.

Base vocabulary is the 256 byte values; learned merges take ids 256+.
Text is pre-tokenized GPT-2 style: leading spaces attach to the following word.
"""

import json
import re
from collections import Counter

_PRETOKEN = re.compile(r" ?\S+|\s+(?!\S)|\s+")


class BPETokenizer:
    def __init__(self, merges=None):
        self.merges = [tuple(m) for m in (merges or [])]
        self._ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._vocab = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self._vocab[256 + i] = self._vocab[a] + self._vocab[b]

    @property
    def vocab_size(self):
        return len(self._vocab)

    def train(self, text, vocab_size):
        """Learn merges from text until the vocab reaches vocab_size (or stalls)."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256")
        words = Counter(tuple(w.encode()) for w in _PRETOKEN.findall(text))
        merges = []
        while 256 + len(merges) < vocab_size:
            counts = Counter()
            for word, freq in words.items():
                for pair in zip(word, word[1:]):
                    counts[pair] += freq
            if not counts:
                break
            pair = max(counts, key=lambda p: (counts[p], p))
            new_id = 256 + len(merges)
            merges.append(pair)
            words = Counter(
                {self._merge(word, pair, new_id): freq for word, freq in words.items()}
            )
        self.__init__(merges)
        return self

    @staticmethod
    def _merge(ids, pair, new_id):
        out = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return tuple(out)

    def encode(self, text):
        ids = []
        for chunk in _PRETOKEN.findall(text):
            part = list(chunk.encode())
            while len(part) > 1:
                best_i, best_rank = None, None
                for i in range(len(part) - 1):
                    rank = self._ranks.get((part[i], part[i + 1]))
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_i, best_rank = i, rank
                if best_i is None:
                    break
                part[best_i:best_i + 2] = [256 + best_rank]
            ids.extend(part)
        return ids

    def decode(self, ids):
        return b"".join(self._vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": [list(p) for p in self.merges]}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["merges"])
