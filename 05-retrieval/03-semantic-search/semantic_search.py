"""TF-IDF search index with lowercased tokenization, AND queries, cosine ranking and JSON persistence."""
import json
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN_RE.findall(text.lower())


class TfidfIndex:
    def __init__(self):
        self._docs = {}      # doc_id -> Counter(term -> count)
        self._lengths = {}   # doc_id -> token count
        self._texts = {}     # doc_id -> original text (for persistence)
        self._df = Counter() # term -> document frequency
        self._postings = {}  # term -> set(doc_id)

    def __len__(self):
        return len(self._docs)

    def add_document(self, doc_id, text):
        """Add or replace a document; incremental adds immediately affect IDF weights."""
        if doc_id in self._docs:
            self.remove_document(doc_id)
        tokens = tokenize(text)
        counts = Counter(tokens)
        self._docs[doc_id] = counts
        self._lengths[doc_id] = len(tokens)
        self._texts[doc_id] = text
        for term in counts:
            self._df[term] += 1
            self._postings.setdefault(term, set()).add(doc_id)
        return doc_id

    def remove_document(self, doc_id):
        counts = self._docs.pop(doc_id, None)
        if counts is None:
            return False
        self._texts.pop(doc_id, None)
        self._lengths.pop(doc_id, None)
        for term in counts:
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]
                self._postings.pop(term, None)
            else:
                self._postings[term].discard(doc_id)
        return True

    def idf(self, term):
        n = len(self._docs)
        return math.log((n + 1) / (self._df.get(term, 0) + 1)) + 1.0

    def search(self, query, top_k=5):
        """AND semantics: only documents containing every query term are scored, ranked by cosine."""
        terms = tokenize(query)
        if not terms or not self._docs or top_k <= 0:
            return []
        unique = list(dict.fromkeys(terms))
        candidates = None
        for term in unique:
            posting = self._postings.get(term)
            if not posting:
                return []
            candidates = set(posting) if candidates is None else candidates & posting
            if not candidates:
                return []
        q_counts = Counter(terms)
        q_weights = {t: (q_counts[t] / len(terms)) * self.idf(t) for t in unique}
        q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
        scored = []
        for doc_id in candidates:
            counts = self._docs[doc_id]
            length = self._lengths[doc_id]
            dot = 0.0
            doc_sq = 0.0
            for term, count in counts.items():
                weight = (count / length) * self.idf(term)
                doc_sq += weight * weight
                if term in q_weights:
                    dot += weight * q_weights[term]
            score = dot / (q_norm * math.sqrt(doc_sq)) if q_norm and doc_sq else 0.0
            scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], str(item[0])))
        return scored[:top_k]

    def save(self, path):
        data = {
            "documents": [
                {"id": doc_id, "text": self._texts[doc_id]} for doc_id in self._docs
            ]
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        index = cls()
        for doc in data["documents"]:
            index.add_document(doc["id"], doc["text"])
        return index
