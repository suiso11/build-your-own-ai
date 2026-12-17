"""Deep research agent: local search, question planning, cited notes, synthesis."""
import re
from dataclasses import dataclass

STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "in", "into", "is", "it", "its", "of", "on", "or",
    "that", "the", "this", "to", "was", "were", "what", "when", "which",
    "who", "why", "with",
}

_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]*")


def tokenize(text):
    return [word for word in _WORD_RE.findall(text.lower()) if word not in STOPWORDS]


class SearchBackend:
    """Local keyword-overlap search over an in-memory document corpus."""

    def __init__(self, docs):
        self.docs = dict(docs)

    def search(self, query, limit=3):
        terms = set(tokenize(query))
        if not terms:
            return []
        scored = []
        for doc_id in sorted(self.docs):
            tokens = tokenize(self.docs[doc_id])
            score = sum(1 for token in tokens if token in terms)
            if score:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]


class Planner:
    """Decompose a question into independent subquestions."""

    def decompose(self, question):
        parts = re.split(r"\s+and\s+", question.strip(), flags=re.IGNORECASE)
        subquestions = [part.strip(" ?.;,") for part in parts]
        subquestions = [part for part in subquestions if part]
        return subquestions or [question.strip()]


@dataclass
class Report:
    question: str
    text: str
    citations: list
    subquestions: list
    notes: list


def _best_sentence(text, terms):
    best = None
    for match in _SENTENCE_RE.finditer(text):
        raw = match.group()
        sentence = raw.strip()
        if not sentence:
            continue
        start = match.start() + raw.index(sentence)
        end = start + len(sentence)
        overlap = len(set(tokenize(sentence)) & terms)
        if best is None or overlap > best[0]:
            best = (overlap, sentence, start, end)
    if best is None:
        return None
    return best[1], best[2], best[3]


class ResearchAgent:
    def __init__(self, backend, planner=None, max_iterations=2, results_per_search=3):
        self.backend = backend
        self.planner = planner or Planner()
        self.max_iterations = max_iterations
        self.results_per_search = results_per_search

    def research(self, question):
        subquestions = self.planner.decompose(question)
        notes = []
        for subquestion in subquestions:
            terms = set(tokenize(subquestion))
            seen = set()
            for _ in range(self.max_iterations):
                results = self.backend.search(subquestion, limit=self.results_per_search)
                candidate = next((doc_id for doc_id, _ in results if doc_id not in seen), None)
                if candidate is None:
                    break
                seen.add(candidate)
                extracted = _best_sentence(self.backend.docs[candidate], terms)
                if extracted is None:
                    continue
                sentence, start, end = extracted
                notes.append({
                    "subquestion": subquestion,
                    "text": sentence,
                    "citation": {"doc_id": candidate, "span": (start, end)},
                })
        return self._synthesize(question, subquestions, notes)

    def _synthesize(self, question, subquestions, notes):
        lines = [f"Question: {question}"]
        citations = []
        if not notes:
            lines.append("No relevant documents found.")
            return Report(question, "\n".join(lines), citations, subquestions, notes)
        for subquestion in subquestions:
            relevant = [note for note in notes if note["subquestion"] == subquestion]
            if not relevant:
                lines.append(f"{subquestion}: No relevant documents found.")
                continue
            lines.append(f"{subquestion}:")
            for note in relevant:
                citations.append(dict(note["citation"]))
                lines.append(f"- {note['text']} [{len(citations)}]")
        return Report(question, "\n".join(lines), citations, subquestions, notes)
