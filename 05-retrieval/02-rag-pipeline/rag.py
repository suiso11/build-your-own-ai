"""Minimal RAG pipeline: overlap chunking, hashed bag-of-words retrieval, prompt building, cited answers."""
import hashlib
import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN_RE.findall(text.lower())


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def chunk_text(text, size, overlap=0):
    """Split on whitespace into chunks of `size` words, consecutive chunks sharing `overlap` words."""
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be in [0, size)")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


class HashingEmbedder:
    """Deterministic hashed bag-of-words embedder with unsigned buckets and L2 normalization."""

    def __init__(self, dim=128):
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, text):
        vec = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest[:4], "big") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm:
            vec = [v / norm for v in vec]
        return vec


class Retriever:
    def __init__(self, dim=128):
        self.embedder = HashingEmbedder(dim)
        self.chunks = []
        self.vectors = []
        self._tokens = []

    def add(self, chunk):
        if not chunk or not chunk.strip():
            raise ValueError("chunk must be non-empty")
        self.chunks.append(chunk)
        self.vectors.append(self.embedder.embed(chunk))
        self._tokens.append(set(tokenize(chunk)))
        return len(self.chunks) - 1

    def add_text(self, text, size=50, overlap=10):
        return [self.add(chunk) for chunk in chunk_text(text, size, overlap)]

    def search(self, query, top_k=3):
        """Return [(chunk_index, chunk, score)] by descending cosine similarity; chunks sharing no token are skipped."""
        q_tokens = set(tokenize(query))
        if not self.chunks or not q_tokens or top_k <= 0:
            return []
        qvec = self.embedder.embed(query)
        scored = []
        for idx, (chunk, vec, tokens) in enumerate(zip(self.chunks, self.vectors, self._tokens)):
            if not (q_tokens & tokens):
                continue
            score = cosine_similarity(qvec, vec)
            if score > 0.0:
                scored.append((idx, chunk, score))
        scored.sort(key=lambda item: (-item[2], item[0]))
        return scored[:top_k]


def build_prompt(question, retrieved):
    lines = ["Answer the question using only the context below, and cite sources like [1]."]
    if retrieved:
        lines.append("Context:")
        for number, chunk in enumerate(retrieved, 1):
            lines.append(f"[{number}] {chunk}")
    else:
        lines.append("Context: (none)")
    lines.append(f"Question: {question}")
    lines.append("Answer:")
    return "\n".join(lines)


class RAGPipeline:
    def __init__(self, retriever=None, top_k=3, dim=128):
        self.retriever = retriever or Retriever(dim=dim)
        self.top_k = top_k

    def add_document(self, text, size=50, overlap=10):
        return self.retriever.add_text(text, size, overlap)

    def answer(self, question, generator):
        """Run retrieval + prompt + generator; returns {"answer": str, "citations": [...]}."""
        hits = self.retriever.search(question, top_k=self.top_k)
        prompt = build_prompt(question, [chunk for _, chunk, _ in hits])
        answer = generator(prompt)
        citations = [
            {"chunk_index": idx, "chunk": chunk, "score": score}
            for idx, chunk, score in hits
        ]
        return {"answer": answer, "citations": citations}
