"""Local search engine: in-memory link-graph crawl, HTML text extraction, inverted index, BM25, snippets."""
import math
import re
from collections import deque
from html.parser import HTMLParser
from urllib.parse import urljoin

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN_RE.findall(text.lower())


def _collapse(text):
    return re.sub(r"\s+", " ", text).strip()


class _PageParser(HTMLParser):
    SKIP = {"script", "style"}

    def __init__(self):
        super().__init__()
        self.title_parts = []
        self.text_parts = []
        self.links = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._skip_depth:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self.text_parts.append(data)


def parse_html(html):
    parser = _PageParser()
    parser.feed(html)
    parser.close()
    return {
        "title": _collapse(" ".join(parser.title_parts)),
        "text": _collapse(" ".join(parser.text_parts)),
        "links": parser.links,
    }


class SearchEngine:
    def __init__(self, k1=1.5, b=0.75, title_boost=1.0):
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.pages = {}       # url -> raw html (in-memory link graph)
        self._docs = {}       # url -> parsed doc + counts
        self._postings = {}   # term -> {url: term frequency}
        self._total_length = 0

    def add_page(self, url, html):
        self.pages[url] = html

    def _remove_page(self, url):
        doc = self._docs.pop(url, None)
        if doc is None:
            return
        self._total_length -= doc["length"]
        for term in doc["counts"]:
            postings = self._postings.get(term)
            if postings is not None:
                postings.pop(url, None)
                if not postings:
                    del self._postings[term]

    def index_page(self, url):
        if url not in self.pages:
            raise KeyError(url)
        if url in self._docs:
            self._remove_page(url)
        parsed = parse_html(self.pages[url])
        title_tokens = tokenize(parsed["title"])
        body_tokens = tokenize(parsed["text"])
        tokens = body_tokens + title_tokens * 2  # title terms count extra in BM25
        counts = {}
        for term in tokens:
            counts[term] = counts.get(term, 0) + 1
        self._docs[url] = {
            "title": parsed["title"],
            "text": parsed["text"],
            "title_tokens": set(title_tokens),
            "counts": counts,
            "length": len(tokens),
            "links": parsed["links"],
        }
        self._total_length += len(tokens)
        for term, tf in counts.items():
            self._postings.setdefault(term, {})[url] = tf
        return url

    def crawl(self, start_urls, max_pages=None):
        """Breadth-first crawl restricted to urls present in self.pages; returns indexed urls in visit order."""
        if isinstance(start_urls, str):
            start_urls = [start_urls]
        queue = deque(start_urls)
        seen = set()
        visited = []
        while queue:
            url = queue.popleft()
            if url in seen or url not in self.pages:
                continue
            if max_pages is not None and len(seen) >= max_pages:
                break
            seen.add(url)
            self.index_page(url)
            visited.append(url)
            for href in self._docs[url]["links"]:
                target = urljoin(url, href).split("#")[0]
                if target in self.pages and target not in seen:
                    queue.append(target)
        return visited

    def _idf(self, term):
        postings = self._postings.get(term)
        if not postings:
            return 0.0
        n = len(self._docs)
        df = len(postings)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    @staticmethod
    def rewrite_query(query):
        return " ".join(tokenize(query or ""))

    def search(self, query, top_k=5):
        """Return [(url, bm25_score, snippet)] with title boost and OR term matching."""
        terms = list(dict.fromkeys(tokenize(self.rewrite_query(query))))
        if not terms or not self._docs or top_k <= 0:
            return []
        avgdl = self._total_length / len(self._docs)
        scores = {}
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for url, tf in postings.items():
                doc = self._docs[url]
                denom = tf + self.k1 * (1.0 - self.b + self.b * doc["length"] / avgdl)
                score = idf * tf * (self.k1 + 1.0) / denom
                if term in doc["title_tokens"]:
                    score += self.title_boost * idf
                scores[url] = scores.get(url, 0.0) + score
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [(url, score, self._snippet(url, terms)) for url, score in ranked]

    def _snippet(self, url, terms, width=60):
        doc = self._docs[url]
        source = doc["text"]
        pos = -1
        matched = ""
        for pick_title in (False, True):
            if pick_title:
                source = doc["title"]
            lowered = source.lower()
            for term in terms:
                idx = lowered.find(term)
                if idx >= 0 and (pos < 0 or idx < pos):
                    pos = idx
                    matched = term
            if pos >= 0:
                break
        if pos < 0:
            return source[: width * 2].strip()
        start = max(0, pos - width)
        end = min(len(source), pos + len(matched) + width)
        snippet = source[start:end].strip()
        if start > 0:
            snippet = "..." + snippet
        if end < len(source):
            snippet = snippet + "..."
        return snippet
