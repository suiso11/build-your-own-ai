"""Pure-Python vector database with cosine/L2 search, metadata filters, JSON persistence and optional IVF index."""
import json
import math
import operator

METRICS = ("cosine", "l2")
_OPS = {
    "$eq": operator.eq,
    "$ne": operator.ne,
    "$gt": operator.gt,
    "$gte": operator.ge,
    "$lt": operator.lt,
    "$lte": operator.le,
}


def cosine_distance(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return 1.0 - dot / (na * nb)


def l2_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def distance(a, b, metric="cosine"):
    if metric == "cosine":
        return cosine_distance(a, b)
    if metric == "l2":
        return l2_distance(a, b)
    raise ValueError(f"unknown metric: {metric}")


def _check_metric(metric):
    if metric not in METRICS:
        raise ValueError(f"unknown metric: {metric}")


def _check_vector(vector):
    if not isinstance(vector, (list, tuple)) or not vector:
        raise ValueError("vector must be a non-empty sequence of numbers")
    return [float(x) for x in vector]


def _match(metadata, spec):
    for key, cond in spec.items():
        if key not in metadata:
            return False
        value = metadata[key]
        if isinstance(cond, dict):
            for op, target in cond.items():
                if op not in _OPS:
                    raise ValueError(f"unknown filter operator: {op}")
                if not _OPS[op](value, target):
                    return False
        elif value != cond:
            return False
    return True


class IVFIndex:
    """Partition ids into nlist clusters (deterministic k-means) and probe the nearest clusters."""

    def __init__(self, nlist=4, metric="cosine"):
        _check_metric(metric)
        if nlist < 1:
            raise ValueError("nlist must be >= 1")
        self.nlist = nlist
        self.metric = metric
        self.centroids = []
        self.lists = []

    def build(self, items):
        if not items:
            raise ValueError("cannot build index on empty database")
        n = len(items)
        nlist = min(self.nlist, n)
        centroids = [list(items[i * n // nlist][1]) for i in range(nlist)]
        dim = len(centroids[0])
        members = [[] for _ in range(nlist)]
        for _ in range(4):
            members = [[] for _ in range(nlist)]
            for idx, (_, vec) in enumerate(items):
                best = min(range(nlist), key=lambda c: distance(vec, centroids[c], self.metric))
                members[best].append(idx)
            for c, idxs in enumerate(members):
                if idxs:
                    centroids[c] = [
                        sum(items[m][1][d] for m in idxs) / len(idxs) for d in range(dim)
                    ]
        self.nlist = nlist
        self.centroids = centroids
        self.lists = [[items[i][0] for i in idxs] for idxs in members]

    def candidates(self, vector, nprobe=1, metric=None):
        if nprobe < 1:
            raise ValueError("nprobe must be >= 1")
        metric = metric or self.metric
        order = sorted(
            range(len(self.centroids)),
            key=lambda c: distance(vector, self.centroids[c], metric),
        )
        out = []
        for c in order[: min(nprobe, len(order))]:
            out.extend(self.lists[c])
        return out


class VectorDB:
    def __init__(self, metric="cosine"):
        _check_metric(metric)
        self.metric = metric
        self._records = {}  # id -> (vector, metadata)
        self._dim = None
        self._ivf = None

    def __len__(self):
        return len(self._records)

    def __contains__(self, ident):
        return ident in self._records

    def add(self, ident, vector, metadata=None):
        vec = _check_vector(vector)
        if self._dim is not None and len(vec) != self._dim:
            raise ValueError(f"expected vector of dimension {self._dim}, got {len(vec)}")
        if self._dim is None:
            self._dim = len(vec)
        self._records[ident] = (vec, dict(metadata or {}))
        self._ivf = None

    def update(self, ident, vector=None, metadata=None):
        if ident not in self._records:
            raise KeyError(ident)
        old_vec, old_meta = self._records[ident]
        if vector is not None:
            vec = _check_vector(vector)
            if len(vec) != len(old_vec):
                raise ValueError(f"expected vector of dimension {len(old_vec)}, got {len(vec)}")
        else:
            vec = old_vec
        meta = dict(metadata) if metadata is not None else dict(old_meta)
        self._records[ident] = (vec, meta)
        self._ivf = None

    def delete(self, ident):
        if ident not in self._records:
            return False
        del self._records[ident]
        self._ivf = None
        if not self._records:
            self._dim = None
        return True

    def build_index(self, nlist=4):
        if not self._records:
            raise ValueError("cannot build index on empty database")
        index = IVFIndex(nlist=nlist, metric=self.metric)
        index.build([(ident, vec) for ident, (vec, _) in self._records.items()])
        self._ivf = index
        return index

    def search(self, vector, top_k=5, filter=None, metric=None, use_ivf=False, nprobe=1):
        metric = metric or self.metric
        _check_metric(metric)
        if top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not self._records or top_k == 0:
            return []
        query = _check_vector(vector)
        if len(query) != self._dim:
            raise ValueError(f"expected vector of dimension {self._dim}, got {len(query)}")
        if use_ivf:
            if self._ivf is None:
                self.build_index()
            pool = [(ident, self._records[ident]) for ident in self._ivf.candidates(query, nprobe, metric)]
        else:
            pool = list(self._records.items())
        hits = []
        for ident, (vec, meta) in pool:
            if filter and not _match(meta, filter):
                continue
            hits.append((distance(query, vec, metric), ident, dict(meta)))
        hits.sort(key=lambda hit: hit[0])
        return [(ident, dist, meta) for dist, ident, meta in hits[:top_k]]

    def save(self, path):
        data = {
            "metric": self.metric,
            "records": [
                {"id": ident, "vector": vec, "metadata": meta}
                for ident, (vec, meta) in self._records.items()
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path, metric=None):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        db = cls(metric=metric or data.get("metric", "cosine"))
        for rec in data["records"]:
            db.add(rec["id"], rec["vector"], rec.get("metadata"))
        return db
