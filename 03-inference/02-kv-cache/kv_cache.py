"""KV cache for causal attention: per-layer append and incremental softmax attention."""

import math


def softmax(scores):
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def attention(query, keys, values):
    """Scaled dot-product attention of one query vector over parallel key/value vectors."""
    if len(keys) != len(values):
        raise ValueError("keys and values must have the same length")
    if not keys:
        raise ValueError("cannot attend over an empty cache")
    d = len(query)
    if d == 0:
        raise ValueError("query must be non-empty")
    scores = [sum(q * k for q, k in zip(query, key)) / math.sqrt(d) for key in keys]
    weights = softmax(scores)
    width = len(values[0])
    return [sum(w * v[j] for w, v in zip(weights, values)) for j in range(width)]


class KVCache:
    """Stores K/V vectors per layer; each append is one decoded token."""

    def __init__(self, num_layers):
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.num_layers = num_layers
        self.keys = [[] for _ in range(num_layers)]
        self.values = [[] for _ in range(num_layers)]

    def _check_layer(self, layer):
        if not 0 <= layer < self.num_layers:
            raise IndexError("layer out of range")

    def append(self, layer, key, value):
        self._check_layer(layer)
        key = list(key)
        value = list(value)
        if not key or not value:
            raise ValueError("key and value must be non-empty")
        self.keys[layer].append(key)
        self.values[layer].append(value)
        return self.length(layer)

    def length(self, layer=0):
        self._check_layer(layer)
        return len(self.keys[layer])

    def attention(self, layer, query):
        """Attend from query over all K/V cached so far for the layer."""
        self._check_layer(layer)
        return attention(query, self.keys[layer], self.values[layer])

    def clear(self, layer=None):
        if layer is None:
            for i in range(self.num_layers):
                self.keys[i].clear()
                self.values[i].clear()
            return
        self._check_layer(layer)
        self.keys[layer].clear()
        self.values[layer].clear()

    def __len__(self):
        return self.length(0)
