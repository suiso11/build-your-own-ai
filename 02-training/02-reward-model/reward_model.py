"""Linear pairwise reward model trained with Bradley-Terry logistic loss."""

import math


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


class RewardModel:
    """Scores items as w . features(item); trained on (chosen, rejected) pairs."""

    def __init__(self, dim, features=None):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.features = features
        self.weights = [0.0] * dim

    def encode(self, item):
        raw = self.features(item) if self.features is not None else item
        vec = [float(v) for v in raw]
        if len(vec) != self.dim:
            raise ValueError(f"expected {self.dim} features, got {len(vec)}")
        return vec

    def score(self, item):
        return float(sum(w * x for w, x in zip(self.weights, self.encode(item))))

    def train(self, pairs, epochs=100, lr=0.1):
        if not pairs:
            raise ValueError("pairs must be non-empty")
        diffs = []
        for chosen, rejected in pairs:
            c, r = self.encode(chosen), self.encode(rejected)
            diffs.append([a - b for a, b in zip(c, r)])

        def loss():
            total = 0.0
            for diff in diffs:
                margin = sum(w * d for w, d in zip(self.weights, diff))
                total += max(-margin, 0.0) + math.log1p(math.exp(-abs(margin)))
            return total / len(diffs)

        losses = []
        for _ in range(epochs):
            losses.append(loss())
            grad = [0.0] * self.dim
            for diff in diffs:
                margin = sum(w * d for w, d in zip(self.weights, diff))
                scale = _sigmoid(-margin) / len(diffs)
                for i in range(self.dim):
                    grad[i] += scale * diff[i]
            self.weights = [w + lr * g for w, g in zip(self.weights, grad)]
        losses.append(loss())
        return losses

    def preference_accuracy(self, pairs):
        if not pairs:
            raise ValueError("pairs must be non-empty")
        correct = sum(
            1 for chosen, rejected in pairs if self.score(chosen) > self.score(rejected)
        )
        return correct / len(pairs)
