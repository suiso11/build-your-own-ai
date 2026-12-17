"""Pure-Python LoRA linear adapter and a small frozen-base regression trainer."""

import math
import random


def zeros(rows, cols):
    return [[0.0] * cols for _ in range(rows)]


def matvec(weight, vector):
    return [sum(w * x for w, x in zip(row, vector)) for row in weight]


def matmul(a, b):
    columns = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in columns] for row in a]


def transpose(matrix):
    return [list(column) for column in zip(*matrix)]


class LoRALinear:
    """Frozen dense layer y = W x plus a low-rank update (alpha / r) B (A x)."""

    def __init__(self, base_weight, r, alpha, seed=0):
        self.base_weight = [list(row) for row in base_weight]
        self.out_features = len(self.base_weight)
        if self.out_features == 0 or len(self.base_weight[0]) == 0:
            raise ValueError("base_weight must be non-empty")
        self.in_features = len(self.base_weight[0])
        if any(len(row) != self.in_features for row in self.base_weight):
            raise ValueError("base_weight must be rectangular")
        if r <= 0:
            raise ValueError("r must be positive")
        self.r = r
        self.alpha = alpha
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(self.in_features)
        self.A = [
            [rng.gauss(0.0, scale) for _ in range(self.in_features)]
            for _ in range(r)
        ]
        # Zero init on B makes the initial adapter output exactly zero.
        self.B = zeros(self.out_features, r)

    @property
    def scale(self):
        return self.alpha / self.r

    def base_forward(self, x):
        return matvec(self.base_weight, x)

    def delta_forward(self, x):
        hidden = matvec(self.A, x)
        return [self.scale * value for value in matvec(self.B, hidden)]

    def forward(self, x):
        base = self.base_forward(x)
        delta = self.delta_forward(x)
        return [b + d for b, d in zip(base, delta)]

    def merged_weight(self):
        delta = matmul(self.B, self.A)
        return [
            [w + self.scale * d for w, d in zip(w_row, d_row)]
            for w_row, d_row in zip(self.base_weight, delta)
        ]

    def param_count(self):
        return self.r * self.in_features + self.out_features * self.r


def _mse(layer, features, targets):
    total = 0.0
    for x, target in zip(features, targets):
        prediction = layer.forward(x)
        total += sum((p - t) ** 2 for p, t in zip(prediction, target)) / len(target)
    return total / len(features)


def train_linear_regression(X, y, r=2, alpha=2.0, epochs=200, lr=0.05, seed=0):
    """Fit only the LoRA A and B matrices by full-batch gradient descent on MSE.

    X is a list of feature vectors; y is a list of scalars or target vectors.
    Returns (layer, history) with the mean squared error recorded per epoch.
    """
    if not X or len(X) != len(y):
        raise ValueError("X and y must be non-empty and the same length")
    targets = [
        [float(v)] if isinstance(v, (int, float)) else [float(u) for u in v]
        for v in y
    ]
    out_features = len(targets[0])
    in_features = len(X[0])
    rng = random.Random(seed)
    base_weight = [
        [rng.gauss(0.0, 0.5) for _ in range(in_features)]
        for _ in range(out_features)
    ]
    layer = LoRALinear(base_weight, r, alpha, seed=seed + 1)

    history = []
    n = len(X)
    for _ in range(epochs):
        history.append(_mse(layer, X, targets))
        grad_B = zeros(out_features, r)
        grad_A = zeros(r, in_features)
        B_transposed = transpose(layer.B)
        for x, target in zip(X, targets):
            base = layer.base_forward(x)
            hidden = matvec(layer.A, x)
            out = [b + layer.scale * h for b, h in zip(base, matvec(layer.B, hidden))]
            err = [(p - t) / out_features for p, t in zip(out, target)]
            d_hidden_out = [layer.scale * e for e in err]
            for i in range(out_features):
                row = grad_B[i]
                for j in range(r):
                    row[j] += d_hidden_out[i] * hidden[j]
            d_hidden = matvec(B_transposed, d_hidden_out)
            for i in range(r):
                row = grad_A[i]
                for j in range(in_features):
                    row[j] += d_hidden[i] * x[j]
        step = lr / n
        layer.A = [
            [a - step * g for a, g in zip(row, grow)]
            for row, grow in zip(layer.A, grad_A)
        ]
        layer.B = [
            [b - step * g for b, g in zip(row, grow)]
            for row, grow in zip(layer.B, grad_B)
        ]
    history.append(_mse(layer, X, targets))
    return layer, history
