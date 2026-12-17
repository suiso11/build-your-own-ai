"""Teacher-student distillation into a tiny linear softmax student (stdlib only)."""

import math
import random


def softmax(logits, temperature=1.0):
    """Temperature-scaled softmax: low T sharpens, high T flattens."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not logits:
        raise ValueError("logits must be non-empty")
    scaled = [value / temperature for value in logits]
    maximum = max(scaled)
    exps = [math.exp(value - maximum) for value in scaled]
    total = sum(exps)
    return [value / total for value in exps]


def entropy(probs):
    return -sum(p * math.log(p) for p in probs if p > 0.0)


def kl_divergence(p, q, eps=1e-12):
    """KL(p || q) in nats."""
    return sum(
        p_i * math.log(p_i / max(q_i, eps))
        for p_i, q_i in zip(p, q)
        if p_i > 0.0
    )


class LinearStudent:
    """Softmax classifier whose logits are W x + b."""

    def __init__(self, in_features, num_classes, seed=0):
        rng = random.Random(seed)
        self.W = [
            [rng.gauss(0.0, 0.1) for _ in range(in_features)]
            for _ in range(num_classes)
        ]
        self.b = [0.0] * num_classes

    def logits(self, x):
        return [
            sum(w * xi for w, xi in zip(row, x)) + bias
            for row, bias in zip(self.W, self.b)
        ]

    def probabilities(self, x, temperature=1.0):
        return softmax(self.logits(x), temperature)


def train_student(teacher_logits_fn, student, data, T=1.0, epochs=100, lr=1.0):
    """Distill teacher soft targets into a linear student on KL(teacher_T || student_T).

    Uses full-batch gradient descent; the gradient of KL w.r.t. logits is
    (student_probs - teacher_probs) / T. Returns the mean KL history, starting
    with the value before any update and ending after the final epoch.
    """
    if not data:
        raise ValueError("data must be non-empty")
    if T <= 0:
        raise ValueError("temperature must be positive")
    n = len(data)
    num_classes = len(student.b)
    feature_dim = len(student.W[0])

    def evaluate():
        total = 0.0
        for x in data:
            target = softmax(teacher_logits_fn(x), T)
            total += kl_divergence(target, student.probabilities(x, T))
        return total / n

    history = [evaluate()]
    for _ in range(epochs):
        grad_W = [[0.0] * feature_dim for _ in range(num_classes)]
        grad_b = [0.0] * num_classes
        for x in data:
            target = softmax(teacher_logits_fn(x), T)
            predicted = student.probabilities(x, T)
            for i in range(num_classes):
                dlogit = (predicted[i] - target[i]) / T
                grad_b[i] += dlogit
                row = grad_W[i]
                for j in range(feature_dim):
                    row[j] += dlogit * x[j]
        step = lr / n
        student.W = [
            [w - step * g for w, g in zip(row, grow)]
            for row, grow in zip(student.W, grad_W)
        ]
        student.b = [
            b - step * g for b, g in zip(student.b, grad_b)
        ]
        history.append(evaluate())
    return history
