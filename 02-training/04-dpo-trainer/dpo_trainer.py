"""Direct Preference Optimization loss and a tiny tabular-logit trainer."""

import math


def _softplus(x):
    if x > 0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _log_softmax(logits):
    m = max(logits)
    lse = m + math.log(sum(math.exp(z - m) for z in logits))
    return [z - lse for z in logits]


def dpo_loss(policy_logps, ref_logps, chosen, rejected, beta=0.1):
    """Loss: -log sigmoid(beta * ((pi_c - pi_r) - (ref_c - ref_r)))."""
    margin = beta * (
        (policy_logps[chosen] - policy_logps[rejected])
        - (ref_logps[chosen] - ref_logps[rejected])
    )
    return _softplus(-margin)


class DPOTrainer:
    """Updates per-prompt response logits on (prompt, chosen, rejected) pairs."""

    def __init__(self, logits, beta=0.1, lr=0.1):
        self.policy_logits = [list(row) for row in logits]
        self.reference_logits = [list(row) for row in self.policy_logits]
        self.beta = float(beta)
        self.lr = float(lr)

    def log_probs(self, prompt):
        return _log_softmax(self.policy_logits[prompt])

    def loss(self, pairs):
        if not pairs:
            raise ValueError("pairs must be non-empty")
        total = 0.0
        for prompt, chosen, rejected in pairs:
            ref = _log_softmax(self.reference_logits[prompt])
            total += dpo_loss(self.log_probs(prompt), ref, chosen, rejected, self.beta)
        return total / len(pairs)

    def train(self, pairs, epochs=100, lr=None):
        step_size = self.lr if lr is None else float(lr)
        losses = []
        for _ in range(epochs):
            losses.append(self.loss(pairs))
            for prompt, chosen, rejected in pairs:
                pol = self.log_probs(prompt)
                ref = _log_softmax(self.reference_logits[prompt])
                margin = self.beta * (
                    (pol[chosen] - pol[rejected]) - (ref[chosen] - ref[rejected])
                )
                step = step_size * self.beta * _sigmoid(-margin)
                self.policy_logits[prompt][chosen] += step
                self.policy_logits[prompt][rejected] -= step
        losses.append(self.loss(pairs))
        return losses
