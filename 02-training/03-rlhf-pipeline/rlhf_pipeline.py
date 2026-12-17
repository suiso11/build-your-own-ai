"""Minimal tabular RLHF: softmax policy, REINFORCE with KL penalty to a frozen reference."""

import math
import random


def softmax(logits):
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


def kl_divergence(p, q):
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0.0)


class TabularPolicy:
    """Softmax policy with one logit row per state."""

    def __init__(self, num_states, num_actions, seed=0, init_scale=0.1):
        if num_states <= 0 or num_actions <= 0:
            raise ValueError("num_states and num_actions must be positive")
        rng = random.Random(seed)
        self.logits = [
            [rng.gauss(0.0, init_scale) for _ in range(num_actions)]
            for _ in range(num_states)
        ]

    @property
    def num_states(self):
        return len(self.logits)

    @property
    def num_actions(self):
        return len(self.logits[0])

    def copy(self):
        clone = object.__new__(TabularPolicy)
        clone.logits = [row[:] for row in self.logits]
        return clone

    def probabilities(self, state):
        return softmax(self.logits[state])

    def sample(self, state, rng):
        probs = self.probabilities(state)
        r = rng.random()
        cumulative = 0.0
        for action, p in enumerate(probs):
            cumulative += p
            if r < cumulative:
                return action
        return len(probs) - 1


class RLHFTrainer:
    """Contextual-bandit RLHF with reward_fn(state, action) and a frozen reference policy."""

    def __init__(self, policy, reward_fn, beta=0.01, lr=0.1, seed=0):
        self.policy = policy
        self.reference = policy.copy()
        self.reward_fn = reward_fn
        self.beta = float(beta)
        self.lr = float(lr)
        self.rng = random.Random(seed)

    def expected_reward(self):
        total = 0.0
        for s in range(self.policy.num_states):
            probs = self.policy.probabilities(s)
            total += sum(p * self.reward_fn(s, a) for a, p in enumerate(probs))
        return total / self.policy.num_states

    def mean_kl(self):
        total = 0.0
        for s in range(self.policy.num_states):
            total += kl_divergence(
                self.policy.probabilities(s), self.reference.probabilities(s)
            )
        return total / self.policy.num_states

    def train(self, episodes=200, steps_per_episode=4):
        n_actions = self.policy.num_actions
        n_states = self.policy.num_states
        history = []
        for _ in range(episodes):
            grads = [[0.0] * n_actions for _ in range(n_states)]
            reward_sum = 0.0
            kl_sum = 0.0
            for _ in range(steps_per_episode):
                state = self.rng.randrange(n_states)
                probs = self.policy.probabilities(state)
                ref_probs = self.reference.probabilities(state)
                action = self.policy.sample(state, self.rng)
                reward = self.reward_fn(state, action)
                kl = kl_divergence(probs, ref_probs)
                for j in range(n_actions):
                    reward_grad = reward * ((1.0 if j == action else 0.0) - probs[j])
                    log_ratio = (
                        math.log(probs[j] / ref_probs[j]) if probs[j] > 0.0 else 0.0
                    )
                    kl_grad = probs[j] * (log_ratio - kl)
                    grads[state][j] += reward_grad - self.beta * kl_grad
                reward_sum += reward
                kl_sum += kl
            for s in range(n_states):
                for j in range(n_actions):
                    self.policy.logits[s][j] += self.lr * grads[s][j]
            history.append(
                {
                    "reward": reward_sum / steps_per_episode,
                    "kl": kl_sum / steps_per_episode,
                }
            )
        return history
