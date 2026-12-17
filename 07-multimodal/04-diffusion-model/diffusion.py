"""DDPM diffusion model from scratch in pure Python.

Linear beta schedule, forward q_sample, a tiny time-conditioned MLP noise
denoiser trained by SGD, and seeded reverse DDPM sampling for scalar 1D data.
"""
import math
import random

DEFAULT_TIMESTEPS = 200
DEFAULT_BETA_START = 1e-4
DEFAULT_BETA_END = 0.05


def linear_beta_schedule(timesteps=DEFAULT_TIMESTEPS, beta_start=DEFAULT_BETA_START,
                         beta_end=DEFAULT_BETA_END):
    if timesteps < 1:
        raise ValueError("timesteps must be >= 1")
    if timesteps == 1:
        return [beta_start]
    step = (beta_end - beta_start) / (timesteps - 1)
    return [beta_start + i * step for i in range(timesteps)]


def make_gaussian_data(n, mean=2.0, std=0.5, seed=0):
    rng = random.Random(seed)
    return [rng.gauss(mean, std) for _ in range(n)]


def _is_sequence(value):
    return isinstance(value, (list, tuple))


class NoiseMLP:
    """Tiny 2 -> hidden (tanh) -> 1 MLP predicting noise from (x_t, t/T)."""

    def __init__(self, hidden=16, seed=0):
        rng = random.Random(seed)
        self.w1 = [[rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)] for _ in range(hidden)]
        self.b1 = [0.0] * hidden
        self.w2 = [rng.uniform(-0.3, 0.3) for _ in range(hidden)]
        self.b2 = 0.0

    def _forward(self, x, t_norm):
        h = [
            math.tanh(w_x * x + w_t * t_norm + b)
            for (w_x, w_t), b in zip(self.w1, self.b1)
        ]
        out = self.b2 + sum(w * hv for w, hv in zip(self.w2, h))
        return out, h

    def predict(self, x, t_norm):
        return self._forward(x, t_norm)[0]

    def train_step(self, examples, lr):
        """One averaged SGD step on (x_t, t_norm, target_noise); returns batch MSE."""
        n = len(examples)
        if n == 0:
            return 0.0
        hidden = len(self.w1)
        gw1 = [[0.0, 0.0] for _ in range(hidden)]
        gb1 = [0.0] * hidden
        gw2 = [0.0] * hidden
        gb2 = 0.0
        loss = 0.0
        for x, t_norm, target in examples:
            out, h = self._forward(x, t_norm)
            err = out - target
            loss += err * err
            d_out = 2.0 * err / n
            gb2 += d_out
            for j in range(hidden):
                gw2[j] += d_out * h[j]
                d_h = d_out * self.w2[j] * (1.0 - h[j] * h[j])
                gw1[j][0] += d_h * x
                gw1[j][1] += d_h * t_norm
                gb1[j] += d_h
        for j in range(hidden):
            self.w2[j] -= lr * gw2[j]
            self.b2 -= lr * gb2
            self.b1[j] -= lr * gb1[j]
            self.w1[j][0] -= lr * gw1[j][0]
            self.w1[j][1] -= lr * gw1[j][1]
        return loss / n


class Diffusion:
    """Linear-beta DDPM for scalar 1D data."""

    def __init__(self, timesteps=DEFAULT_TIMESTEPS, beta_start=DEFAULT_BETA_START,
                 beta_end=DEFAULT_BETA_END, hidden=16, seed=0):
        self.timesteps = timesteps
        self.betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        self.alphas = [1.0 - b for b in self.betas]
        self.alpha_bars = []
        acc = 1.0
        for alpha in self.alphas:
            acc *= alpha
            self.alpha_bars.append(acc)
        self.sqrt_alpha_bars = [math.sqrt(a) for a in self.alpha_bars]
        self.sqrt_one_minus_alpha_bars = [math.sqrt(1.0 - a) for a in self.alpha_bars]
        self.rng = random.Random(seed)
        self.model = NoiseMLP(hidden, seed)

    def _t_norm(self, t):
        if self.timesteps == 1:
            return 1.0
        return t / (self.timesteps - 1)

    def q_sample(self, x0, t, noise=None):
        """Forward noising: sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise."""
        if not 0 <= t < self.timesteps:
            raise IndexError("timestep out of range")
        s_ab = self.sqrt_alpha_bars[t]
        s_1m = self.sqrt_one_minus_alpha_bars[t]
        if _is_sequence(x0):
            if noise is None:
                noise = [self.rng.gauss(0.0, 1.0) for _ in x0]
            elif len(noise) != len(x0):
                raise ValueError("noise shape mismatch")
            return [s_ab * x + s_1m * e for x, e in zip(x0, noise)]
        if noise is None:
            noise = self.rng.gauss(0.0, 1.0)
        return s_ab * x0 + s_1m * noise

    def _make_example(self, data):
        x0 = data[self.rng.randrange(len(data))]
        t = self.rng.randrange(self.timesteps)
        eps = self.rng.gauss(0.0, 1.0)
        x_t = self.sqrt_alpha_bars[t] * x0 + self.sqrt_one_minus_alpha_bars[t] * eps
        return x_t, self._t_norm(t), eps

    def _eval_loss(self, examples):
        total = 0.0
        for x, t_norm, target in examples:
            err = self.model.predict(x, t_norm) - target
            total += err * err
        return total / len(examples)

    def mse_loss(self, data, n=128, seed=None):
        rng = self.rng
        if seed is not None:
            self.rng = random.Random(seed)
        try:
            examples = [self._make_example(data) for _ in range(n)]
        finally:
            if seed is not None:
                self.rng = rng
        return self._eval_loss(examples)

    def train(self, data, steps=1200, batch_size=32, lr=0.02, eval_every=100,
              probe_size=128, seed=None):
        """Train the denoiser; returns probe MSE history recorded every eval_every steps."""
        if not data:
            raise ValueError("training data must not be empty")
        if seed is not None:
            self.rng = random.Random(seed)
        probe = [self._make_example(data) for _ in range(probe_size)]
        losses = []
        for step in range(steps + 1):
            if step % eval_every == 0:
                losses.append(self._eval_loss(probe))
            if step == steps:
                break
            batch = [self._make_example(data) for _ in range(batch_size)]
            self.model.train_step(batch, lr)
        return losses

    def p_sample(self, x, t, rng):
        """One reverse DDPM step from x_t to x_{t-1}."""
        eps = self.model.predict(x, self._t_norm(t))
        alpha_bar = self.alpha_bars[t]
        alpha = self.alphas[t]
        beta = self.betas[t]
        mean = (x - (beta / math.sqrt(1.0 - alpha_bar)) * eps) / math.sqrt(alpha)
        if t > 0:
            return mean + math.sqrt(beta) * rng.gauss(0.0, 1.0)
        return mean

    def sample(self, n=1, seed=None):
        """Generate n scalar samples by seeded reverse diffusion."""
        if n < 1:
            raise ValueError("n must be >= 1")
        rng = random.Random(seed) if seed is not None else self.rng
        samples = []
        for _ in range(n):
            x = rng.gauss(0.0, 1.0)
            for t in range(self.timesteps - 1, -1, -1):
                x = self.p_sample(x, t, rng)
            samples.append(x)
        return samples
