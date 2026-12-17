"""Continuous batching scheduler over a deterministic toy model with preemption and metrics."""

from collections import deque
from dataclasses import dataclass, field


class FakeModel:
    """Deterministic toy model: next token depends only on prompt and tokens generated so far."""

    def __init__(self, vocab_size=97):
        if vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        self.vocab_size = vocab_size

    def next_token(self, prompt, generated):
        seed = sum(prompt) + 31 * len(generated) + (generated[-1] if generated else 0)
        return (seed * 7 + 3) % self.vocab_size

    def generate_sequence(self, prompt, count):
        generated = []
        for _ in range(count):
            generated.append(self.next_token(prompt, generated))
        return generated


@dataclass
class Request:
    request_id: object
    prompt: list
    max_tokens: int
    generated: list = field(default_factory=list)


@dataclass
class Result:
    request_id: object
    tokens: list


class BatchServer:
    """Schedules requests with a max batch size and per-step decode token budget."""

    def __init__(self, model=None, max_batch_size=8, max_tokens_per_step=16, step_time=0.01):
        if max_batch_size < 1 or max_tokens_per_step < 1:
            raise ValueError("batch size and token budget must be >= 1")
        if step_time <= 0:
            raise ValueError("step_time must be > 0")
        self.model = model or FakeModel()
        self.max_batch_size = max_batch_size
        self.max_tokens_per_step = max_tokens_per_step
        self.step_time = step_time
        self.running = []
        self.waiting = deque()
        self.results = []
        self.steps = 0
        self.total_tokens = 0
        self.preemptions = 0

    def _capacity(self):
        # Each active request decodes exactly one token per step.
        return min(self.max_batch_size, self.max_tokens_per_step)

    def add_request(self, request_id, prompt_tokens, max_tokens):
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        req = Request(request_id, list(prompt_tokens), max_tokens)
        if not self.waiting and len(self.running) < self.max_batch_size:
            self.running.append(req)
        else:
            self.waiting.append(req)
        return req

    def step(self):
        """Advance all running requests by one token; return results completed this step.

        If the running set exceeds the per-step budget, newest requests are preempted back
        to the front of the waiting queue without losing their generated prefix.
        """
        budget = self._capacity()
        while len(self.running) > budget:
            self.waiting.appendleft(self.running.pop())
            self.preemptions += 1
        while self.waiting and len(self.running) < budget:
            self.running.append(self.waiting.popleft())

        completed = []
        still_running = []
        for req in self.running:
            token = self.model.next_token(req.prompt, req.generated)
            req.generated.append(token)
            self.total_tokens += 1
            if len(req.generated) >= req.max_tokens:
                completed.append(Result(req.request_id, list(req.generated)))
            else:
                still_running.append(req)
        self.running = still_running
        self.results.extend(completed)
        self.steps += 1
        return completed

    def has_pending(self):
        return bool(self.running or self.waiting)

    def run_until_done(self, max_steps=100000):
        n = 0
        while self.has_pending():
            if n >= max_steps:
                raise RuntimeError("scheduler did not converge")
            self.step()
            n += 1
        return list(self.results)

    def metrics(self):
        elapsed = self.steps * self.step_time
        return {
            "completed": len(self.results),
            "tokens": self.total_tokens,
            "tokens_per_second": self.total_tokens / elapsed if elapsed > 0 else 0.0,
            "steps": self.steps,
            "preemptions": self.preemptions,
        }
