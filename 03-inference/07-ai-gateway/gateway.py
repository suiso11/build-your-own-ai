"""AI gateway core: per-client token-bucket rate limit, provider fallback, cost tracking."""

import time
from dataclasses import dataclass, field


class RateLimitExceeded(Exception):
    def __init__(self, retry_after):
        super().__init__(f"rate limited; retry after {retry_after:.3f}s")
        self.retry_after = retry_after


class AllProvidersFailed(Exception):
    def __init__(self, attempts):
        super().__init__(f"all providers failed: {len(attempts)} attempt(s)")
        self.attempts = attempts


@dataclass
class TokenBucket:
    capacity: float
    refill_rate: float
    clock: object = field(default=time.monotonic)

    def __post_init__(self):
        self.tokens = float(self.capacity)
        self.last = self.clock()

    def take(self):
        """Consume one token if available; return 0.0 on success else retry_after seconds."""
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.refill_rate)
        self.last = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return 0.0
        if self.refill_rate <= 0:
            return float("inf")
        return (1.0 - self.tokens) / self.refill_rate


@dataclass
class Provider:
    name: str
    call: object  # callable(request) -> {"output": ..., "input_tokens": int, "output_tokens": int}
    input_cost_per_1k: float = 0.0
    output_cost_per_1k: float = 0.0


@dataclass
class GatewayResponse:
    provider: str
    output: object
    input_tokens: int
    output_tokens: int
    cost: float
    latency_ms: float
    attempts: list


@dataclass
class GatewayStats:
    requests: int = 0
    rejected: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost: float = 0.0
    total_latency_ms: float = 0.0
    attempts: list = field(default_factory=list)


class Gateway:
    def __init__(self, providers, capacity=10, refill_rate=1.0, clock=None):
        if not providers:
            raise ValueError("at least one provider required")
        self.providers = list(providers)
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.clock = clock or time.monotonic
        self.buckets = {}
        self.stats = GatewayStats()

    def check_rate_limit(self, client):
        bucket = self.buckets.get(client)
        if bucket is None:
            bucket = self.buckets[client] = TokenBucket(self.capacity, self.refill_rate, self.clock)
        retry_after = bucket.take()
        if retry_after > 0:
            self.stats.rejected += 1
            raise RateLimitExceeded(retry_after)
        return bucket

    def handle(self, request, client="default"):
        self.check_rate_limit(client)
        self.stats.requests += 1
        attempts = []
        for provider in self.providers:
            started = self.clock()
            try:
                result = provider.call(request)
            except Exception as exc:  # provider failures must fall through to the next provider
                failed_ms = (self.clock() - started) * 1000.0
                attempt = {"provider": provider.name, "ok": False, "error": str(exc),
                           "latency_ms": failed_ms}
                attempts.append(attempt)
                self.stats.attempts.append(attempt)
                continue
            latency_ms = (self.clock() - started) * 1000.0
            output = result.get("output", result) if isinstance(result, dict) else result
            in_tok = int(result.get("input_tokens", 0)) if isinstance(result, dict) else 0
            out_tok = int(result.get("output_tokens", 0)) if isinstance(result, dict) else 0
            cost = (in_tok / 1000.0) * provider.input_cost_per_1k + \
                   (out_tok / 1000.0) * provider.output_cost_per_1k
            attempt = {"provider": provider.name, "ok": True, "error": None, "latency_ms": latency_ms}
            attempts.append(attempt)
            self.stats.attempts.append(attempt)
            self.stats.input_tokens += in_tok
            self.stats.output_tokens += out_tok
            self.stats.total_cost += cost
            self.stats.total_latency_ms += latency_ms
            return GatewayResponse(provider.name, output, in_tok, out_tok, cost, latency_ms, attempts)
        raise AllProvidersFailed(attempts)

    @property
    def total_cost(self):
        return self.stats.total_cost

    @property
    def total_latency_ms(self):
        return self.stats.total_latency_ms
