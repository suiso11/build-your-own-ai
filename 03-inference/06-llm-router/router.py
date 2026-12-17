"""LLM router: pick the cheapest capable model, respect limits, track usage and cost."""

from dataclasses import dataclass, field


class NoModelAvailable(Exception):
    pass


@dataclass
class Model:
    name: str
    capabilities: set = field(default_factory=set)
    max_context: int = 4096
    quality: int = 1
    input_cost_per_1k: float = 0.0
    output_cost_per_1k: float = 0.0
    latency_ms: float = 0.0
    available: bool = True


@dataclass
class ModelUsage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0


class ModelRouter:
    def __init__(self, models):
        self.models = {m.name: m for m in models}
        self.usage = {}
        self.attempts = []

    def set_available(self, name, available):
        if name not in self.models:
            raise KeyError(name)
        self.models[name].available = available

    def eligible(self, request, exclude=()):
        req_caps = set(request.get("capabilities", ()))
        need_context = request.get("context_length", 0)
        min_quality = request.get("min_quality", 0)
        max_latency = request.get("max_latency_ms")
        out = []
        for m in self.models.values():
            if not m.available or m.name in exclude:
                continue
            if not req_caps.issubset(m.capabilities):
                continue
            if m.max_context < need_context:
                continue
            if m.quality < min_quality:
                continue
            if max_latency is not None and m.latency_ms > max_latency:
                continue
            out.append(m)
        return out

    def select(self, request, exclude=()):
        """Cheapest eligible model (ties: lower latency, higher quality, name)."""
        candidates = self.eligible(request, exclude)
        if not candidates:
            self.attempts.append({"exclude": tuple(exclude), "ok": False})
            raise NoModelAvailable("no model satisfies request")
        best = min(candidates,
                   key=lambda m: (m.input_cost_per_1k + m.output_cost_per_1k,
                                  m.latency_ms, -m.quality, m.name))
        self.attempts.append({"model": best.name, "exclude": tuple(exclude), "ok": True})
        return best

    def fallback_chain(self, request):
        """All eligible models in preference order; select() with exclusions walks it."""
        candidates = self.eligible(request)
        return sorted(candidates,
                      key=lambda m: (m.input_cost_per_1k + m.output_cost_per_1k,
                                     m.latency_ms, -m.quality, m.name))

    def record_usage(self, name, input_tokens, output_tokens):
        m = self.models.get(name)
        if m is None:
            raise KeyError(name)
        cost = (input_tokens / 1000.0) * m.input_cost_per_1k + \
               (output_tokens / 1000.0) * m.output_cost_per_1k
        u = self.usage.setdefault(name, ModelUsage())
        u.requests += 1
        u.input_tokens += input_tokens
        u.output_tokens += output_tokens
        u.cost += cost
        return cost

    @property
    def total_cost(self):
        return sum(u.cost for u in self.usage.values())

    @property
    def total_requests(self):
        return sum(u.requests for u in self.usage.values())
