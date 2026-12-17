"""LLM observability: ingest events, aggregate by model and time bucket, render table and JSON."""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime


def percentile(values, pct: float) -> float:
    """Linear-interpolated percentile (pct in 0..100); 0.0 for empty input."""
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    if len(vals) == 1:
        return vals[0]
    pct = min(100.0, max(0.0, float(pct)))
    rank = (pct / 100.0) * (len(vals) - 1)
    low = int(rank)
    high = min(low + 1, len(vals) - 1)
    return vals[low] + (vals[high] - vals[low]) * (rank - low)


def _to_epoch(value) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text)
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    raise ValueError(f"unrecognized timestamp: {value!r}")


@dataclass
class Event:
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    error: bool = False
    timestamp: float = 0.0

    @classmethod
    def from_dict(cls, data: dict) -> "Event":
        if "model" not in data:
            raise ValueError("event.model is required")
        if "latency_ms" not in data:
            raise ValueError("event.latency_ms is required")
        return cls(
            model=data["model"],
            latency_ms=data["latency_ms"],
            prompt_tokens=data.get("prompt_tokens", 0),
            completion_tokens=data.get("completion_tokens", 0),
            cost=data.get("cost", 0.0),
            error=data.get("error", False),
            timestamp=data.get("timestamp", 0.0),
        )


@dataclass
class ModelStats:
    model: str
    count: int
    errors: int
    error_rate: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    anomaly: bool
    buckets: dict[int, dict] = field(default_factory=dict)


class Observability:
    """Collect LLM call events and aggregate them into a dashboard-friendly summary."""

    def __init__(self, window_seconds: int = 60, latency_threshold_ms: float = 1000.0):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.window_seconds = int(window_seconds)
        self.latency_threshold_ms = float(latency_threshold_ms)
        self.events: list[Event] = []

    def ingest(self, event) -> Event:
        if not isinstance(event, Event):
            if not isinstance(event, dict):
                raise TypeError("event must be an Event or dict")
            event = Event.from_dict(event)
        try:
            normalized = Event(
                model=str(event.model),
                latency_ms=float(event.latency_ms),
                prompt_tokens=int(event.prompt_tokens),
                completion_tokens=int(event.completion_tokens),
                cost=float(event.cost),
                error=bool(event.error),
                timestamp=_to_epoch(event.timestamp),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid event: {exc}") from exc
        if not normalized.model.strip():
            raise ValueError("event.model must be non-empty")
        if normalized.latency_ms < 0:
            raise ValueError("event.latency_ms must be non-negative")
        self.events.append(normalized)
        return normalized

    def ingest_many(self, events) -> list[Event]:
        return [self.ingest(event) for event in events]

    def aggregate(self) -> dict[str, ModelStats]:
        grouped: dict[str, list[Event]] = {}
        for event in self.events:
            grouped.setdefault(event.model, []).append(event)

        summaries: dict[str, ModelStats] = {}
        for model in sorted(grouped):
            events = grouped[model]
            latencies = [e.latency_ms for e in events]
            errors = sum(1 for e in events if e.error)
            p95 = percentile(latencies, 95)

            raw_buckets: dict[int, list[Event]] = {}
            for event in events:
                key = int(event.timestamp // self.window_seconds) * self.window_seconds
                raw_buckets.setdefault(key, []).append(event)
            buckets = {}
            for key in sorted(raw_buckets):
                bevents = raw_buckets[key]
                blat = [e.latency_ms for e in bevents]
                berrors = sum(1 for e in bevents if e.error)
                bp95 = percentile(blat, 95)
                buckets[key] = {
                    "count": len(bevents),
                    "errors": berrors,
                    "error_rate": berrors / len(bevents),
                    "prompt_tokens": sum(e.prompt_tokens for e in bevents),
                    "completion_tokens": sum(e.completion_tokens for e in bevents),
                    "total_tokens": sum(e.prompt_tokens + e.completion_tokens for e in bevents),
                    "cost": sum(e.cost for e in bevents),
                    "avg_latency_ms": sum(blat) / len(blat),
                    "p95_latency_ms": bp95,
                    "anomaly": bp95 > self.latency_threshold_ms,
                }

            summaries[model] = ModelStats(
                model=model,
                count=len(events),
                errors=errors,
                error_rate=errors / len(events),
                prompt_tokens=sum(e.prompt_tokens for e in events),
                completion_tokens=sum(e.completion_tokens for e in events),
                total_tokens=sum(e.prompt_tokens + e.completion_tokens for e in events),
                cost=sum(e.cost for e in events),
                avg_latency_ms=sum(latencies) / len(latencies),
                p50_latency_ms=percentile(latencies, 50),
                p95_latency_ms=p95,
                anomaly=p95 > self.latency_threshold_ms,
                buckets=buckets,
            )
        return summaries

    def render_table(self) -> str:
        headers = ("Model", "Reqs", "Err%", "Tokens", "Cost", "Avg ms", "P95 ms", "Anomaly")
        rows = []
        for stats in self.aggregate().values():
            rows.append(
                (
                    stats.model,
                    str(stats.count),
                    f"{stats.error_rate * 100:.1f}",
                    str(stats.total_tokens),
                    f"{stats.cost:.4f}",
                    f"{stats.avg_latency_ms:.1f}",
                    f"{stats.p95_latency_ms:.1f}",
                    "YES" if stats.anomaly else "no",
                )
            )
        widths = [
            max([len(headers[i])] + [len(row[i]) for row in rows])
            for i in range(len(headers))
        ]
        fmt_row = lambda cells: " | ".join(c.ljust(w) for c, w in zip(cells, widths))
        lines = [
            "LLM Observability Dashboard",
            fmt_row(headers),
            "-+-".join("-" * w for w in widths),
        ]
        lines.extend(fmt_row(row) for row in rows)
        if not rows:
            lines.append("(no events)")
        return "\n".join(lines)

    def to_json(self) -> str:
        payload = {
            "window_seconds": self.window_seconds,
            "latency_threshold_ms": self.latency_threshold_ms,
            "models": {model: asdict(stats) for model, stats in self.aggregate().items()},
        }
        return json.dumps(payload, indent=2, sort_keys=True)
