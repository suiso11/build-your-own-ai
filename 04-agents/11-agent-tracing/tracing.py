"""Minimal agent tracing: spans, nested context managers, and JSON export."""
import json
import time


class Span:
    def __init__(self, trace_id, span_id, parent_id, name, start, clock, attributes=None):
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_id = parent_id
        self.name = name
        self.start = start
        self.end = None
        self.attributes = dict(attributes or {})
        self.status = "unset"
        self.events = []
        self._clock = clock
        self._tracer = None

    @property
    def duration(self):
        return None if self.end is None else self.end - self.start

    def add_event(self, name, attributes=None, timestamp=None):
        self.events.append({
            "name": name,
            "timestamp": self._clock() if timestamp is None else timestamp,
            "attributes": dict(attributes or {}),
        })

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None:
            self._tracer.add_event(
                self,
                "exception",
                {"type": exc_type.__name__, "message": str(exc)},
            )
            self._tracer.end(self, "error")
        else:
            self._tracer.end(self)
        return False

    def to_dict(self):
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "attributes": dict(self.attributes),
            "status": self.status,
            "events": [dict(event) for event in self.events],
        }


class Tracer:
    """In-memory span collector with injectable clock for deterministic tests."""

    def __init__(self, clock=None):
        self._clock = clock or time.time
        self._span_counter = 0
        self._trace_counter = 0
        self._stacks = {}
        self.spans = []

    def start_span(self, name, attributes=None, trace_id=None, parent_id=None):
        if trace_id is None:
            active = [tid for tid, spans in self._stacks.items() if spans]
            if active:
                trace_id = active[-1]
            else:
                self._trace_counter += 1
                trace_id = f"trace-{self._trace_counter}"
        stack = self._stacks.setdefault(trace_id, [])
        if parent_id is None and stack:
            parent_id = stack[-1].span_id
        self._span_counter += 1
        span = Span(
            trace_id,
            f"span-{self._span_counter}",
            parent_id,
            name,
            self._clock(),
            self._clock,
            attributes,
        )
        span._tracer = self
        self.spans.append(span)
        stack.append(span)
        return span

    def end(self, span, status=None):
        if span.end is None:
            span.end = self._clock()
        if status is not None:
            span.status = status
        elif span.status == "unset":
            span.status = "ok"
        stack = self._stacks.get(span.trace_id)
        if stack and span in stack:
            stack.remove(span)
        return span

    def add_event(self, span, name, attributes=None, timestamp=None):
        span.add_event(name, attributes, timestamp)
        return span

    def query(self, trace_id=None, name=None, status=None):
        result = []
        for span in self.spans:
            if trace_id is not None and span.trace_id != trace_id:
                continue
            if name is not None and span.name != name:
                continue
            if status is not None and span.status != status:
                continue
            result.append(span)
        return result

    def traces(self):
        seen = []
        for span in self.spans:
            if span.trace_id not in seen:
                seen.append(span.trace_id)
        return seen

    def export(self, trace_id=None):
        return {
            "trace_id": trace_id,
            "spans": [span.to_dict() for span in self.query(trace_id=trace_id)],
        }

    def export_json(self, trace_id=None, indent=2):
        return json.dumps(self.export(trace_id=trace_id), indent=indent)
