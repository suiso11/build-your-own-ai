import json
import unittest

from tracing import Tracer


class FakeClock:
    def __init__(self, start=100.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TracingTest(unittest.TestCase):
    def test_nesting_parent_ids_and_trace_isolation(self):
        tracer = Tracer()
        with tracer.start_span("root") as root:
            with tracer.start_span("child") as child:
                with tracer.start_span("grandchild") as grandchild:
                    pass
            with tracer.start_span("sibling") as sibling:
                pass
        with tracer.start_span("other") as other:
            pass

        self.assertIsNone(root.parent_id)
        self.assertEqual(child.parent_id, root.span_id)
        self.assertEqual(grandchild.parent_id, child.span_id)
        self.assertEqual(sibling.parent_id, root.span_id)
        self.assertEqual(
            {root.trace_id, child.trace_id, grandchild.trace_id, sibling.trace_id},
            {root.trace_id},
        )
        self.assertNotEqual(other.trace_id, root.trace_id)
        self.assertEqual(len(tracer.query(trace_id=root.trace_id)), 4)
        self.assertEqual(len(tracer.query(trace_id=root.trace_id, name="child")), 1)
        self.assertEqual(len(tracer.query(trace_id=other.trace_id)), 1)
        self.assertEqual(tracer.traces(), [root.trace_id, other.trace_id])

    def test_durations_use_injected_clock(self):
        clock = FakeClock()
        tracer = Tracer(clock=clock)
        with tracer.start_span("work") as span:
            clock.advance(1.5)
            with tracer.start_span("step") as step:
                clock.advance(2.25)
            clock.advance(0.25)
        self.assertEqual(span.start, 100.0)
        self.assertEqual(span.end, 104.0)
        self.assertEqual(span.duration, 4.0)
        self.assertEqual(step.duration, 2.25)
        self.assertEqual(span.status, "ok")
        self.assertEqual(step.status, "ok")

    def test_exception_marks_error_status_and_event(self):
        tracer = Tracer()
        with self.assertRaises(RuntimeError):
            with tracer.start_span("risky") as span:
                raise RuntimeError("boom")
        self.assertEqual(span.status, "error")
        self.assertEqual(span.events[0]["name"], "exception")
        self.assertEqual(span.events[0]["attributes"]["type"], "RuntimeError")
        self.assertEqual([s.span_id for s in tracer.query(status="error")], [span.span_id])

    def test_manual_end(self):
        clock = FakeClock()
        tracer = Tracer(clock=clock)
        span = tracer.start_span("manual")
        clock.advance(5)
        tracer.end(span)
        self.assertEqual(span.status, "ok")
        self.assertEqual(span.duration, 5)

    def test_export_json_is_serializable_and_queryable(self):
        clock = FakeClock()
        tracer = Tracer(clock=clock)
        with tracer.start_span("root", attributes={"agent": "demo"}) as root:
            root.add_event("note", {"k": "v"})
            clock.advance(1)
            with tracer.start_span("tool", attributes={"tool": "search"}) as child:
                clock.advance(2)
        payload = json.loads(tracer.export_json(trace_id=root.trace_id))
        self.assertEqual(payload["trace_id"], root.trace_id)
        self.assertEqual(len(payload["spans"]), 2)
        exported = {span["span_id"]: span for span in payload["spans"]}
        self.assertEqual(exported[root.span_id]["duration"], 3)
        self.assertEqual(exported[child.span_id]["parent_id"], root.span_id)
        self.assertEqual(exported[child.span_id]["attributes"], {"tool": "search"})
        self.assertEqual(exported[root.span_id]["events"][0]["name"], "note")
        self.assertEqual(exported[root.span_id]["status"], "ok")
        self.assertEqual(json.loads(tracer.export_json())["trace_id"], None)


if __name__ == "__main__":
    unittest.main()
