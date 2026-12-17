import unittest

from router import Model, ModelRouter, NoModelAvailable


def make_router():
    models = [
        Model("cheap", {"chat"}, 4096, quality=1, input_cost_per_1k=0.1,
              output_cost_per_1k=0.2, latency_ms=100),
        Model("mid", {"chat", "tools"}, 8192, quality=3, input_cost_per_1k=1.0,
              output_cost_per_1k=2.0, latency_ms=200),
        Model("big", {"chat", "tools", "vision"}, 128000, quality=5,
              input_cost_per_1k=5.0, output_cost_per_1k=10.0, latency_ms=800),
    ]
    return ModelRouter(models)


class TestRouter(unittest.TestCase):
    def test_picks_cheapest_capable(self):
        r = make_router()
        req = {"capabilities": {"chat"}, "context_length": 1000}
        self.assertEqual(r.select(req).name, "cheap")
        req = {"capabilities": {"tools"}, "context_length": 1000}
        self.assertEqual(r.select(req).name, "mid")
        req = {"capabilities": {"vision"}}
        self.assertEqual(r.select(req).name, "big")

    def test_respects_context_and_quality_and_latency(self):
        r = make_router()
        self.assertEqual(r.select({"capabilities": {"chat"}, "context_length": 100_000}).name, "big")
        self.assertEqual(r.select({"capabilities": {"chat"}, "min_quality": 3}).name, "mid")
        self.assertEqual(r.select({"capabilities": {"chat"}, "max_latency_ms": 150}).name, "cheap")
        with self.assertRaises(NoModelAvailable):
            r.select({"capabilities": {"chat"}, "max_latency_ms": 10})
        with self.assertRaises(NoModelAvailable):
            r.select({"capabilities": {"vision"}, "context_length": 200_000})

    def test_falls_back_when_model_down(self):
        r = make_router()
        req = {"capabilities": {"chat"}, "context_length": 500}
        self.assertEqual(r.select(req).name, "cheap")
        r.set_available("cheap", False)
        self.assertEqual(r.select(req).name, "mid")
        chain = [m.name for m in r.fallback_chain(req)]
        self.assertEqual(chain, ["mid", "big"])
        r.set_available("mid", False)
        r.set_available("big", False)
        with self.assertRaises(NoModelAvailable):
            r.select(req)

    def test_fallback_chain_order(self):
        r = make_router()
        req = {"capabilities": {"tools"}}
        self.assertEqual([m.name for m in r.fallback_chain(req)], ["mid", "big"])
        picked = r.select(req, exclude=("mid",))
        self.assertEqual(picked.name, "big")

    def test_aggregates_costs(self):
        r = make_router()
        c1 = r.record_usage("cheap", 1000, 500)
        c2 = r.record_usage("cheap", 1000, 500)
        c3 = r.record_usage("big", 200, 100)
        self.assertAlmostEqual(c1, 0.2)
        self.assertAlmostEqual(c2, 0.2)
        self.assertAlmostEqual(c3, 5.0 * 0.2 + 10.0 * 0.1)
        self.assertAlmostEqual(r.total_cost, c1 + c2 + c3)
        self.assertEqual(r.total_requests, 3)
        self.assertEqual(r.usage["cheap"].input_tokens, 2000)


if __name__ == "__main__":
    unittest.main()
