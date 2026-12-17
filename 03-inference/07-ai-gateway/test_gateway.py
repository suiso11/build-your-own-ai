import unittest

from gateway import AllProvidersFailed, Gateway, GatewayResponse, Provider, RateLimitExceeded


class FakeClock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def ok_provider(name, delay=0.0, in_tok=100, out_tok=50):
    clock_ref = {"clock": None}

    def call(request):
        if clock_ref["clock"] is not None and delay:
            clock_ref["clock"].advance(delay)
        return {"output": f"from-{name}", "input_tokens": in_tok, "output_tokens": out_tok}

    return Provider(name, call, input_cost_per_1k=1.0, output_cost_per_1k=2.0), clock_ref


def failing_provider(name):
    def call(request):
        raise RuntimeError(f"{name} down")
    return Provider(name, call)


class TestGateway(unittest.TestCase):
    def test_rate_limit_rejects_with_retry_after(self):
        clock = FakeClock()
        gw = Gateway([Provider("p", lambda r: {"output": "ok"})], capacity=2, refill_rate=1.0, clock=clock)
        gw.handle({}, client="a")
        gw.handle({}, client="a")
        with self.assertRaises(RateLimitExceeded) as ctx:
            gw.handle({}, client="a")
        self.assertAlmostEqual(ctx.exception.retry_after, 1.0)
        self.assertEqual(gw.stats.rejected, 1)
        # other clients have independent buckets
        gw.handle({}, client="b")
        clock.advance(1.0)
        self.assertIsInstance(gw.handle({}, client="a"), GatewayResponse)

    def test_fallback_on_provider_failure(self):
        clock = FakeClock()
        p2, ref = ok_provider("backup", delay=0.05)
        ref["clock"] = clock
        gw = Gateway([failing_provider("primary"), p2], clock=clock)
        res = gw.handle({"prompt": "hi"}, client="c")
        self.assertEqual(res.provider, "backup")
        self.assertEqual(res.output, "from-backup")
        self.assertEqual(len(res.attempts), 2)
        self.assertFalse(res.attempts[0]["ok"])
        self.assertIn("primary down", res.attempts[0]["error"])
        self.assertTrue(res.attempts[1]["ok"])
        self.assertAlmostEqual(res.latency_ms, 50.0)
        self.assertEqual(len(gw.stats.attempts), 2)

    def test_total_cost_and_latency_tracked(self):
        clock = FakeClock()
        p1, ref = ok_provider("p1", delay=0.1)
        ref["clock"] = clock
        gw = Gateway([p1], clock=clock)
        r1 = gw.handle({}, client="x")
        r2 = gw.handle({}, client="x")
        expected = (100 / 1000) * 1.0 + (50 / 1000) * 2.0
        self.assertAlmostEqual(r1.cost, expected)
        self.assertAlmostEqual(r1.cost, r2.cost)
        self.assertAlmostEqual(gw.total_cost, 2 * expected)
        self.assertAlmostEqual(gw.total_latency_ms, 200.0)
        self.assertEqual(gw.stats.requests, 2)
        self.assertEqual(gw.stats.input_tokens, 200)
        self.assertEqual(gw.stats.output_tokens, 100)

    def test_all_providers_fail(self):
        gw = Gateway([failing_provider("a"), failing_provider("b")], capacity=5)
        with self.assertRaises(AllProvidersFailed) as ctx:
            gw.handle({}, client="z")
        attempts = ctx.exception.attempts
        self.assertEqual([a["provider"] for a in attempts], ["a", "b"])
        self.assertTrue(all(not a["ok"] for a in attempts))
        self.assertEqual(len(gw.stats.attempts), 2)
        self.assertEqual(gw.stats.requests, 1)


if __name__ == "__main__":
    unittest.main()
