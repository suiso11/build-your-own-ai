import json
import unittest

from observability import Event, Observability, percentile


class TestObservability(unittest.TestCase):
    def setUp(self):
        self.obs = Observability(window_seconds=60, latency_threshold_ms=1000.0)
        self.obs.ingest_many(
            [
                {"model": "gpt-a", "latency_ms": 100, "prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001, "timestamp": 0},
                Event(model="gpt-a", latency_ms=300, prompt_tokens=20, completion_tokens=10, cost=0.002, timestamp=10),
                {"model": "gpt-a", "latency_ms": 5000, "prompt_tokens": 30, "completion_tokens": 15, "cost": 0.003, "timestamp": 70},
                {"model": "gpt-b", "latency_ms": 50, "prompt_tokens": 5, "completion_tokens": 5, "cost": 0.0005, "error": True, "timestamp": 5},
            ]
        )

    def test_percentile(self):
        self.assertEqual(percentile([10, 20, 30, 40], 50), 25.0)
        self.assertEqual(percentile([10, 20, 30, 40], 0), 10.0)
        self.assertEqual(percentile([10, 20, 30, 40], 100), 40.0)
        self.assertEqual(percentile([5], 95), 5.0)
        self.assertEqual(percentile([], 50), 0.0)

    def test_aggregation_sums_and_counts(self):
        stats = self.obs.aggregate()
        a = stats["gpt-a"]
        self.assertEqual(a.count, 3)
        self.assertEqual(a.errors, 0)
        self.assertEqual(a.error_rate, 0.0)
        self.assertEqual(a.prompt_tokens, 60)
        self.assertEqual(a.completion_tokens, 30)
        self.assertEqual(a.total_tokens, 90)
        self.assertAlmostEqual(a.cost, 0.006)

    def test_latency_percentiles_and_anomaly(self):
        stats = self.obs.aggregate()
        a = stats["gpt-a"]
        self.assertAlmostEqual(a.p50_latency_ms, 300.0)
        self.assertAlmostEqual(a.p95_latency_ms, 4530.0)
        self.assertTrue(a.anomaly)
        b = stats["gpt-b"]
        self.assertEqual(b.p95_latency_ms, 50.0)
        self.assertFalse(b.anomaly)

    def test_error_rate(self):
        stats = self.obs.aggregate()
        self.assertEqual(stats["gpt-b"].count, 1)
        self.assertEqual(stats["gpt-b"].errors, 1)
        self.assertEqual(stats["gpt-b"].error_rate, 1.0)

    def test_bucketing_by_time_window(self):
        a = self.obs.aggregate()["gpt-a"]
        self.assertEqual(sorted(a.buckets), [0, 60])
        self.assertEqual(a.buckets[0]["count"], 2)
        self.assertEqual(a.buckets[0]["prompt_tokens"], 30)
        self.assertFalse(a.buckets[0]["anomaly"])
        self.assertEqual(a.buckets[60]["count"], 1)
        self.assertTrue(a.buckets[60]["anomaly"])

    def test_render_table_contains_models(self):
        table = self.obs.render_table()
        self.assertIn("gpt-a", table)
        self.assertIn("gpt-b", table)
        self.assertIn("Anomaly", table)
        self.assertIn("YES", table)

    def test_json_export(self):
        data = json.loads(self.obs.to_json())
        self.assertEqual(data["window_seconds"], 60)
        self.assertEqual(data["models"]["gpt-a"]["count"], 3)
        self.assertEqual(sorted(data["models"]["gpt-a"]["buckets"]), ["0", "60"])

    def test_invalid_event_rejected(self):
        with self.assertRaises(ValueError):
            self.obs.ingest({"latency_ms": 10})
        with self.assertRaises(ValueError):
            Observability(window_seconds=0)


if __name__ == "__main__":
    unittest.main()
