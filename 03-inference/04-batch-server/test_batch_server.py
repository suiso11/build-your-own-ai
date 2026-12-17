import unittest

from batch_server import BatchServer, FakeModel


class TestBatchServer(unittest.TestCase):
    def test_all_requests_complete_with_correct_tokens(self):
        model = FakeModel()
        server = BatchServer(model, max_batch_size=3, max_tokens_per_step=3)
        server.add_request("a", [1, 2], 4)
        server.add_request("b", [5], 2)
        server.add_request("c", [9, 9, 9], 5)
        results = server.run_until_done()

        self.assertEqual(len(results), 3)
        by_id = {r.request_id: r.tokens for r in results}
        for rid, prompt, count in (("a", [1, 2], 4), ("b", [5], 2), ("c", [9, 9, 9], 5)):
            self.assertEqual(by_id[rid], model.generate_sequence(prompt, count))
        self.assertFalse(server.has_pending())
        metrics = server.metrics()
        self.assertEqual(metrics["completed"], 3)
        self.assertEqual(metrics["tokens"], 11)
        self.assertGreater(metrics["tokens_per_second"], 0.0)

    def test_budgets_respected(self):
        model = FakeModel()
        server = BatchServer(model, max_batch_size=2, max_tokens_per_step=10)
        requests = [server.add_request(f"r{i}", [i], 5) for i in range(4)]

        server.step()
        active = [r for r in requests if r.generated]
        self.assertEqual(len(active), 2)
        self.assertLessEqual(len(server.running), server.max_batch_size)
        self.assertLessEqual(server.total_tokens, server.max_tokens_per_step)

        server2 = BatchServer(model, max_batch_size=8, max_tokens_per_step=3)
        for i in range(8):
            server2.add_request(i, [i], 4)
        while server2.has_pending():
            before = server2.total_tokens
            server2.step()
            self.assertLessEqual(server2.total_tokens - before, server2.max_tokens_per_step)
            self.assertLessEqual(len(server2.running), server2.max_batch_size)
        self.assertEqual(len(server2.results), 8)
        self.assertGreater(server2.metrics()["preemptions"], 0)

    def test_preemption_resumes_without_losing_tokens(self):
        model = FakeModel()
        server = BatchServer(model, max_batch_size=3, max_tokens_per_step=2)
        reqs = [server.add_request(i, [i * 3], 3) for i in range(3)]
        server.step()
        self.assertEqual(server.metrics()["preemptions"], 1)
        self.assertEqual(len(server.waiting), 1)
        results = server.run_until_done()
        by_id = {r.request_id: r.tokens for r in results}
        for i, req in enumerate(reqs):
            self.assertEqual(by_id[i], model.generate_sequence([i * 3], 3))
            self.assertEqual(len(req.generated), 3)

    def test_new_request_joins_mid_flight_and_deterministic_order(self):
        model = FakeModel()
        server = BatchServer(model, max_batch_size=2, max_tokens_per_step=2)
        server.add_request("long", [1, 2, 3], 6)
        server.step()
        server.add_request("late", [7], 2)
        results = server.run_until_done()
        by_id = {r.request_id: r.tokens for r in results}
        self.assertEqual(sorted(by_id), ["late", "long"])
        self.assertEqual(by_id["late"], model.generate_sequence([7], 2))
        self.assertEqual(by_id["long"], model.generate_sequence([1, 2, 3], 6))
        self.assertEqual([r.request_id for r in results], ["late", "long"])

        # Step-by-step collection produces the same completion order.
        server2 = BatchServer(model, max_batch_size=2, max_tokens_per_step=2)
        server2.add_request("long", [1, 2, 3], 6)
        server2.step()
        server2.add_request("late", [7], 2)
        order = []
        while server2.has_pending():
            order.extend(r.request_id for r in server2.step())
        self.assertEqual(order, ["late", "long"])

    def test_invalid_inputs(self):
        server = BatchServer(FakeModel(), max_batch_size=1, max_tokens_per_step=1)
        with self.assertRaises(ValueError):
            server.add_request("bad", [1], 0)
        with self.assertRaises(ValueError):
            BatchServer(max_batch_size=0)
        with self.assertRaises(ValueError):
            FakeModel(vocab_size=0)


if __name__ == "__main__":
    unittest.main()
