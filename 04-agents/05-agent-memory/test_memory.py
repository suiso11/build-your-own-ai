import tempfile
import unittest
from pathlib import Path

from memory import AgentMemory


class MemoryTests(unittest.TestCase):
    def test_recall_ranks_relevant_memory_first(self):
        mem = AgentMemory(clock=lambda: 1000.0)
        mem.remember("the dog chased the ball in the park", importance=0.1)
        mem.remember("python decorators wrap functions with extra behavior", importance=1.0)
        top = mem.recall("how do python decorators work")
        self.assertIn("decorators", top[0]["text"])
        self.assertEqual(len(top), 2)

    def test_eviction_enforces_budget(self):
        mem = AgentMemory(token_budget=12, short_term_limit=10, clock=lambda: 1000.0)
        for i in range(4):
            mem.remember(f"alpha{i} beta gamma delta epsilon")
        self.assertLessEqual(sum(len(t.split()) for t in mem.short_term), 12)
        self.assertTrue(mem.summary)
        self.assertLessEqual(len(mem.summary.split()), 6)

    def test_persists_and_reloads_episodes(self):
        with tempfile.TemporaryDirectory() as dirname:
            path = Path(dirname) / "memory.json"
            mem = AgentMemory(path, clock=lambda: 500.0)
            mem.remember("server listens on port 8080", importance=2.0)
            mem.remember("backups run every night", importance=1.0)
            reloaded = AgentMemory(path, clock=lambda: 500.0)
            self.assertEqual(reloaded.episodes, mem.episodes)
            self.assertIn("8080", reloaded.recall("port 8080")[0]["text"])

    def test_importance_affects_ordering(self):
        mem = AgentMemory(clock=lambda: 1000.0)
        mem.remember("deploy notes", importance=0.1, timestamp=1000.0)
        mem.remember("deploy checklist", importance=9.0, timestamp=1000.0)
        self.assertEqual(mem.recall("deploy", k=1)[0]["text"], "deploy checklist")
        self.assertEqual(len(mem.recall("deploy", k=1)), 1)

    def test_recency_decays_old_memories(self):
        mem = AgentMemory(half_life=10.0, clock=lambda: 100.0)
        mem.remember("cache warmup", importance=1.0, timestamp=0.0)
        mem.remember("cache flush", importance=1.0, timestamp=100.0)
        results = mem.recall("cache", now=100.0)
        self.assertGreater(results[0]["timestamp"], results[1]["timestamp"])


if __name__ == "__main__":
    unittest.main()
