import unittest

from rag import HashingEmbedder, RAGPipeline, Retriever, build_prompt, chunk_text, tokenize


class RagTest(unittest.TestCase):
    def test_chunk_text_overlap_and_order(self):
        chunks = chunk_text("one two three four five six seven", size=3, overlap=1)
        self.assertEqual(chunks, ["one two three", "three four five", "five six seven"])
        self.assertEqual(chunk_text("   ", 4, 1), [])
        with self.assertRaises(ValueError):
            chunk_text("a b c", 2, 2)

    def test_embedder_deterministic_and_normalized(self):
        vec = HashingEmbedder(dim=32).embed("Hello, World")
        self.assertEqual(vec, HashingEmbedder(dim=32).embed("hello world"))
        self.assertAlmostEqual(sum(v * v for v in vec), 1.0, places=9)
        self.assertEqual(HashingEmbedder(dim=8).embed(""), [0.0] * 8)

    def test_retriever_finds_relevant_chunk(self):
        retriever = Retriever()
        first = retriever.add("The capital of France is Paris.")
        retriever.add("Bananas are rich in potassium.")
        hits = retriever.search("What is the capital of France?", top_k=2)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0], first)
        self.assertEqual(hits[0][1], "The capital of France is Paris.")
        self.assertGreater(hits[0][2], 0.0)
        self.assertEqual(retriever.search("xylophone quasar"), [])

    def test_tokenize_and_prompt_format(self):
        self.assertEqual(tokenize("Hello, WORLD!"), ["hello", "world"])
        prompt = build_prompt("Who?", ["Paris is the capital.", "France is in Europe."])
        self.assertIn("[1] Paris is the capital.", prompt)
        self.assertIn("[2] France is in Europe.", prompt)
        self.assertIn("Question: Who?", prompt)
        self.assertIn("(none)", build_prompt("Who?", []))

    def test_pipeline_citations_and_no_hit(self):
        pipeline = RAGPipeline(top_k=2)
        pipeline.add_document(
            "The capital of France is Paris. Bananas grow in warm climates.", size=6, overlap=0
        )
        prompts = []

        def generator(prompt):
            prompts.append(prompt)
            return "Paris [1]"

        result = pipeline.answer("What is the capital of France?", generator)
        self.assertEqual(result["answer"], "Paris [1]")
        self.assertEqual(len(result["citations"]), 1)
        first = result["citations"][0]
        self.assertEqual(first["chunk"], "The capital of France is Paris.")
        self.assertEqual(first["chunk"], pipeline.retriever.chunks[first["chunk_index"]])
        self.assertIn("[1] The capital of France is Paris.", prompts[0])

        no_hit = pipeline.answer("xylophone", generator)
        self.assertEqual(no_hit["citations"], [])
        self.assertIn("Question: xylophone", prompts[1])
        self.assertEqual(len(prompts), 2)


if __name__ == "__main__":
    unittest.main()
