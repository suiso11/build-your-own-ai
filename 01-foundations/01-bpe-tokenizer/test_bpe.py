import tempfile
import unittest
from pathlib import Path

from bpe import BPETokenizer

CORPUS = ("the quick brown fox jumps over the lazy dog. " * 50) + "こんにちは世界🙂 " * 20


class TestBPE(unittest.TestCase):
    def test_roundtrip(self):
        tok = BPETokenizer().train(CORPUS, 300)
        self.assertEqual(tok.vocab_size, 300)
        sample = "the quick fox こんにちは世界🙂\nnew unseen text!"
        self.assertEqual(tok.decode(tok.encode(sample)), sample)

    def test_compresses_frequent_words(self):
        tok = BPETokenizer().train(CORPUS, 300)
        text = "the quick brown fox"
        self.assertLess(len(tok.encode(text)), len(text.encode()))

    def test_min_vocab_has_no_merges(self):
        tok = BPETokenizer().train(CORPUS, 256)
        self.assertEqual(tok.merges, [])
        self.assertEqual(tok.encode("abc"), [97, 98, 99])

    def test_stops_when_no_pairs(self):
        tok = BPETokenizer().train("", 300)
        self.assertEqual(tok.vocab_size, 256)

    def test_save_load(self):
        tok = BPETokenizer().train(CORPUS, 300)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tok.json"
            tok.save(path)
            loaded = BPETokenizer.load(path)
        self.assertEqual(loaded.merges, tok.merges)
        self.assertEqual(loaded.encode("the lazy dog"), tok.encode("the lazy dog"))

    def test_invalid_vocab_size(self):
        with self.assertRaises(ValueError):
            BPETokenizer().train("abc", 255)

    def test_leading_space_attaches_to_word(self):
        tok = BPETokenizer().train(" the" * 100, 260)
        self.assertEqual(len(tok.encode(" the")), 1)

    def test_unseen_text_roundtrips(self):
        tok = BPETokenizer().train(CORPUS, 300)
        text = "zyxwv 12345 🚀"
        ids = tok.encode(text)
        self.assertTrue(all(0 <= i < tok.vocab_size for i in ids))
        self.assertEqual(tok.decode(ids), text)


if __name__ == "__main__":
    unittest.main()
