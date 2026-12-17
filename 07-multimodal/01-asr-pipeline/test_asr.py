import random
import unittest

from asr import (
    DIGIT_FREQS,
    AsrPipeline,
    dtw_distance,
    extract_features,
    synthesize_word,
)


class TestAsr(unittest.TestCase):
    def setUp(self):
        self.pipeline = AsrPipeline()

    def test_digit_templates_classified(self):
        rng = random.Random(7)
        segments = [
            synthesize_word(DIGIT_FREQS[d], duration=0.22, noise=0.01, rng=rng)
            for d in "0123456789"
        ]
        self.assertEqual(self.pipeline.recognize(segments), list("0123456789"))

    def test_silence_is_ignored(self):
        word = synthesize_word(DIGIT_FREQS["3"])
        silent = [0.0] * 1600
        self.assertEqual(self.pipeline.recognize([silent, word, silent]), ["3"])

    def test_vad_trims_padding(self):
        word = synthesize_word(DIGIT_FREQS["5"])
        padded = [0.0] * 400 + word + [0.0] * 400
        clean_feats = extract_features(word)
        padded_feats = extract_features(padded)
        untrimmed = extract_features(padded, trim=False)
        self.assertLess(len(padded_feats), len(untrimmed))
        self.assertLessEqual(len(padded_feats), len(clean_feats) + 2)
        self.assertLess(dtw_distance(clean_feats, padded_feats), 20.0)
        self.assertEqual(self.pipeline.recognize([padded]), ["5"])

    def test_dtw_identity_and_symmetry(self):
        a = extract_features(synthesize_word(DIGIT_FREQS["1"]))
        b = extract_features(synthesize_word(DIGIT_FREQS["7"]))
        self.assertAlmostEqual(dtw_distance(a, a), 0.0, places=9)
        self.assertGreater(dtw_distance(a, b), 0.0)
        self.assertAlmostEqual(dtw_distance(a, b), dtw_distance(b, a), places=9)


if __name__ == "__main__":
    unittest.main()
