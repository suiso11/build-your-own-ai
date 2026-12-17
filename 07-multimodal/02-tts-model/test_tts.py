import os
import tempfile
import unittest
import wave

from tts import DEFAULT_RATE, render, synthesize


class TestTts(unittest.TestCase):
    def test_wav_header_and_sample_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.wav")
            duration = synthesize("hello world", path, rate=DEFAULT_RATE)
            self.assertGreater(duration, 0.0)
            self.assertGreater(os.path.getsize(path), 44)
            with wave.open(path, "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), DEFAULT_RATE)
                nframes = wf.getnframes()
                self.assertEqual(nframes, round(duration * DEFAULT_RATE))
                self.assertEqual(len(wf.readframes(nframes)), nframes * 2)

    def test_different_text_differs_and_is_deterministic(self):
        a = render("hello")
        b = render("world")
        self.assertNotEqual(a, b)
        self.assertEqual(a, render("hello"))
        self.assertEqual(b, render("world"))

    def test_punctuation_pauses_are_longer(self):
        plain = synthesize("a b")
        comma = synthesize("a, b")
        period = synthesize("a b.")
        self.assertGreater(comma, plain)
        self.assertGreater(period, plain)
        self.assertEqual(synthesize("a b"), plain)

    def test_unknown_characters_ignored_and_speed_scales(self):
        self.assertEqual(synthesize("a@#b"), synthesize("ab"))
        self.assertAlmostEqual(synthesize("hello", speed=2.0), synthesize("hello") / 2.0, places=3)
        self.assertEqual(synthesize(""), 0.0)


if __name__ == "__main__":
    unittest.main()
