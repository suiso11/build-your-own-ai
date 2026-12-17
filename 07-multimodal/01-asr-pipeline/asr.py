"""Isolated-word speech recognition over synthetic sine-mixture utterances.

Pipeline: synthesize vowel/digit-like sine mixtures -> energy VAD trim ->
log band-energy features (direct DFT) -> DTW template matching.
"""
import math
import random

DEFAULT_RATE = 8000
DEFAULT_FRAME = 80  # 10 ms at 8 kHz
DEFAULT_HOP = 40
DEFAULT_BANDS = (200, 320, 500, 800, 1200, 1800, 2600, 3600)
DEFAULT_WORD_SECONDS = 0.24
DEFAULT_VAD_RATIO = 0.05

DIGIT_FREQS = {
    "0": (200, 320),
    "1": (200, 500),
    "2": (200, 800),
    "3": (200, 1200),
    "4": (320, 500),
    "5": (320, 800),
    "6": (320, 1200),
    "7": (500, 800),
    "8": (500, 1200),
    "9": (800, 1800),
}


def synthesize_word(freqs, duration=DEFAULT_WORD_SECONDS, rate=DEFAULT_RATE, noise=0.0, rng=None):
    """Generate a deterministic sine mixture with optional Gaussian noise."""
    n = int(round(duration * rate))
    amp = 0.8 / len(freqs)
    two_pi = 2.0 * math.pi
    signal = [
        amp * sum(math.sin(two_pi * f * i / rate) for f in freqs)
        for i in range(n)
    ]
    if noise:
        rng = rng or random.Random(0)
        signal = [x + rng.gauss(0.0, noise) for x in signal]
    return signal


def _frame_energies(samples, frame_len, hop):
    if len(samples) < frame_len:
        return []
    starts = range(0, len(samples) - frame_len + 1, hop)
    return [sum(x * x for x in samples[s:s + frame_len]) for s in starts]


def _hann(n):
    if n <= 1:
        return [1.0]
    return [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (n - 1)) for i in range(n)]


def extract_features(samples, rate=DEFAULT_RATE, bands=DEFAULT_BANDS, frame_len=DEFAULT_FRAME,
                     hop=DEFAULT_HOP, trim=True):
    """Return a list of log band-energy feature frames after optional VAD trimming."""
    if not bands:
        raise ValueError("bands must not be empty")
    energies = _frame_energies(samples, frame_len, hop)
    if not energies:
        return []

    indices = list(range(len(energies)))
    if trim:
        peak = max(energies)
        if peak <= 1e-12:
            return []
        active = [i for i, e in enumerate(energies) if e > DEFAULT_VAD_RATIO * peak]
        if not active:
            return []
        indices = list(range(active[0], active[-1] + 1))

    window = _hann(frame_len)
    two_pi = 2.0 * math.pi
    twiddles = [
        [(math.cos(two_pi * f * i / rate), -math.sin(two_pi * f * i / rate)) for i in range(frame_len)]
        for f in bands
    ]
    features = []
    for idx in indices:
        start = idx * hop
        frame = samples[start:start + frame_len]
        weighted = [x * w for x, w in zip(frame, window)]
        energies = []
        for tw in twiddles:
            real = sum(x * c for x, (c, _) in zip(weighted, tw))
            imag = sum(x * s for x, (_, s) in zip(weighted, tw))
            energies.append(real * real + imag * imag)
        # -30 dB relative floor keeps silent-band noise from dominating DTW.
        floor = max(1e-3 * max(energies), 1e-8)
        features.append([math.log(max(e, floor)) for e in energies])
    return features


def dtw_distance(a, b):
    """Dynamic time warping distance between two feature-frame sequences."""
    if not a or not b:
        return 0.0 if not a and not b else float("inf")
    m = len(b)

    def cost(p, q):
        return math.sqrt(sum((u - v) * (u - v) for u, v in zip(p, q)))

    prev = [0.0] * m
    for j in range(m):
        d = cost(a[0], b[j])
        prev[j] = d if j == 0 else prev[j - 1] + d
    for i in range(1, len(a)):
        cur = [0.0] * m
        cur[0] = prev[0] + cost(a[i], b[0])
        for j in range(1, m):
            cur[j] = cost(a[i], b[j]) + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    return prev[-1]


class AsrPipeline:
    """Template-matching recognizer for isolated synthetic words/digits."""

    def __init__(self, rate=DEFAULT_RATE, bands=DEFAULT_BANDS, frame_len=DEFAULT_FRAME,
                 hop=DEFAULT_HOP, load_digits=True):
        self.rate = rate
        self.bands = tuple(bands)
        self.frame_len = frame_len
        self.hop = hop
        self.templates = {}
        if load_digits:
            self.load_digit_templates()

    def _features(self, samples):
        return extract_features(samples, self.rate, self.bands, self.frame_len, self.hop)

    def add_template(self, label, freqs, duration=DEFAULT_WORD_SECONDS):
        signal = synthesize_word(freqs, duration, self.rate)
        features = self._features(signal)
        if not features:
            raise ValueError(f"empty template for {label!r}")
        self.templates[label] = features
        return self

    def load_digit_templates(self):
        for label, freqs in DIGIT_FREQS.items():
            self.add_template(label, freqs)
        return self

    def recognize(self, segments):
        """Map each non-silent audio segment to its best matching template label."""
        if not self.templates:
            raise ValueError("no templates loaded")
        labels = []
        for segment in segments:
            features = self._features(segment)
            if not features:  # silence / too-short segment is ignored
                continue
            best = min(
                self.templates,
                key=lambda label: (dtw_distance(features, self.templates[label]), label),
            )
            labels.append(best)
        return labels
