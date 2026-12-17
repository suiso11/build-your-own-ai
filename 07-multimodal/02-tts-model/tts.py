"""Minimal text-to-speech: grapheme->phoneme map, duration model, additive
formant sine synthesizer and stdlib WAV output.
"""
import math
import sys
import wave
from array import array

DEFAULT_RATE = 8000

# Grapheme -> (kind, base duration ms, formant (hz, amplitude) pairs).
PHONEMES = {
    "a": ("vowel", 110, ((730, 1.0), (1090, 0.6))),
    "e": ("vowel", 100, ((530, 1.0), (1840, 0.5))),
    "i": ("vowel", 95, ((270, 1.0), (2290, 0.5))),
    "o": ("vowel", 105, ((570, 1.0), (840, 0.6))),
    "u": ("vowel", 100, ((300, 1.0), (870, 0.5))),
    "m": ("voiced", 70, ((250, 1.0), (1100, 0.2))),
    "n": ("voiced", 65, ((250, 1.0), (1500, 0.2))),
    "l": ("voiced", 60, ((360, 1.0), (1300, 0.3))),
    "r": ("voiced", 60, ((420, 1.0), (1200, 0.3))),
    "w": ("voiced", 55, ((300, 1.0), (700, 0.4))),
    "j": ("voiced", 55, ((300, 0.8), (2200, 0.3))),
    "y": ("voiced", 55, ((280, 1.0), (2100, 0.3))),
    "b": ("stop", 40, ((400, 1.0), (900, 0.4))),
    "p": ("stop", 40, ((400, 1.0), (900, 0.4))),
    "d": ("stop", 35, ((500, 1.0), (1500, 0.4))),
    "t": ("stop", 35, ((500, 1.0), (1500, 0.4))),
    "g": ("stop", 40, ((300, 1.0), (2000, 0.4))),
    "k": ("stop", 40, ((300, 1.0), (2000, 0.4))),
    "c": ("stop", 35, ((500, 1.0), (1500, 0.4))),
    "q": ("stop", 40, ((300, 1.0), (2000, 0.4))),
    "f": ("fric", 55, ((3000, 0.5), (3400, 0.4))),
    "v": ("fric", 50, ((2800, 0.5), (3200, 0.4))),
    "s": ("fric", 70, ((3400, 0.6), (3600, 0.5))),
    "z": ("fric", 60, ((3200, 0.5), (3500, 0.4))),
    "h": ("fric", 45, ((1500, 0.4), (2400, 0.3))),
    "x": ("fric", 65, ((3000, 0.5), (3600, 0.4))),
}

PAUSES = {
    " ": 0.04,
    "-": 0.05,
    ",": 0.12,
    ";": 0.15,
    ":": 0.15,
    ".": 0.28,
    "!": 0.28,
    "?": 0.28,
}

KIND_GAIN = {"vowel": 0.8, "voiced": 0.6, "stop": 0.5, "fric": 0.35}
KIND_ENVELOPE = {
    "vowel": (0.015, 0.025),
    "voiced": (0.010, 0.020),
    "stop": (0.003, 0.010),
    "fric": (0.010, 0.015),
}


def tokenize(text):
    """Lowercase text into known phoneme and pause symbols, ignoring the rest."""
    tokens = []
    for ch in text.lower():
        if ch in PHONEMES or ch in PAUSES:
            tokens.append(ch)
    return tokens


def phoneme_durations(tokens, speed=1.0):
    """Duration model: base ms per phoneme, pre-pause lengthening, speed scaling."""
    if speed <= 0:
        raise ValueError("speed must be positive")
    durations = []
    for i, tok in enumerate(tokens):
        if tok in PAUSES:
            base = PAUSES[tok]
        else:
            base = PHONEMES[tok][1] / 1000.0
            if i + 1 < len(tokens) and tokens[i + 1] in PAUSES:
                base *= 1.15  # final lengthening before a pause
        durations.append(base / speed)
    return durations


def _render_phoneme(token, rate, duration):
    kind, _, formants = PHONEMES[token]
    n = int(round(duration * rate))
    if n <= 0:
        return []
    gain = KIND_GAIN[kind]
    attack, release = KIND_ENVELOPE[kind]
    n_attack = max(1, int(attack * rate))
    n_release = max(1, int(release * rate))
    norm = sum(abs(amp) for _, amp in formants)
    two_pi = 2.0 * math.pi
    out = [0.0] * n
    for i in range(n):
        if i < n_attack:
            env = (i + 1) / n_attack
        elif i >= n - n_release:
            env = max(0.0, (n - 1 - i) / n_release)
        else:
            env = 1.0
        t = i / rate
        value = sum(amp * math.sin(two_pi * freq * t) for freq, amp in formants)
        out[i] = gain * env * value / norm
    return out


def render(text, rate=DEFAULT_RATE, speed=1.0):
    """Synthesize text into a list of float samples in [-1, 1]."""
    tokens = tokenize(text)
    durations = phoneme_durations(tokens, speed)
    samples = []
    for tok, duration in zip(tokens, durations):
        if tok in PAUSES:
            samples.extend([0.0] * int(round(duration * rate)))
        else:
            samples.extend(_render_phoneme(tok, rate, duration))
    return samples


def write_wav(path, samples, rate=DEFAULT_RATE):
    """Write mono 16-bit PCM samples to a WAV file using the stdlib wave module."""
    pcm = array("h", (
        int(round(max(-1.0, min(1.0, s)) * 32767)) for s in samples
    ))
    if sys.byteorder == "big":
        pcm.byteswap()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


def synthesize(text, path=None, rate=DEFAULT_RATE, speed=1.0):
    """Synthesize text, optionally writing a WAV file, and return duration in seconds."""
    samples = render(text, rate, speed)
    if path is not None:
        write_wav(path, samples, rate)
    return len(samples) / rate
