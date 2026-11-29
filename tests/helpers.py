"""Test doubles: no models, audio devices or windows."""
import threading

import numpy as np

from live_translate.events import SAMPLE_RATE, AudioChunk, Recognition, Word


class LoudnessVad:
    """Speech wherever the signal is loud. Deterministic stand-in for Silero."""
    frame_samples = 512

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def __call__(self, frame):
        return 1.0 if float(np.abs(frame).mean()) > 0.01 else 0.0


def speech(seconds: float) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    return (0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / SAMPLE_RATE)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def chunks(audio: np.ndarray, stream_id="s1", origin=100.0, size=1600):
    for start in range(0, len(audio), size):
        yield AudioChunk(stream_id, origin + start / SAMPLE_RATE, SAMPLE_RATE, audio[start:start + size])


class FakeRecognizer:
    def __init__(self, device="cpu", text="hello world", language="en", gate=None):
        self.device = device
        self.text = text
        self.language = language
        self.calls = []
        self.gate = gate  # threading.Event the call waits on, to hold a job "in flight"

    def describe(self):
        return {"engine": "fake"}

    def warmup(self):
        pass

    def recognize(self, samples, *, language, target_language, draft, prompt=None, words=False):
        self.calls.append({"samples": len(samples), "language": language, "target": target_language,
                           "draft": draft, "prompt": prompt})
        if self.gate is not None:
            self.gate.wait(5)
        text = self.text if isinstance(self.text, str) else self.text(len(self.calls))
        tokens = text.split()
        step = len(samples) / SAMPLE_RATE / max(1, len(tokens))
        word_list = tuple(Word(i * step, (i + 1) * step, " " + t) for i, t in enumerate(tokens))
        return Recognition(text, language or self.language, language or self.language,
                           word_list if words else ())


class FakeTranslator:
    def __init__(self, device="cpu", pairs=None):
        self.device = device
        self.pairs = pairs
        self.calls = []

    def describe(self):
        return {"engine": "fake"}

    def warmup(self):
        pass

    def supports(self, source, target):
        return self.pairs is None or (source, target) in self.pairs

    def translate(self, text, source, target):
        self.calls.append((text, source, target))
        return f"{target}:{text.upper()}"


class Collector:
    def __init__(self):
        self.items = []
        self.finished = threading.Event()
        self.lock = threading.Lock()

    def __call__(self, item):
        with self.lock:
            self.items.append(item)

    def finals(self):
        with self.lock:
            return [s for s in self.items if s.phrase.is_final]
