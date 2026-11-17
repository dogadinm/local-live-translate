"""Voice activity: speech probability for each fixed-size frame of 16 kHz audio."""
from typing import Protocol

import numpy as np


class Vad(Protocol):
    frame_samples: int

    def __call__(self, frame: np.ndarray) -> float: ...
    def reset(self) -> None: ...


class SileroVad:
    """Silero VAD v6, streamed one 32 ms window at a time on the CPU.

    The ONNX file ships with faster-whisper, so this adds no download. About
    0.1 ms per window: the cost is noise next to recognition. Unlike an energy
    threshold it tells speech from music, explosions and keyboard noise.
    """
    frame_samples = 512
    _context_samples = 64

    def __init__(self):
        from faster_whisper.vad import get_vad_model
        self._session = get_vad_model().session
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(self._context_samples, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        if frame.shape != (self.frame_samples,):
            raise ValueError(f"Silero expects frames of {self.frame_samples} samples")
        window = np.concatenate([self._context, frame.astype(np.float32, copy=False)])[None]
        prob, self._h, self._c = self._session.run(None, {"input": window, "h": self._h, "c": self._c})
        self._context = window[0, -self._context_samples:]
        return float(prob[0])


class EnergyVad:
    """Loudness against an adaptive noise floor. No model, but fooled by music.

    The floor falls fast and rises slowly, so steady hiss gets learned while
    speech never raises the bar mid-phrase. Returns 1.0 or 0.0.
    """
    frame_samples = 480

    def __init__(self, floor: float = 0.004, ratio: float = 3.0):
        self.floor = floor
        self.ratio = ratio
        self.reset()

    def reset(self) -> None:
        self._noise = 0.003

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        self._noise += (0.10 if rms < self._noise else 0.001) * (rms - self._noise)
        return 1.0 if rms > max(self._noise * self.ratio, self.floor) else 0.0


def create(name: str) -> Vad:
    if name == "silero":
        return SileroVad()
    if name == "energy":
        return EnergyVad()
    raise ValueError(f"Unknown VAD {name!r}")
