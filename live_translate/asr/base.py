"""Speech recognition interface. Engines get job options, never UI state."""
from typing import Protocol

import numpy as np

from ..events import Recognition


class Recognizer(Protocol):
    device: str  # resolved: "cuda" or "cpu"; also the scheduler lane

    def warmup(self) -> None: ...

    def recognize(self, samples: np.ndarray, *, language: str | None, target_language: str,
                  draft: bool, prompt: str | None = None, words: bool = False) -> Recognition:
        """words=True also returns per-word timestamps (needed by stream mode)."""
        ...

    def describe(self) -> dict: ...
