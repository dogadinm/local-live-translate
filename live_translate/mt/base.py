"""Text translation interface."""
from pathlib import Path
from typing import Protocol

MODELS_DIR = Path.home() / ".cache" / "live_translate"


class Translator(Protocol):
    device: str  # resolved: "cuda" or "cpu"; also the scheduler lane

    def warmup(self) -> None: ...

    def supports(self, source: str | None, target: str) -> bool: ...

    def translate(self, text: str, source: str | None, target: str) -> str: ...

    def describe(self) -> dict: ...
