"""WAV file input: the same on every platform."""
import time
import wave
from pathlib import Path

import numpy as np

from ..events import SAMPLE_RATE, AudioChunk, AudioStreamEnded
from .base import BLOCK, ThreadedSource


class FileAudioSource(ThreadedSource):
    """Read PCM16 mono 16 kHz WAV, optionally paced like a live source.

    This reads audio for recognition; it does not play it through speakers.
    """

    def __init__(self, path: str | Path, realtime: bool = True, queue_size: int = 20):
        super().__init__(queue_size)
        self.path = Path(path)
        self.realtime = realtime
        # Validate before models and UI are loaded. Recheck when opening to read.
        with wave.open(str(self.path), "rb") as reader:
            self._validate(reader)

    @staticmethod
    def _validate(reader: wave.Wave_read) -> None:
        if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate(),
                reader.getcomptype()) != (1, 2, SAMPLE_RATE, "NONE"):
            raise ValueError("Expected a PCM 16-bit mono WAV file at 16000 Hz")

    def _run(self) -> None:
        with wave.open(str(self.path), "rb") as reader:
            self._validate(reader)
            origin = time.monotonic()
            offset = 0
            expected_frames = reader.getnframes()
            while not self._stop.is_set():
                raw = reader.readframes(BLOCK)
                if not raw:
                    if offset != expected_frames:
                        raise ValueError("Truncated WAV audio data")
                    self._publish(AudioStreamEnded(self._stream_id, source_finished=True))
                    return
                samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                chunk = AudioChunk(self._stream_id, origin + offset / SAMPLE_RATE, SAMPLE_RATE, samples)
                offset += len(samples)
                if self.realtime and self._stop.wait(max(0.0, origin + offset / SAMPLE_RATE - time.monotonic())):
                    return
                if not self._publish(chunk):
                    return
