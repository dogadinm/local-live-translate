"""The single entrance for audio: every source, on every platform, is an AudioSource.

A source pushes AudioChunk (contiguous mono float32 at 16 kHz) and ordered
AudioStreamEnded boundaries into `queue`. The pipeline sees nothing else.
Implementations: file.py (WAV), capture/ (sound devices, one driver per
platform technology).
"""
import queue
import threading
from typing import Protocol
from uuid import uuid4

from ..events import AudioChunk, AudioStreamEnded

BLOCK = 1600  # 100 ms at 16 kHz
AudioEvent = AudioChunk | AudioStreamEnded


class AudioSource(Protocol):
    queue: queue.Queue[AudioEvent]

    def start(self) -> None: ...
    def stop(self) -> None: ...


class ThreadedSource:
    """Base for sources that produce on their own thread.

    One-shot: start once, stop once. Queue writes stay interruptible by
    stop(). An exception from _run() becomes a terminal error boundary.
    """

    def __init__(self, queue_size: int = 20):
        if queue_size < 1:
            raise ValueError("queue_size must be positive")
        self.queue: queue.Queue[AudioEvent] = queue.Queue(maxsize=queue_size)
        self.done = threading.Event()
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream_id = uuid4().hex

    def start(self) -> None:
        if self._thread is not None or self._stop.is_set():
            raise RuntimeError("Create a new audio source to restart capture")
        self._thread = threading.Thread(target=self._entry, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _publish(self, event: AudioEvent, *, live: bool = False) -> bool:
        """Put into the queue; False once stopped. Live sources must not block."""
        while not self._stop.is_set():
            try:
                self.queue.put(event, timeout=0.1)
                return True
            except queue.Full:
                if live:
                    raise RuntimeError("Audio queue overflow; reopening capture as a new stream")
        return False

    def _entry(self) -> None:
        try:
            self._run()
        except Exception as exc:
            self.error = str(exc)
            print(f"[audio] {exc}")
            self._publish(AudioStreamEnded(self._stream_id, "error", True, self.error))
        finally:
            self.done.set()

    def _run(self) -> None:
        raise NotImplementedError
