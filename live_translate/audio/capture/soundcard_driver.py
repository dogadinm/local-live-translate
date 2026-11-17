"""Capture driver built on the SoundCard library.

SoundCard has its own backends: WASAPI on Windows (loopback of outputs),
PulseAudio on Linux (monitors of outputs) and CoreAudio on macOS (inputs
only, no loopback). Which platforms use this driver is decided in
capture/__init__.py, not here.

Sources follow the system default device unless pinned, and reopen as a new
stream (new stream_id) after a device change or an error.
"""
import sys
import time
from collections.abc import Callable
from uuid import uuid4

import numpy as np

from ...events import SAMPLE_RATE, AudioChunk, AudioStreamEnded
from ..base import BLOCK, ThreadedSource
from . import DeviceList

DEVICE_CHECK_S = 2.0
RETRY_S = 2.0
_TECHNOLOGY = {"win32": "WASAPI", "linux": "PulseAudio", "darwin": "CoreAudio"}


def import_soundcard():
    """Import in the capture thread; Windows needs COM initialised there."""
    import soundcard as sc
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.ole32.CoInitializeEx(None, 0)
    return sc


class Driver:
    def __init__(self, soundcard: Callable | None = None):
        self._soundcard = soundcard or import_soundcard
        technology = next((v for k, v in _TECHNOLOGY.items() if sys.platform.startswith(k)), sys.platform)
        self.name = f"{technology} via SoundCard"

    def system_audio(self, device: str | None = None) -> "LoopbackSource":
        return LoopbackSource(device, soundcard=self._soundcard)

    def input_device(self, device: str | None = None) -> "InputSource":
        return InputSource(device, soundcard=self._soundcard)

    def devices(self) -> DeviceList:
        sc = self._soundcard()
        return DeviceList(
            outputs=[str(s.name) for s in sc.all_speakers()],
            default_output=str(sc.default_speaker().name),
            inputs=[str(m.name) for m in sc.all_microphones(include_loopback=False)],
            default_input=str(sc.default_microphone().name),
        )


class _DeviceSource(ThreadedSource):
    """Shared capture loop. Subclasses say which device to open."""
    kind = "device"

    def __init__(self, device_name: str | None = None, queue_size: int = 20,
                 soundcard: Callable | None = None):
        super().__init__(queue_size)
        self._pinned = device_name
        self.device_name = device_name or "..."
        self._soundcard = soundcard or import_soundcard

    def _open(self, sc):
        """(name, recordable device) to capture now."""
        raise NotImplementedError

    def _default_name(self, sc) -> str:
        raise NotImplementedError

    def _run(self) -> None:
        sc = self._soundcard()
        while not self._stop.is_set():
            self._stream_id = uuid4().hex
            reason, error = "device_changed", None
            try:
                name, device = self._open(sc)
                self.device_name = name
                print(f"[audio] capturing {self.kind}: {name}")
                with device.recorder(samplerate=SAMPLE_RATE, blocksize=BLOCK) as recorder:
                    origin = checked = time.monotonic()
                    offset = 0
                    while not self._stop.is_set():
                        data = recorder.record(numframes=BLOCK)
                        mono = data.mean(axis=1) if data.ndim > 1 else data
                        chunk = AudioChunk(self._stream_id, origin + offset / SAMPLE_RATE,
                                           SAMPLE_RATE, mono.astype(np.float32))
                        offset += len(chunk.samples)
                        if not self._publish(chunk, live=True):
                            return
                        if self._pinned is None and time.monotonic() - checked > DEVICE_CHECK_S:
                            checked = time.monotonic()
                            if self._default_name(sc) != name:
                                break  # default device changed: reopen on the new one
            except Exception as exc:
                reason, error = "error", str(exc)
                print(f"[audio] {exc} — retrying in {RETRY_S:.0f}s")
            # The recorder is closed before waiting for queue space.
            if not self._publish(AudioStreamEnded(self._stream_id, reason, error=error)):
                return
            if error and self._stop.wait(RETRY_S):
                return


class LoopbackSource(_DeviceSource):
    """What the computer plays: loopback of the default (or pinned) output."""
    kind = "system audio"

    def _default_name(self, sc) -> str:
        return str(sc.default_speaker().name)

    def _open(self, sc):
        name = self._pinned or self._default_name(sc)
        return name, sc.get_microphone(name, include_loopback=True)


class InputSource(_DeviceSource):
    """A microphone or a virtual device; the default input unless pinned."""
    kind = "input device"

    def _default_name(self, sc) -> str:
        return str(sc.default_microphone().name)

    def _open(self, sc):
        name = self._pinned or self._default_name(sc)
        return name, sc.get_microphone(name, include_loopback=False)
