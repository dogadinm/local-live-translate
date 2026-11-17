"""Capture from sound devices, via SoundCard (WASAPI / PulseAudio / CoreAudio).

Two kinds of source, both producing the same AudioChunk stream:

SystemAudioSource  what the computer plays (loopback of an output device).
                   Windows: WASAPI loopback. Linux: the PulseAudio/PipeWire
                   monitor of the output. macOS has no loopback API in
                   SoundCard: install a virtual device (e.g. BlackHole) and
                   use InputDeviceSource, or add a ScreenCaptureKit source.
InputDeviceSource  a microphone or a virtual device (BlackHole, VB-CABLE,
                   a Pulse monitor). Works on every platform.

Both follow the system default device unless pinned, and reopen as a new
stream (new stream_id) after a device change or an error.
"""
import sys
import time
from collections.abc import Callable
from uuid import uuid4

import numpy as np

from ..events import SAMPLE_RATE, AudioChunk, AudioStreamEnded
from .sources import BLOCK, _ThreadedSource

DEVICE_CHECK_S = 2.0
RETRY_S = 2.0


def system_audio_support() -> tuple[bool, str]:
    """Whether this platform can capture what the computer plays."""
    if sys.platform == "win32":
        return True, "WASAPI loopback"
    if sys.platform.startswith("linux"):
        return True, "PulseAudio/PipeWire monitor"
    if sys.platform == "darwin":
        return False, ("macOS has no loopback capture here yet. Install a virtual audio device "
                       "such as BlackHole, route output to it and use --input-device BlackHole")
    return False, f"no system audio capture for platform {sys.platform!r}"


def _import_soundcard():
    """Import in the capture thread; Windows needs COM initialised there."""
    import soundcard as sc
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.ole32.CoInitializeEx(None, 0)
    return sc


class _DeviceSource(_ThreadedSource):
    """Shared capture loop. Subclasses say which device to open."""
    kind = "device"

    def __init__(self, device_name: str | None = None, queue_size: int = 20,
                 soundcard: Callable | None = None):
        super().__init__(queue_size)
        self._pinned = device_name
        self.device_name = device_name or "..."
        self._soundcard = soundcard or _import_soundcard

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


class SystemAudioSource(_DeviceSource):
    """What the computer plays: loopback of the default (or pinned) output."""
    kind = "system audio"

    def __init__(self, device_name: str | None = None, queue_size: int = 20,
                 soundcard: Callable | None = None, platform_support=system_audio_support):
        supported, detail = platform_support()
        if not supported:
            raise RuntimeError(detail)
        super().__init__(device_name, queue_size, soundcard)

    def _default_name(self, sc) -> str:
        return str(sc.default_speaker().name)

    def _open(self, sc):
        name = self._pinned or self._default_name(sc)
        return name, sc.get_microphone(name, include_loopback=True)


class InputDeviceSource(_DeviceSource):
    """A microphone or a virtual device; default input unless pinned."""
    kind = "input device"

    def _default_name(self, sc) -> str:
        return str(sc.default_microphone().name)

    def _open(self, sc):
        name = self._pinned or self._default_name(sc)
        return name, sc.get_microphone(name, include_loopback=False)


def list_devices(soundcard: Callable | None = None, platform_support=system_audio_support) -> None:
    sc = (soundcard or _import_soundcard)()
    supported, detail = platform_support()
    print(f"System audio ({detail}):" if supported else f"System audio: unavailable. {detail}")
    if supported:
        default = str(sc.default_speaker().name)
        for speaker in sc.all_speakers():
            mark = "  <- default" if str(speaker.name) == default else ""
            print(f"  {speaker.name}{mark}")
        print("  use with --out-device NAME (default: follow the system default)")
    print("\nInput devices (microphones, virtual devices):")
    default = str(sc.default_microphone().name)
    for microphone in sc.all_microphones(include_loopback=False):
        mark = "  <- default" if str(microphone.name) == default else ""
        print(f"  {microphone.name}{mark}")
    print("  use with --input-device NAME (or --input-device default)")
