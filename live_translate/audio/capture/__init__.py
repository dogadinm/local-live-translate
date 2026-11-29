"""Sound-device capture: one interface, a driver per platform technology.

    system_audio(device)   what the computer plays (loopback of an output)
    input_device(device)   a microphone or virtual device (BlackHole, VB-CABLE)
    devices()              what can be captured here

The tables below are the only place that knows which driver serves which
platform. Adding a platform = a new driver module + a line in a table; the
rest of the app only ever sees AudioSource.

A driver module exposes `Driver` implementing CaptureDriver. Drivers are
named after the technology, not the OS: one driver may serve several
platforms (SoundCard covers WASAPI on Windows and PulseAudio on Linux).
"""
import importlib
import sys
from dataclasses import dataclass
from typing import Protocol

from ..base import AudioSource

# platform (sys.platform prefix) -> driver module in this package
SYSTEM_AUDIO_DRIVERS = {
    "win32": "soundcard_driver",   # WASAPI loopback (tested)
    "linux": "soundcard_driver",   # PulseAudio/PipeWire monitor (untested)
    # "darwin": "screencapturekit_driver",  # not written yet
}
INPUT_DEVICE_DRIVERS = {
    "win32": "soundcard_driver",
    "linux": "soundcard_driver",   # untested
    "darwin": "soundcard_driver",  # CoreAudio (untested)
}
HINTS = {
    "darwin": "macOS has no system-audio driver yet. Install a virtual audio device such as "
              "BlackHole, route output to it and use --input-device BlackHole.",
}


class UnsupportedPlatform(RuntimeError):
    pass


@dataclass(frozen=True)
class DeviceList:
    outputs: list[str]
    default_output: str | None
    inputs: list[str]
    default_input: str | None


class CaptureDriver(Protocol):
    name: str  # human-readable, e.g. "WASAPI loopback (SoundCard)"

    def system_audio(self, device: str | None) -> AudioSource: ...
    def input_device(self, device: str | None) -> AudioSource: ...
    def devices(self) -> DeviceList: ...


def _lookup(table: dict[str, str], platform: str) -> str | None:
    return next((module for prefix, module in table.items() if platform.startswith(prefix)), None)


def driver_for(kind: str, platform: str | None = None) -> CaptureDriver:
    """kind: 'system_audio' or 'input_device'."""
    platform = platform or sys.platform
    table = SYSTEM_AUDIO_DRIVERS if kind == "system_audio" else INPUT_DEVICE_DRIVERS
    module = _lookup(table, platform)
    if module is None:
        what = "system audio" if kind == "system_audio" else "input devices"
        raise UnsupportedPlatform(HINTS.get(platform, f"No {what} driver for platform {platform!r}."))
    return importlib.import_module(f"{__name__}.{module}").Driver()


def system_audio(device: str | None = None, *, platform: str | None = None) -> AudioSource:
    return driver_for("system_audio", platform).system_audio(device)


def input_device(device: str | None = None, *, platform: str | None = None) -> AudioSource:
    return driver_for("input_device", platform).input_device(device)


def print_devices(platform: str | None = None) -> None:
    try:
        driver = driver_for("system_audio", platform)
    except UnsupportedPlatform as exc:
        print(f"System audio: unavailable. {exc}")
        driver = driver_for("input_device", platform)
        listing = driver.devices()
    else:
        listing = driver.devices()
        print(f"System audio ({driver.name}):")
        for name in listing.outputs:
            print(f"  {name}{'  <- default' if name == listing.default_output else ''}")
        print("  use with --out-device NAME (default: follow the system default)")
    print(f"\nInput devices (microphones, virtual devices) ({driver.name}):")
    for name in listing.inputs:
        print(f"  {name}{'  <- default' if name == listing.default_input else ''}")
    print("  use with --input-device NAME (or --input-device default)")
