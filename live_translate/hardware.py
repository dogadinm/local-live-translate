"""What this computer can accelerate with, and which profile fits it.

One probe per accelerator ("driver"), each answering the same question.
Adding Vulkan or Metal support to an engine does not change this file;
adding a new kind of accelerator (an NPU, say) is one more probe.

    cuda    NVIDIA through CTranslate2 (used by faster-whisper, NLLB, OPUS)
    vulkan  AMD/Intel/NVIDIA GPUs; only the loader is checked here. No engine
            uses it yet: needs a whisper.cpp / llama.cpp backend.
    metal   Apple Silicon; no engine uses it yet either.
    cpu     always there
"""
import ctypes
import ctypes.util
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Accelerator:
    name: str
    available: bool
    detail: str = ""
    used: bool = False  # does any engine in this app use it today?


@dataclass(frozen=True)
class Hardware:
    platform: str
    machine: str
    cpu_threads: int
    accelerators: tuple[Accelerator, ...] = field(default_factory=tuple)

    def has(self, name: str) -> bool:
        return any(a.name == name and a.available for a in self.accelerators)


def _nvidia_names() -> list[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=3, check=True,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def probe_cuda() -> Accelerator:
    from . import devices  # registers the CUDA DLL directory first
    if not devices.cuda_available():
        return Accelerator("cuda", False, "no CUDA device usable by CTranslate2", used=True)
    names = _nvidia_names()
    return Accelerator("cuda", True, ", ".join(names) or "CUDA device", used=True)


def probe_vulkan() -> Accelerator:
    library = {"win32": "vulkan-1"}.get(sys.platform, "vulkan")
    path = ctypes.util.find_library(library)
    if path is None and sys.platform.startswith("linux"):
        path = "libvulkan.so.1"
    try:
        if path is None:
            raise OSError
        ctypes.CDLL(path)
    except OSError:
        return Accelerator("vulkan", False, "no Vulkan loader")
    return Accelerator("vulkan", True, "Vulkan loader found (devices not enumerated)")


def probe_metal() -> Accelerator:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return Accelerator("metal", True, "Apple Silicon")
    return Accelerator("metal", False, "not Apple Silicon")


def probe_cpu() -> Accelerator:
    return Accelerator("cpu", True, f"{os.cpu_count()} threads, {platform.processor() or platform.machine()}",
                       used=True)


PROBES: tuple[Callable[[], Accelerator], ...] = (probe_cuda, probe_vulkan, probe_metal, probe_cpu)


def detect(probes=PROBES) -> Hardware:
    return Hardware(platform=sys.platform, machine=platform.machine(), cpu_threads=os.cpu_count() or 1,
                    accelerators=tuple(probe() for probe in probes))


def choose_profile(hardware: Hardware) -> tuple[str, str]:
    """(profile name, why). Only accelerators an engine actually uses count."""
    cuda = next((a for a in hardware.accelerators if a.name == "cuda"), None)
    if cuda is not None and cuda.available:
        return "desktop-gpu", f"CUDA: {cuda.detail}"
    unused = [a.name for a in hardware.accelerators if a.available and not a.used]
    note = f" ({', '.join(unused)} available but not used yet)" if unused else ""
    return "laptop-cpu", f"no CUDA, {hardware.cpu_threads} CPU threads{note}"


def describe(hardware: Hardware) -> str:
    lines = [f"{hardware.platform} {hardware.machine}"]
    for a in hardware.accelerators:
        state = "yes" if a.available else "no "
        used = "" if a.used or not a.available else "  [no engine uses it yet]"
        lines.append(f"  {a.name:<7}{state}  {a.detail}{used}")
    return "\n".join(lines)
