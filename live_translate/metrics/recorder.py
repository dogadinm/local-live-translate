"""Opt-in run recording: events.jsonl (timings + final texts) and summary.json.

Stat names match the recorder before the rewrite (tag baseline-v1) where the
meaning is the same, so tools.compare_runs can put old and new runs side by side.
"""
import ctypes
import hashlib
import json
import math
import os
import platform
import sys
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ..events import Phrase, Subtitle

SCHEMA_VERSION = 2


def distribution(values):
    values = sorted(values)
    if not values:
        return {"count": 0, "median": None, "p95": None, "max": None, "total": 0}
    middle = len(values) // 2
    median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    return {"count": len(values), "median": median,
            "p95": values[max(0, math.ceil(len(values) * .95) - 1)], "max": values[-1],
            "total": sum(values)}


def rss_kind() -> str:
    """What rss_mb means on this platform (recorded in run metadata)."""
    return "peak" if sys.platform == "darwin" else "current"


def process_rss_bytes() -> int | None:
    """Resident memory of this process: current on Windows/Linux, peak on macOS."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm") as statm:
                return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            return None
    if sys.platform == "darwin":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")]

    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = wintypes.HANDLE
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    read.restype = wintypes.BOOL
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    return counters.WorkingSetSize if read(handle(), ctypes.byref(counters), counters.cb) else None


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def environment() -> dict:
    packages = {}
    for name in ("faster-whisper", "ctranslate2", "onnxruntime", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(), "packages": packages,
            "rss": rss_kind()}


class Recorder:
    def __init__(self, directory, metadata: dict | None = None, *, gpu: bool = True):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Never overwrite an earlier measurement.
        self._file = (self.directory / "events.jsonl").open("x", encoding="utf-8", buffering=1)
        self._lock = threading.RLock()
        self._closed = False
        self._started = time.monotonic()
        self._processing_started: float | None = None
        self._processing_ended: float | None = None
        self._outcome = "running"
        self._metadata = {"schema_version": SCHEMA_VERSION, **(metadata or {})}
        self._counts: Counter = Counter()
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._first_shown: set[int] = set()
        self._finals: set[int] = set()
        self._shown_finals: set[int] = set()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._gpu = gpu
        self.record("run", metadata=self._metadata)

    # --- generic ------------------------------------------------------------

    def record(self, kind: str, **fields) -> None:
        with self._lock:
            if not self._closed:
                self._file.write(json.dumps({"event": kind, "elapsed_s": time.monotonic() - self._started,
                                             **fields}, ensure_ascii=False) + "\n")

    def add_metadata(self, **fields) -> None:
        with self._lock:
            self._metadata.update(fields)
            self.record("metadata", **fields)

    def count(self, name: str, n: int = 1) -> None:
        with self._lock:
            if not self._closed:
                self._counts[name] += n

    def sample(self, name: str, value: float) -> None:
        with self._lock:
            if not self._closed:
                self._samples[name].append(value)

    @contextmanager
    def measure(self, stage: str, phrase: Phrase | None = None):
        kind = None if phrase is None else ("final" if phrase.is_final else "draft")
        self.count(stage + "_calls")
        started = time.monotonic()
        outcome = "ok"
        try:
            yield
        except Exception:
            outcome = "error"
            self.count(stage + "_errors")
            raise
        finally:
            duration = time.monotonic() - started
            self.sample(stage + "_s", duration)
            if kind:
                self.sample(f"{stage}_{kind}_s", duration)
            self.record("call", stage=stage, duration_s=duration, outcome=outcome,
                        meta=asdict(phrase) if phrase else None)

    # --- pipeline hooks -----------------------------------------------------

    def segment(self, phrase: Phrase) -> None:
        self.count("segments_final" if phrase.is_final else "segments_draft")
        if phrase.is_final:
            self.expect_final(phrase)

    def expect_final(self, phrase: Phrase) -> None:
        """A final subtitle with this id should reach the screen."""
        with self._lock:
            self._finals.add(phrase.phrase_id)

    def waited(self, stage: str, seconds: float) -> None:
        self.sample(stage + "_wait_s", seconds)

    def dropped(self, stage: str, phrase: Phrase, reason: str) -> None:
        self.count(f"{stage}_{reason}")
        if phrase.is_final:
            self.count(f"{stage}_finals_dropped")
        self.record("drop", stage=stage, reason=reason, meta=asdict(phrase))

    def displayed(self, subtitle: Subtitle, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        phrase = subtitle.phrase
        kind = "final" if phrase.is_final else "draft"
        with self._lock:
            if self._closed:
                return
            self._counts["displayed_" + kind] += 1
            self._samples[f"display_{kind}_lag_s"].append(now - phrase.ended_at)
            if phrase.phrase_id not in self._first_shown:
                self._first_shown.add(phrase.phrase_id)
                self._samples["first_display_since_phrase_start_s"].append(now - phrase.started_at)
            if phrase.is_final:
                self._shown_finals.add(phrase.phrase_id)
            self.record("display", meta=asdict(phrase), lag_s=now - phrase.ended_at,
                        source_text=subtitle.source_text if phrase.is_final else None,
                        text=subtitle.text if phrase.is_final else None,
                        source_language=subtitle.source_language,
                        target_language=subtitle.target_language)

    # --- lifecycle ----------------------------------------------------------

    def start_processing(self) -> None:
        with self._lock:
            self._processing_started = time.monotonic()
        self._spawn(self._sample_process, 0.5)
        if self._gpu:
            self._spawn(self._sample_gpu, 1.0)

    def finish(self, outcome: str = "completed") -> None:
        with self._lock:
            if self._closed:
                return
            if self._processing_ended is None:
                self._processing_ended = time.monotonic()
                self._outcome = outcome
            self._stop.set()
            self._write_summary()

    def close(self, outcome: str = "interrupted") -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=2.5)
        with self._lock:
            if self._closed:
                return
            self.finish(outcome)
            self._closed = True
            self._file.close()

    # --- internals ----------------------------------------------------------

    def _spawn(self, sampler, period):
        def loop():
            state = {}
            while not self._stop.is_set():
                try:
                    sampler(state)
                except Exception as exc:
                    # Telemetry must never stop subtitles.
                    self.add_metadata(**{f"{sampler.__name__}_error": str(exc)})
                    return
                self._stop.wait(period)
        thread = threading.Thread(target=loop, daemon=True, name=sampler.__name__)
        self._threads.append(thread)
        thread.start()

    def _sample_process(self, state):
        now, cpu = time.monotonic(), time.process_time()
        if "time" in state:
            self.sample("cpu_percent_one_core", 100 * (cpu - state["cpu"]) / max(now - state["time"], 1e-9))
        state.update(time=now, cpu=cpu)
        rss = process_rss_bytes()
        if rss is not None:
            self.sample("rss_mb", rss / 1024 ** 2)

    def _sample_gpu(self, state):
        if "sampler" not in state:
            from .gpu import NvidiaSampler
            state["sampler"] = NvidiaSampler()
        samples = state["sampler"].sample()
        devices = {s["uuid"]: s["name"] for s in samples}
        if devices != self._metadata.get("gpu_devices"):
            self.add_metadata(gpu_devices=devices)
        for s in samples:
            if s["memory_used_mib"] is not None:
                self.sample(f"gpu_{s['uuid']}_memory_mib", s["memory_used_mib"])
            if s["utilization_percent"] is not None:
                self.sample(f"gpu_{s['uuid']}_utilization_percent", s["utilization_percent"])

    def _write_summary(self):
        processing = (None if self._processing_started is None
                      else self._processing_ended - self._processing_started)
        summary = {
            "schema_version": SCHEMA_VERSION, "outcome": self._outcome, "metadata": self._metadata,
            "processing_s": processing, "counts": dict(self._counts),
            "finals_not_displayed": len(self._finals - self._shown_finals),
            "stats": {name: distribution(values) for name, values in self._samples.items()},
            "notes": [
                "Display time is when the subtitle reached the UI thread.",
                "CPU percent: one core = 100%. RAM sampled every 0.5 s, GPU every 1 s via nvidia-smi.",
                "GPU memory and utilisation are device-wide, including other applications.",
                "finals_not_displayed includes empty recognition and dropped work; not a quality score.",
            ],
        }
        temporary = self.directory / "summary.tmp"
        temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.directory / "summary.json")
