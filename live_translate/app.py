"""Lifecycle: load models, warm up, run threads, change languages, stop."""
import queue
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from typing import Protocol

from .asr.base import Recognizer
from .audio.base import AudioSource
from .core.pipeline import BasePipeline, create_pipeline
from .events import AudioStreamEnded, Settings, Subtitle
from .languages import flores
from .mt.base import Translator
from .profiles import Profile


class Output(Protocol):
    on_source_change: Callable[[str | None], None]
    on_target_change: Callable[[str], None]
    on_close: Callable[[], None]

    def show(self, subtitle: Subtitle) -> None: ...
    def status(self, message: str, error: bool = False) -> None: ...
    def detected(self, language: str) -> None: ...
    def clear(self) -> None: ...
    def finished(self) -> None: ...
    def run(self) -> None: ...
    def close(self) -> None: ...


class App:
    def __init__(self, profile: Profile, source: AudioSource, output: Output, settings: Settings, *,
                 recognizer_factory: Callable[[], Recognizer],
                 translator_factory: Callable[[], Translator],
                 draft_translator_factory: Callable[[], Translator | None] | None = None,
                 metrics=None, warmup: bool = True, make_vad: Callable | None = None,
                 sinks: list | None = None):
        self.profile = profile
        self.source = source
        self.output = output
        self.sinks = list(sinks or [])  # SubtitleSink: .srt file, OBS page, ...
        self._failed_sinks: set[str] = set()
        self.metrics = metrics
        self.warmup = warmup
        self._make_vad = make_vad  # None: Silero. Tests pass a deterministic stand-in.
        self._recognizer_factory = recognizer_factory
        self._translator_factory = translator_factory
        self._draft_translator_factory = draft_translator_factory
        self._settings = settings
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.pipeline: BasePipeline | None = None
        self._engines: list = []  # loaded models; closed on stop
        self.completed = threading.Event()
        output.on_source_change = self.set_source_language
        output.on_target_change = self.set_target_language
        output.on_close = self.stop

    # --- settings -----------------------------------------------------------

    def settings(self) -> Settings:
        with self._lock:
            return self._settings

    def set_source_language(self, iso: str | None) -> None:
        if iso is not None and flores(iso) is None:
            raise ValueError(f"Unsupported source language: {iso}")
        self._change(source_language=iso)

    def set_target_language(self, iso: str) -> None:
        if flores(iso) is None:
            raise ValueError(f"Unsupported target language: {iso}")
        self._change(target_language=iso)

    def _change(self, **changes) -> None:
        with self._lock:
            if self._stop.is_set() or all(getattr(self._settings, k) == v for k, v in changes.items()):
                return
            self._settings = replace(self._settings, **changes, version=self._settings.version + 1)
        if self.metrics:
            self.metrics.count("settings_changes")
        if self.pipeline is not None:
            self.pipeline.scheduler.clear("settings_changed")
        self.output.clear()
        self._to_sinks("clear")

    # --- lifecycle ----------------------------------------------------------

    def run(self) -> None:
        try:
            self._spawn("Startup", self._start)
            self.output.run()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        self.source.stop()
        if self.pipeline is not None:
            self.pipeline.scheduler.close()
        deadline = time.monotonic() + 1.0
        for thread in list(self._threads):
            if thread is not threading.current_thread():
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if self.metrics:
            self.metrics.close()
        self._to_sinks("close")
        for engine in self._engines:  # e.g. stop a llama-server child process
            close = getattr(engine, "close", None)
            if close is not None:
                try:
                    close()
                except Exception as exc:
                    print(f"[engine] close failed: {exc}")

    def _start(self) -> None:
        self.output.status("Loading speech recognition…")
        with self._measure("load_recognition"):
            recognizer = self._recognizer_factory()
        self._engines.append(recognizer)
        if self._stop.is_set():
            return
        self.output.status("Loading translation…")
        with self._measure("load_translation"):
            translator = self._translator_factory()
        self._engines.append(translator)
        draft_translator = None
        if self._draft_translator_factory is not None and not self._stop.is_set():
            self.output.status("Loading draft translation…")
            try:
                with self._measure("load_draft_translation"):
                    draft_translator = self._draft_translator_factory()
            except RuntimeError as exc:  # e.g. model not downloaded: drafts are optional
                print(f"[mt] draft translator not loaded, drafts use the main one: {exc}")
            if draft_translator is not None:
                self._engines.append(draft_translator)
        if self.metrics:
            self.metrics.add_metadata(recognizer=recognizer.describe(), translator=translator.describe(),
                                      draft_translator=draft_translator.describe() if draft_translator else None)
        if self.warmup:
            engines = [("speech recognition", "warmup_recognition", recognizer),
                       ("translation", "warmup_translation", translator)]
            if draft_translator is not None:
                engines.append(("draft translation", "warmup_draft_translation", draft_translator))
            for label, stage, engine in engines:
                if self._stop.is_set():
                    return
                self.output.status(f"Warming up {label}…")
                with self._measure(stage):
                    engine.warmup()
        self.pipeline = create_pipeline(self.profile, recognizer, translator, get_settings=self.settings,
                                        on_subtitle=self._show, on_detected=self._detected,
                                        on_finished=self._finished, metrics=self.metrics,
                                        make_vad=self._make_vad, draft_translator=draft_translator)
        if self._stop.is_set():
            return
        self.output.status("Listening…")
        if self.metrics:
            self.metrics.start_processing()
        self.pipeline.start_workers(self._stop, self._spawn)
        self._spawn("Ingest", self._ingest)
        self._to_sinks("start", time.monotonic())  # sources use the monotonic clock too
        self.source.start()

    def _ingest(self) -> None:
        assert self.pipeline is not None
        queue_ = self.source.queue
        while not self._stop.is_set():
            try:
                event = queue_.get(timeout=0.1)
            except queue.Empty:
                continue
            if isinstance(event, AudioStreamEnded) and event.error:
                if event.source_finished:
                    raise RuntimeError(f"Audio source: {event.error}")
                self.output.status(f"Audio source: {event.error}. Reconnecting…", error=True)
            self.pipeline.ingest(event)
            if isinstance(event, AudioStreamEnded) and event.source_finished:
                return

    # --- callbacks from workers ---------------------------------------------

    def _show(self, subtitle: Subtitle) -> None:
        if subtitle.settings_version != self.settings().version or self._stop.is_set():
            return
        if self.metrics:
            self.metrics.displayed(subtitle)
        self.output.show(subtitle)
        self._to_sinks("show", subtitle)

    def _detected(self, language: str, settings: Settings) -> None:
        if settings.source_language is None and settings.version == self.settings().version:
            self.output.detected(language)

    def _finished(self) -> None:
        if self._stop.is_set():
            return
        self.output.status("Finished — all phrases processed")
        if self.metrics:
            self.metrics.finish("completed")
            print(f"[metrics] saved to {self.metrics.directory / 'summary.json'}")
        self.completed.set()
        self.output.finished()

    def _fail(self, stage: str, exc: BaseException) -> None:
        if self._stop.is_set():
            return
        print(f"[error] {stage}: {exc}")
        if self.metrics:
            self.metrics.record("error", stage=stage, message=str(exc))
            self.metrics.finish("error")
        self.output.status(f"{stage}: {exc}", error=True)
        self._stop.set()
        self.source.stop()
        if self.pipeline is not None:
            self.pipeline.scheduler.close()
        self.output.finished()

    # --- helpers ------------------------------------------------------------

    def _to_sinks(self, method: str, *args) -> None:
        """Extra outputs never stop subtitles: report a failing sink once, keep going."""
        for sink in self.sinks:
            try:
                getattr(sink, method)(*args)
            except Exception as exc:
                if sink.name not in self._failed_sinks:
                    self._failed_sinks.add(sink.name)
                    print(f"[{sink.name}] {method} failed: {exc}")
                    if method != "close":
                        self.output.status(f"{sink.name}: {exc}", error=True)

    def _measure(self, stage: str):
        return self.metrics.measure(stage) if self.metrics else nullcontext()

    def _spawn(self, name: str, target: Callable[[], None]) -> None:
        def guarded():
            try:
                target()
            except Exception as exc:
                self._fail(name, exc)
        thread = threading.Thread(target=guarded, name=name, daemon=True)
        self._threads.append(thread)
        thread.start()
