"""Audio in, subtitles out.

    capture ──► VAD + segmenter ──► Scheduler ──► recognize ──► translate ──► on_subtitle
                (ingest thread)     (one worker per device: cuda / cpu)

Every job carries the Settings snapshot it was created with. A job whose
snapshot is outdated is skipped; nothing ever changes language midway.
"""
import itertools
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial

from ..asr.base import Recognizer
from ..audio import vad as vad_module
from ..audio.segmenter import Segmenter, segmenter_factory
from ..audio.vad import Vad
from ..events import AudioChunk, AudioStreamEnded, Phrase, Recognition, Settings, Subtitle, Utterance
from ..mt.base import Translator
from ..profiles import Profile
from .scheduler import Job, Scheduler

RECOGNITION, TRANSLATION = "recognition", "translation"
DEPTH = {RECOGNITION: 1, TRANSLATION: 2}
CACHE_SIZE = 128
PROMPT_CHARS = 200


class Pipeline:
    def __init__(self, profile: Profile, recognizer: Recognizer, translator: Translator, *,
                 get_settings: Callable[[], Settings],
                 on_subtitle: Callable[[Subtitle], None],
                 on_detected: Callable[[str, Settings], None] | None = None,
                 on_finished: Callable[[], None] | None = None,
                 metrics=None, make_vad: Callable[[], Vad] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.profile = profile
        self.recognizer = recognizer
        self.translator = translator
        self.metrics = metrics
        self._get_settings = get_settings
        self._on_subtitle = on_subtitle
        self._on_detected = on_detected or (lambda language, settings: None)
        self._on_finished = on_finished or (lambda: None)
        self.scheduler = Scheduler(
            dict.fromkeys([recognizer.device, translator.device]),
            max_final_lag_s=profile.max_final_lag_s, max_draft_age_s=profile.max_draft_age_s,
            clock=clock, on_drop=self._dropped, on_start=self._started)
        self._new_segmenter = segmenter_factory(
            make_vad or (lambda: vad_module.create(profile.vad)), profile.segmenter, itertools.count(1))
        self._segmenter: Segmenter | None = None
        self._stream: str | None = None
        self._cache: OrderedDict = OrderedDict()   # touched only by the MT worker
        self._prompt = ""                          # touched only by the ASR worker
        self._unsupported_reported: set = set()

    # --- threads ------------------------------------------------------------

    def start_workers(self, stop: threading.Event, spawn: Callable[[str, Callable], None]) -> None:
        for lane in self.scheduler.lanes:
            spawn(f"Compute ({lane})", partial(self.scheduler.run_worker, lane, stop))

    # --- ingest -------------------------------------------------------------

    def ingest(self, event: AudioChunk | AudioStreamEnded) -> None:
        if isinstance(event, AudioStreamEnded):
            if self._segmenter is not None and (event.stream_id == self._stream or event.source_finished):
                self._finish_stream()
            if event.source_finished:
                self.scheduler.when_idle(self._on_finished)
            return
        if event.stream_id != self._stream:
            self._finish_stream()
            self._segmenter = self._new_segmenter(event.stream_id)
            self._stream = event.stream_id
        for utterance in self._segmenter.push(event):
            self._submit(utterance)

    def _finish_stream(self) -> None:
        if self._segmenter is not None:
            for utterance in self._segmenter.finish():
                self._submit(utterance)
        self._segmenter = None
        self._stream = None

    def _submit(self, utterance: Utterance) -> None:
        settings = self._get_settings()
        phrase = utterance.phrase
        if self.metrics:
            self.metrics.segment(phrase)
        run = partial(self._recognize, utterance, settings)
        if phrase.is_final:
            self.scheduler.submit_final(self.recognizer.device, RECOGNITION, DEPTH[RECOGNITION], phrase, run)
        else:
            self.scheduler.offer_draft(self.recognizer.device, RECOGNITION, DEPTH[RECOGNITION], phrase, run)

    # --- jobs ---------------------------------------------------------------

    def _current(self, stage: str, phrase: Phrase, settings: Settings) -> bool:
        if self._get_settings().version == settings.version:
            return True
        self._dropped(stage, phrase, "settings_changed")
        return False

    def _recognize(self, utterance: Utterance, settings: Settings) -> None:
        phrase = utterance.phrase
        if not self._current(RECOGNITION, phrase, settings):
            return
        prompt = self._prompt if self.profile.asr_context else None
        with self._measure(RECOGNITION, phrase):
            result = self.recognizer.recognize(
                utterance.samples, language=settings.source_language,
                target_language=settings.target_language, draft=not phrase.is_final, prompt=prompt)
        if not self._current(RECOGNITION, phrase, settings):
            return
        if result.detected_language:
            self._on_detected(result.detected_language, settings)
        if not result.text:
            if self.metrics:
                self.metrics.count("recognition_empty_" + ("final" if phrase.is_final else "draft"))
            return
        if phrase.is_final:
            self._prompt = result.text[-PROMPT_CHARS:]
            self.scheduler.submit_final(self.translator.device, TRANSLATION, DEPTH[TRANSLATION], phrase,
                                        partial(self._translate, phrase, settings, result))
        elif self.profile.translate_drafts:
            self.scheduler.offer_draft(self.translator.device, TRANSLATION, DEPTH[TRANSLATION], phrase,
                                       partial(self._translate, phrase, settings, result))
        else:
            self._emit(phrase, settings, result, None)

    def _translate(self, phrase: Phrase, settings: Settings, recognition: Recognition) -> None:
        if not self._current(TRANSLATION, phrase, settings):
            return
        source, target = recognition.language, settings.target_language
        if source == target:
            self._emit(phrase, settings, recognition, recognition.text)
            return
        if not self.translator.supports(source, target):
            if self.metrics:
                self.metrics.count("translation_unsupported")
            self._emit(phrase, settings, recognition, None)
            return
        key = (recognition.text, source, target)
        text = self._cache.get(key)
        if text is not None:
            self._cache.move_to_end(key)
            if self.metrics:
                self.metrics.count("translation_cache_hits")
        else:
            with self._measure(TRANSLATION, phrase):
                text = self.translator.translate(recognition.text, source, target)
            self._cache[key] = text
            if len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
        if self._current(TRANSLATION, phrase, settings):
            self._emit(phrase, settings, recognition, text or None)

    def _emit(self, phrase: Phrase, settings: Settings, recognition: Recognition, text: str | None) -> None:
        self._on_subtitle(Subtitle(phrase=phrase, settings_version=settings.version,
                                   source_text=recognition.text, source_language=recognition.language,
                                   text=text, target_language=settings.target_language))

    # --- bookkeeping --------------------------------------------------------

    def _measure(self, stage: str, phrase: Phrase):
        return self.metrics.measure(stage, phrase) if self.metrics else nullcontext()

    def _started(self, job: Job, waited: float) -> None:
        if self.metrics:
            self.metrics.waited(job.stage, waited)

    def _dropped(self, stage: str, phrase: Phrase, reason: str) -> None:
        if self.metrics:
            self.metrics.dropped(stage, phrase, reason)
        if phrase.is_final and reason == "expired":
            print(f"[overload] {stage}: skipped phrase {phrase.phrase_id}, it waited too long")
