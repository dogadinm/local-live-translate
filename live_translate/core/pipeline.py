"""Audio in, subtitles out. Two ways to get from one to the other:

phrases  VAD cuts the audio into phrases; each phrase is recognised (drafts
         while it is spoken, a final after the pause) and translated whole.
stream   Whisper re-reads a growing buffer; words two passes agree on are
         confirmed, assembled into sentences, and each sentence is
         translated once. See StreamPipeline.

Both share the scheduler, translation, caching and output. Every job carries
the Settings snapshot it was created with; an outdated job is skipped, and
nothing ever changes language midway.
"""
import itertools
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial

import numpy as np

from ..asr.base import Recognizer
from ..audio.segmenter import Segmenter, segmenter_factory
from ..audio.vad import SileroVad, Vad
from ..events import (SAMPLE_RATE, AudioChunk, AudioStreamEnded, Phrase, Recognition, Settings,
                      Subtitle, Utterance, Word)
from ..mt.base import Translator
from ..profiles import Profile
from ..text.agreement import LocalAgreement
from ..text.sentences import SentenceAssembler, join_words
from .scheduler import Job, Scheduler

RECOGNITION, TRANSLATION = "recognition", "translation"
DRAFT_TRANSLATION = "draft_translation"   # drafts, when a separate translator does them
DEPTH = {RECOGNITION: 1, TRANSLATION: 2}
CACHE_SIZE = 128
PROMPT_CHARS = 200


class BasePipeline:
    def __init__(self, profile: Profile, recognizer: Recognizer, translator: Translator, *,
                 get_settings: Callable[[], Settings],
                 on_subtitle: Callable[[Subtitle], None],
                 on_detected: Callable[[str, Settings], None] | None = None,
                 on_finished: Callable[[], None] | None = None,
                 metrics=None, make_vad: Callable[[], Vad] | None = None,
                 draft_translator: Translator | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.profile = profile
        self.recognizer = recognizer
        self.translator = translator
        # Drafts may go to a cheaper translator (often on another lane, so
        # they never wait behind recognition or finals). Finals never do.
        self.draft_translator = draft_translator or translator
        self.metrics = metrics
        self._get_settings = get_settings
        self._on_subtitle = on_subtitle
        self._on_detected = on_detected or (lambda language, settings: None)
        self._on_finished = on_finished or (lambda: None)
        self._make_vad = make_vad or SileroVad
        self.scheduler = Scheduler(
            dict.fromkeys([recognizer.device, translator.device, self.draft_translator.device]),
            max_final_lag_s=profile.max_final_lag_s, max_draft_age_s=profile.max_draft_age_s,
            clock=clock, on_drop=self._dropped, on_start=self._started)
        self._cache: OrderedDict = OrderedDict()   # MT workers of up to two lanes
        self._cache_lock = threading.Lock()

    def start_workers(self, stop: threading.Event, spawn: Callable[[str, Callable], None]) -> None:
        for lane in self.scheduler.lanes:
            spawn(f"Compute ({lane})", partial(self.scheduler.run_worker, lane, stop))

    def ingest(self, event: AudioChunk | AudioStreamEnded) -> None:
        raise NotImplementedError

    # --- translation (shared) -----------------------------------------------

    def _translator_for(self, phrase: Phrase, source: str | None, target: str) -> Translator:
        """Finals: the main translator. Drafts: the cheap one if it knows the pair
        (OPUS-MT has one pair per model), otherwise the main one."""
        if phrase.is_final or not self.draft_translator.supports(source, target):
            return self.translator
        return self.draft_translator

    def _submit_translation(self, phrase: Phrase, settings: Settings, recognition: Recognition) -> None:
        translator = self._translator_for(phrase, recognition.language, settings.target_language)
        run = partial(self._translate, phrase, settings, recognition, translator)
        if phrase.is_final:
            self.scheduler.submit_final(translator.device, TRANSLATION, DEPTH[TRANSLATION], phrase, run)
        else:
            # Same stage name for the scheduler even on another translator:
            # a final translation must still supersede the waiting draft.
            # (A draft finishing after its final is ignored by the display.)
            self.scheduler.offer_draft(translator.device, TRANSLATION, DEPTH[TRANSLATION], phrase, run)

    def _translate(self, phrase: Phrase, settings: Settings, recognition: Recognition,
                   translator: Translator) -> None:
        stage = TRANSLATION if translator is self.translator else DRAFT_TRANSLATION
        if not self._current(stage, phrase, settings):
            return
        source, target = recognition.language, settings.target_language
        if source == target:
            self._emit(phrase, settings, recognition, recognition.text)
            return
        if not translator.supports(source, target):
            if self.metrics:
                self.metrics.count(stage + "_unsupported")
            self._emit(phrase, settings, recognition, None)
            return
        # Per translator: a final must not reuse the draft model's wording.
        key = (stage, recognition.text, source, target)
        with self._cache_lock:
            text = self._cache.get(key)
            if text is not None:
                self._cache.move_to_end(key)
        if text is not None:
            if self.metrics:
                self.metrics.count(stage + "_cache_hits")
        else:
            with self._measure(stage, phrase):
                text = translator.translate(recognition.text, source, target)
            with self._cache_lock:
                self._cache[key] = text
                if len(self._cache) > CACHE_SIZE:
                    self._cache.popitem(last=False)
        if self._current(stage, phrase, settings):
            self._emit(phrase, settings, recognition, text or None)

    def _emit(self, phrase: Phrase, settings: Settings, recognition: Recognition, text: str | None) -> None:
        self._on_subtitle(Subtitle(phrase=phrase, settings_version=settings.version,
                                   source_text=recognition.text, source_language=recognition.language,
                                   text=text, target_language=settings.target_language))

    # --- bookkeeping --------------------------------------------------------

    def _current(self, stage: str, phrase: Phrase, settings: Settings) -> bool:
        if self._get_settings().version == settings.version:
            return True
        self._dropped(stage, phrase, "settings_changed")
        return False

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


class PhrasePipeline(BasePipeline):
    """VAD phrases -> recognise each (drafts + final) -> translate each."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._new_segmenter = segmenter_factory(self._make_vad, self.profile.segmenter, itertools.count(1))
        self._segmenter: Segmenter | None = None
        self._stream: str | None = None
        self._prompt = ""   # touched only by the ASR worker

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
            self._submit_translation(phrase, settings, result)
        elif self.profile.translate_drafts:
            self._submit_translation(phrase, settings, result)
        else:
            self._emit(phrase, settings, result, None)


class _Utterance:
    """Audio of one stretch of speech, shared by the ingest and ASR threads.

    The ingest thread appends; the ASR worker reads snapshots and drops audio
    that is already confirmed. Positions are absolute stream sample indexes.
    """

    def __init__(self, utterance_id: int, start: int, settings: Settings):
        self.id = utterance_id
        self.settings = settings
        self.agreement = LocalAgreement()
        self.revision = 0
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._start = start
        self._samples = 0

    def append(self, frame: np.ndarray) -> None:
        with self._lock:
            self._chunks.append(frame)
            self._samples += len(frame)

    def snapshot(self) -> tuple[np.ndarray, int]:
        with self._lock:
            if len(self._chunks) > 1:
                self._chunks = [np.concatenate(self._chunks)]
            audio = self._chunks[0] if self._chunks else np.zeros(0, dtype=np.float32)
            return audio, self._start

    def end(self) -> int:
        with self._lock:
            return self._start + self._samples

    def trim(self, position: int) -> None:
        """Drop audio before an absolute sample position."""
        with self._lock:
            drop = min(max(0, position - self._start), self._samples)
            if not drop:
                return
            audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
            self._chunks = [audio[drop:]]
            self._start += drop
            self._samples -= drop


class StreamPipeline(BasePipeline):
    """Confirmed words -> sentences -> one translation per sentence.

    Ingest thread: VAD gates speech into utterances. While one goes on, an
    update pass over its buffer is offered every `update_ms` (a draft: only
    the newest waits, it runs in spare time). A pause of `silence_ms` ends
    the utterance with a final pass that confirms everything it hears.

    ASR worker: LocalAgreement confirms words; SentenceAssembler turns them
    into sentences; each sentence becomes a final translation job and the
    audio up to it is dropped, so the buffer stays about a sentence long.
    Unconfirmed words and the open sentence are shown as a draft.

    Phrase ids: recognition jobs are numbered per utterance, subtitles per
    sentence. A draft carries the id its sentence will get when it completes,
    so the final lands on the same line.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        seg, cfg = self.profile.segmenter, self.profile.stream
        self._seg, self._cfg = seg, cfg
        self._vad = self._make_vad()
        self._frame = self._vad.frame_samples
        self._pad_frames = max(1, -(-seg.pad_ms * SAMPLE_RATE // 1000 // self._frame))
        self._silence = cfg.silence_ms * SAMPLE_RATE // 1000
        self._update = cfg.update_ms * SAMPLE_RATE // 1000
        self._min_update = cfg.min_update_ms * SAMPLE_RATE // 1000
        self._min_speech = seg.min_speech_ms * SAMPLE_RATE // 1000
        self._max_buffer = cfg.max_buffer_ms * SAMPLE_RATE // 1000
        self._force_commit = cfg.force_commit_ms * SAMPLE_RATE // 1000
        self._utterance_ids = itertools.count(1)
        # ingest-thread state
        self._stream: str | None = None
        self._origin = 0.0
        self._consumed = 0
        self._tail = np.zeros(0, dtype=np.float32)
        self._pre: list[np.ndarray] = []
        self._current_utterance: _Utterance | None = None
        self._speech_samples = 0
        self._silence_run = 0
        self._since_update = 0
        # ASR-worker state
        self._assembler = SentenceAssembler(cfg.min_sentence_words, cfg.max_sentence_words)
        self._history: list[Word] = []   # confirmed words, for the prompt
        self._sentence_ids = itertools.count(1)
        self._open_sentence = next(self._sentence_ids)
        self._draft_revision = 0
        self._sentence_language: str | None = None
        self._worker_settings = self._get_settings()

    # --- ingest thread ------------------------------------------------------

    def ingest(self, event: AudioChunk | AudioStreamEnded) -> None:
        if isinstance(event, AudioStreamEnded):
            if event.stream_id == self._stream or event.source_finished:
                self._end_utterance()
                self._stream = None
            if event.source_finished:
                self.scheduler.when_idle(self._on_finished)
            return
        if event.stream_id != self._stream:
            self._end_utterance()
            self._stream = event.stream_id
            self._origin = event.started_at
            self._consumed = 0
            self._tail = np.zeros(0, dtype=np.float32)
            self._pre = []
            self._vad.reset()
        self._tail = np.concatenate([self._tail, event.samples.astype(np.float32, copy=False)])
        while len(self._tail) >= self._frame:
            frame, self._tail = self._tail[:self._frame], self._tail[self._frame:]
            self._feed(frame)

    def _feed(self, frame: np.ndarray) -> None:
        prob = self._vad(frame)
        self._consumed += len(frame)
        utterance = self._current_utterance
        if utterance is not None:
            settings = self._get_settings()
            if settings.version != utterance.settings.version:
                utterance = self._current_utterance = self._restart(utterance, settings)
        speech = prob >= (self._seg.neg_threshold if utterance else self._seg.threshold)
        if utterance is None:
            if not speech:
                self._pre = (self._pre + [frame])[-self._pad_frames:]
                return
            start = self._consumed - len(frame) - sum(len(f) for f in self._pre)
            utterance = self._current_utterance = _Utterance(next(self._utterance_ids), start,
                                                             self._get_settings())
            for f in self._pre:
                utterance.append(f)
            self._pre = []
            self._speech_samples = self._silence_run = self._since_update = 0
        utterance.append(frame)
        self._since_update += len(frame)
        if speech:
            self._speech_samples += len(frame)
            self._silence_run = 0
        else:
            self._silence_run += len(frame)
        if self._silence_run >= self._silence:
            self._end_utterance()
        elif self._speech_samples >= self._min_update and self._since_update >= self._update:
            self._since_update = 0
            phrase = self._job_phrase(utterance, final=False)
            if self.metrics:
                self.metrics.count("stream_updates_offered")
            self.scheduler.offer_draft(self.recognizer.device, RECOGNITION, DEPTH[RECOGNITION], phrase,
                                       partial(self._recognize, utterance, final=False))

    def _restart(self, old: _Utterance, settings: Settings) -> _Utterance:
        """Languages changed mid-speech: same audio, new settings, fresh agreement.

        The old utterance's jobs are now obsolete and get skipped; keeping its
        unconfirmed audio means the sentence being spoken is not lost.
        """
        audio, start = old.snapshot()
        new = _Utterance(next(self._utterance_ids), start, settings)
        if len(audio):
            new.append(audio.copy())
        self._since_update = self._update  # offer a pass with the new settings right away
        return new

    def _end_utterance(self) -> None:
        utterance, self._current_utterance = self._current_utterance, None
        if utterance is not None and self._tail.size and self._silence_run == 0:
            utterance.append(self._tail)  # end of stream mid-word: keep the unframed tail
            self._consumed += len(self._tail)
            self._tail = np.zeros(0, dtype=np.float32)
        if utterance is None or self._speech_samples < self._min_speech:
            return
        if self.metrics:
            self.metrics.count("segments_final")
        self.scheduler.submit_final(self.recognizer.device, RECOGNITION, DEPTH[RECOGNITION],
                                    self._job_phrase(utterance, final=True),
                                    partial(self._recognize, utterance, final=True))

    def _job_phrase(self, utterance: _Utterance, final: bool) -> Phrase:
        _, start = utterance.snapshot()
        utterance.revision += 1
        return Phrase(utterance.id, utterance.revision, final,
                      self._time(start), self._time(utterance.end()))

    def _time(self, position: int) -> float:
        return self._origin + position / SAMPLE_RATE

    # --- ASR worker ---------------------------------------------------------

    def _recognize(self, utterance: _Utterance, final: bool) -> None:
        settings = utterance.settings
        audio, start = utterance.snapshot()
        job = Phrase(utterance.id, utterance.revision, final, self._time(start), self._time(start + len(audio)))
        if not self._current(RECOGNITION, job, settings):
            return
        if settings.version != self._worker_settings.version:
            self._settings_changed(settings)
        if len(audio):
            offset = self._time(start)
            with self._measure(RECOGNITION, job):
                result = self.recognizer.recognize(
                    audio, language=settings.source_language, target_language=settings.target_language,
                    draft=False, prompt=self._prompt_before(offset), words=True)
            if not self._current(RECOGNITION, job, settings):
                return
            if result.detected_language:
                self._on_detected(result.detected_language, settings)
            words = [Word(offset + w.start, offset + w.end, w.text) for w in result.words]
            language = result.language
        else:
            words, language = [], settings.source_language
        agreement = utterance.agreement
        # Confirmation trims the buffer, so a buffer this long means passes
        # keep disagreeing: take this pass as it is rather than wait forever.
        too_long = len(audio) >= self._force_commit
        confirmed = agreement.commit_all(words) if final or too_long else agreement.insert(words)
        if too_long and self.metrics:
            self.metrics.count("stream_forced_commits")
        self._history.extend(confirmed)
        del self._history[:-200]
        if confirmed:
            self._sentence_language = language
        sentences = self._assembler.add(confirmed)
        if final:
            sentences += self._assembler.flush()
        for sentence in sentences:
            self._submit_sentence(sentence, settings)
        if final and not sentences and self._draft_revision:
            self._close_draft(settings, job)
        # Keep the buffer short: drop audio that no later pass needs.
        if final:
            pass
        elif too_long and words:
            utterance.trim(self._position(words[-1].end))
        elif sentences:
            utterance.trim(self._position(sentences[-1][-1].end))
        elif len(audio) >= self._max_buffer and agreement.committed:
            utterance.trim(self._position(agreement.committed[-1].end))
        if not final:
            self._show_draft(agreement.tentative, settings, language, job.ended_at)

    def _settings_changed(self, settings: Settings) -> None:
        """First pass under new settings: drop sentence state built under the old ones.

        Unfinished words are re-heard from the restarted utterance's audio.
        The prompt stays useful unless the spoken language itself changed.
        """
        if settings.source_language != self._worker_settings.source_language:
            self._history = []
        self._worker_settings = settings
        self._assembler = SentenceAssembler(self._cfg.min_sentence_words, self._cfg.max_sentence_words)
        self._open_sentence = next(self._sentence_ids)
        self._draft_revision = 0
        self._sentence_language = None

    def _position(self, time_s: float) -> int:
        return int(round((time_s - self._origin) * SAMPLE_RATE))

    def _prompt_before(self, time_s: float) -> str | None:
        """Confirmed text whose audio is no longer in the buffer."""
        if not self._cfg.prompt_chars:
            return None
        words = [w for w in self._history[-200:] if w.end <= time_s]
        return join_words(words)[-self._cfg.prompt_chars:] or None

    def _submit_sentence(self, words: list[Word], settings: Settings) -> None:
        phrase = Phrase(self._open_sentence, self._draft_revision + 1, True, words[0].start, words[-1].end)
        self._open_sentence = next(self._sentence_ids)
        self._draft_revision = 0
        recognition = Recognition(join_words(words), self._sentence_language, self._sentence_language)
        if self.metrics:
            self.metrics.expect_final(phrase)
        self._submit_translation(phrase, settings, recognition)

    def _close_draft(self, settings: Settings, job: Phrase) -> None:
        """The utterance ended and its last draft words did not survive: clear the line."""
        phrase = Phrase(self._open_sentence, self._draft_revision + 1, True, job.started_at, job.ended_at)
        self._open_sentence = next(self._sentence_ids)
        self._draft_revision = 0
        empty = Recognition("", self._sentence_language, self._sentence_language)
        self._emit(phrase, settings, empty, "")

    def _show_draft(self, tentative: list[Word], settings: Settings, language: str | None,
                    ended_at: float) -> None:
        words = self._assembler.pending + tentative
        if not words:
            return
        self._draft_revision += 1
        phrase = Phrase(self._open_sentence, self._draft_revision, False, words[0].start, ended_at)
        recognition = Recognition(join_words(words), language, language)
        if self.profile.translate_drafts:
            self._submit_translation(phrase, settings, recognition)
        else:
            self._emit(phrase, settings, recognition, None)


def create_pipeline(profile: Profile, *args, **kwargs) -> BasePipeline:
    cls = StreamPipeline if profile.mode == "stream" else PhrasePipeline
    return cls(profile, *args, **kwargs)
