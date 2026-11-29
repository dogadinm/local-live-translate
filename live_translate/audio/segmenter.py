"""Cut a continuous audio stream into phrases, with drafts while one is spoken."""
from collections import deque
from collections.abc import Callable, Iterator
import itertools

import numpy as np

from ..events import SAMPLE_RATE, AudioChunk, Phrase, Utterance
from ..profiles import SegmenterConfig
from .vad import Vad


def _samples(ms: int) -> int:
    return ms * SAMPLE_RATE // 1000


class Segmenter:
    """One capture stream in, Utterances out.

    While a phrase is spoken its growing audio is emitted as a draft every
    `draft_every_ms`; when a pause ends it, the whole phrase is emitted once
    more as final. After `target_ms` a short pause is enough to cut. At
    `max_ms` the phrase is cut at its least speech-like moment within the
    last `split_search_ms`, and the rest starts the next phrase, so a word is
    rarely split.
    Durations are rounded up to whole VAD frames.
    """

    def __init__(self, vad: Vad, config: SegmenterConfig = SegmenterConfig(), *,
                 phrase_ids: Iterator[int] | None = None, stream_id: str | None = None):
        self.vad = vad
        self.config = config
        self.vad.reset()
        self._ids = phrase_ids if phrase_ids is not None else itertools.count(1)
        self._frame = vad.frame_samples
        self._silence = _samples(config.silence_ms)
        self._short_pause = _samples(config.short_pause_ms)
        self._target = _samples(config.target_ms)
        self._max = _samples(config.max_ms)
        self._split_search = _samples(config.split_search_ms)
        self._min_speech = _samples(config.min_speech_ms)
        self._draft_every = _samples(config.draft_every_ms)
        self._min_draft = _samples(config.min_draft_ms)
        self._pre: deque[np.ndarray] = deque(maxlen=max(1, -(-_samples(config.pad_ms) // self._frame)))
        self._tail = np.zeros(0, dtype=np.float32)
        self._stream_id = stream_id
        self._origin: float | None = None
        self._consumed = 0        # samples fed to the VAD so far
        self._finished = False
        self._reset_phrase()

    def _reset_phrase(self):
        self._in_speech = False
        self._buf: list[np.ndarray] = []
        self._probs: list[float] = []   # VAD probability per buffered frame
        self._buf_samples = 0
        self._buf_start = 0       # stream sample index of the first buffered sample
        self._speech_samples = 0
        self._silence_run = 0
        self._since_draft = 0
        self._phrase_id = 0
        self._revision = 0

    # --- public -------------------------------------------------------------

    def push(self, chunk: AudioChunk) -> list[Utterance]:
        if self._finished:
            raise ValueError("Cannot push audio after finish()")
        if chunk.sample_rate != SAMPLE_RATE or chunk.samples.ndim != 1:
            raise ValueError("Expected mono audio at 16000 Hz")
        if self._stream_id is None:
            self._stream_id = chunk.stream_id
        elif chunk.stream_id != self._stream_id:
            raise ValueError("Use a new Segmenter for a new capture stream")
        if self._origin is None:
            self._origin = chunk.started_at
        self._tail = np.concatenate([self._tail, chunk.samples.astype(np.float32, copy=False)])
        out = []
        while len(self._tail) >= self._frame:
            frame, self._tail = self._tail[:self._frame], self._tail[self._frame:]
            item = self._feed(frame)
            if item is not None:
                out.append(item)
        return out

    def finish(self) -> list[Utterance]:
        """End of stream: finalize a phrase in progress, keeping the unframed tail."""
        if self._finished:
            return []
        self._finished = True
        if self._in_speech and len(self._tail):
            self._buf.append(self._tail)
            self._buf_samples += len(self._tail)
            self._consumed += len(self._tail)
        self._tail = np.zeros(0, dtype=np.float32)
        final = self._flush()
        return [final] if final is not None else []

    # --- internals ----------------------------------------------------------

    def _feed(self, frame: np.ndarray) -> Utterance | None:
        prob = self.vad(frame)
        start = self._consumed
        self._consumed += len(frame)
        cfg = self.config
        speech = prob >= (cfg.neg_threshold if self._in_speech else cfg.threshold)

        if not self._in_speech:
            if not speech:
                self._pre.append(frame)
                return None
            self._in_speech = True
            self._buf = list(self._pre)
            self._probs = [0.0] * len(self._buf)
            self._buf_samples = sum(len(f) for f in self._buf)
            self._buf_start = start - self._buf_samples
            self._pre.clear()
            self._phrase_id = next(self._ids)
            self._revision = 0

        self._buf.append(frame)
        self._probs.append(prob)
        self._buf_samples += len(frame)
        self._since_draft += len(frame)
        if speech:
            self._speech_samples += len(frame)
            self._silence_run = 0
        else:
            self._silence_run += len(frame)

        if (self._silence_run >= self._silence
                or (self._buf_samples >= self._target and self._silence_run >= self._short_pause)):
            return self._flush()
        if self._buf_samples >= self._max:
            return self._split()
        if (speech and self._draft_every and self._speech_samples >= self._min_draft
                and self._since_draft >= self._draft_every):
            self._since_draft = 0
            return self._emit(final=False)
        return None

    def _emit(self, final: bool) -> Utterance:
        self._revision += 1
        origin = self._origin or 0.0
        end = self._buf_start + self._buf_samples
        return Utterance(
            phrase=Phrase(self._phrase_id, self._revision, final,
                          origin + self._buf_start / SAMPLE_RATE, origin + end / SAMPLE_RATE),
            samples=np.concatenate(self._buf),
        )

    def _split(self) -> Utterance:
        """Phrase reached max_ms with no pause: cut where speech is weakest."""
        # Candidate cut points: ends of frames in the last split_search_ms.
        # The window trades quality for delay: the first part's final arrives
        # up to split_search_ms after its audio ended. A 3-frame mean ignores
        # single-frame dips inside a word.
        probs = np.asarray(self._probs)
        smooth = np.convolve(np.pad(probs, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        first = min(len(probs) - 1, max(1, len(probs) - self._split_search // self._frame))
        window = smooth[first:]
        cut = first + len(window) - 1 - int(np.argmin(window[::-1]))  # latest minimum
        head, tail = self._buf[:cut + 1], self._buf[cut + 1:]
        tail_probs = self._probs[cut + 1:]
        self._buf = head
        self._buf_samples = sum(len(f) for f in head)
        result = self._emit(final=True)
        # The remainder becomes the next phrase, already in speech.
        start = self._buf_start + self._buf_samples
        self._reset_phrase()
        self._in_speech = True
        self._phrase_id = next(self._ids)
        self._buf, self._probs = tail, tail_probs
        self._buf_samples = sum(len(f) for f in tail)
        self._buf_start = start
        neg = self.config.neg_threshold
        for f, p in zip(tail, tail_probs):
            if p >= neg:
                self._speech_samples += len(f)
                self._silence_run = 0
            else:
                self._silence_run += len(f)
        return result

    def _flush(self) -> Utterance | None:
        # Judge by voiced audio only, not pre-roll and trailing pause, so
        # clicks and notification blips are dropped.
        result = None
        if self._in_speech and self._speech_samples >= self._min_speech:
            result = self._emit(final=True)
        # Trailing pause frames were already part of this phrase; do not
        # reuse them as pre-roll for the next one.
        self._pre.clear()
        self._reset_phrase()
        return result


def segmenter_factory(make_vad: Callable[[], Vad], config: SegmenterConfig,
                      phrase_ids: Iterator[int]) -> Callable[[str], Segmenter]:
    """New Segmenter per stream, sharing one VAD and one phrase counter."""
    vad = make_vad()

    def create(stream_id: str) -> Segmenter:
        return Segmenter(vad, config, phrase_ids=phrase_ids, stream_id=stream_id)
    return create
