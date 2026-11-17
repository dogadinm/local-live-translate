"""Data passed between stages. Published audio arrays must not be mutated.

Times are seconds on the capture stream's monotonic clock (origin + sample
offset), so they describe the audio, not when a model finished with it.
"""
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000


@dataclass(frozen=True, slots=True)
class AudioChunk:
    stream_id: str
    started_at: float
    sample_rate: int
    samples: np.ndarray


@dataclass(frozen=True, slots=True)
class AudioStreamEnded:
    """Ordered boundary; source_finished means no more audio will ever come."""
    stream_id: str
    reason: str = "eof"
    source_finished: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class Settings:
    """Language options; every job carries the snapshot it was created with."""
    source_language: str | None = None
    target_language: str = "ru"
    version: int = 0


@dataclass(frozen=True, slots=True)
class Phrase:
    """Identity of one revision of one spoken phrase.

    phrase_id grows across capture streams, so "newer" is a plain comparison.
    Drafts are revisions of a phrase still being spoken; the final one is cut
    on a pause and replaces them.
    """
    phrase_id: int
    revision: int
    is_final: bool
    started_at: float
    ended_at: float

    def supersedes(self, other: "Phrase") -> bool:
        if self.phrase_id != other.phrase_id:
            return self.phrase_id > other.phrase_id
        if self.is_final != other.is_final:
            return self.is_final
        return self.revision > other.revision


@dataclass(frozen=True, slots=True)
class Utterance:
    phrase: Phrase
    samples: np.ndarray  # mono float32 at SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class Word:
    """One recognised word. Text keeps Whisper's leading space and punctuation."""
    start: float
    end: float
    text: str


@dataclass(frozen=True, slots=True)
class Recognition:
    text: str
    language: str | None           # language of `text`
    detected_language: str | None  # language of the audio
    words: tuple[Word, ...] = ()   # only when asked for; times relative to the audio start


@dataclass(frozen=True, slots=True)
class Subtitle:
    phrase: Phrase
    settings_version: int
    source_text: str
    source_language: str | None
    text: str | None  # None: no translation for this revision, show source_text
    target_language: str
