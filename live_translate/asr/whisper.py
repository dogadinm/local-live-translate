"""Whisper through faster-whisper (CTranslate2)."""
import numpy as np

from .. import devices
from ..events import SAMPLE_RATE, Recognition, Word


def can_translate(model: str) -> bool:
    """Whether this Whisper model was trained on the speech-translation task.

    large-v3-turbo is a pruned large-v3 retrained on transcription alone, and
    the distil models are English-only. Asked to translate, they silently
    transcribe instead, which looks like working code returning untranslated text.
    """
    name = model.lower()
    return not (name.endswith(".en") or "turbo" in name or "distil" in name)


class WhisperRecognizer:
    """Every call encodes a fixed 30 s window, however short the audio is.

    That is why drafts are expensive and why the scheduler only runs them in
    spare time. Our own VAD already trimmed the audio, so Whisper's is off.
    """

    def __init__(self, model: str = "large-v3-turbo", device: str = "auto",
                 compute_type: str = "auto", beam_size: int = 2, draft_beam_size: int = 1,
                 cpu_threads: int = 0):
        from faster_whisper import WhisperModel

        self.device = devices.resolve(device)
        self.compute_type = devices.resolve_compute_type(self.device, compute_type)
        self.model_name = model
        self.beam_size = beam_size
        self.draft_beam_size = draft_beam_size
        print(f"[asr] loading whisper {model} on {self.device} ({self.compute_type})")
        self.model = WhisperModel(model, device=self.device, compute_type=self.compute_type,
                                  cpu_threads=cpu_threads)
        self._can_translate = can_translate(model)

    def describe(self) -> dict:
        return {"engine": "faster-whisper", "model": self.model_name, "device": self.device,
                "compute_type": self.compute_type, "beam_size": self.beam_size,
                "draft_beam_size": self.draft_beam_size}

    def warmup(self) -> None:
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        for draft in (True, False):
            self.recognize(silence, language="en", target_language="ru", draft=draft)

    def recognize(self, samples: np.ndarray, *, language: str | None, target_language: str,
                  draft: bool, prompt: str | None = None, words: bool = False) -> Recognition:
        task = "translate" if target_language == "en" and self._can_translate else "transcribe"
        segments, info = self.model.transcribe(
            samples,
            task=task,
            language=language,
            beam_size=self.draft_beam_size if draft else self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
            # Keep timestamp decoding: without it Whisper often stops after the
            # first sentence of a multi-sentence chunk (measured: WER 3% -> 12%).
            without_timestamps=False,
            word_timestamps=words,
            initial_prompt=prompt or None,
        )
        # The generator is lazy: decoding happens while iterating.
        segments = list(segments)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        word_list = tuple(Word(w.start, w.end, w.word) for segment in segments
                          for w in (segment.words or ()))
        detected = language or info.language
        return Recognition(text=text, language="en" if task == "translate" else detected,
                           detected_language=detected, words=word_list)


def from_profile(profile) -> WhisperRecognizer:
    return WhisperRecognizer(model=profile.asr_model, device=profile.asr_device,
                             compute_type=profile.asr_compute_type, beam_size=profile.asr_beam,
                             draft_beam_size=profile.asr_draft_beam, cpu_threads=profile.asr_cpu_threads)
