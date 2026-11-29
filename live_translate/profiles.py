"""Hardware profiles: one pipeline, different models and budgets.

A profile is the only place that knows which models a machine can afford.
Everything else reads its fields. Override any field from the command line
with `--set field=value` (nested: `--set segmenter.silence_ms=500`).
"""
from dataclasses import dataclass, field, fields, is_dataclass, replace


@dataclass(frozen=True, slots=True)
class SegmenterConfig:
    threshold: float = 0.5        # VAD probability that starts speech
    neg_threshold: float = 0.35   # ...and that keeps it going (hysteresis)
    silence_ms: int = 400         # pause that ends a phrase
    short_pause_ms: int = 150     # after target_ms, a shorter pause is enough
    target_ms: int = 6000
    max_ms: int = 8000            # forced cut, at the weakest moment of...
    split_search_ms: int = 4000   # ...the last this-many ms (also its worst-case final delay)
    min_speech_ms: int = 250      # shorter bursts are clicks, not speech
    pad_ms: int = 200             # pre-roll so the first syllable survives
    draft_every_ms: int = 800     # 0 disables drafts
    min_draft_ms: int = 1000      # no drafts for the first second of a phrase

    def __post_init__(self):
        if not (0 < self.neg_threshold <= self.threshold < 1):
            raise ValueError("Need 0 < neg_threshold <= threshold < 1")
        if min(self.silence_ms, self.short_pause_ms, self.target_ms, self.max_ms) <= 0:
            raise ValueError("Segmenter durations must be positive")
        if self.short_pause_ms > self.silence_ms or self.target_ms > self.max_ms:
            raise ValueError("Need short_pause_ms <= silence_ms and target_ms <= max_ms")
        if min(self.min_speech_ms, self.pad_ms, self.draft_every_ms, self.min_draft_ms) < 0:
            raise ValueError("Segmenter durations must not be negative")
        if not 0 < self.split_search_ms < self.max_ms:
            raise ValueError("Need 0 < split_search_ms < max_ms")


@dataclass(frozen=True, slots=True)
class StreamConfig:
    """mode=stream: re-read a growing buffer, confirm words, translate sentences.

    VAD thresholds, pre-roll and min_speech_ms come from SegmenterConfig.
    """
    update_ms: int = 1000         # re-recognise the buffer this often while speech goes on
    min_update_ms: int = 1000     # first pass after this much speech
    silence_ms: int = 600         # pause that ends an utterance: everything heard is final
    max_buffer_ms: int = 15000    # longer: drop audio up to the last confirmed word
    force_commit_ms: int = 20000  # longer with nothing confirmed: take the pass as final
    min_sentence_words: int = 3   # shorter sentences join the next one
    max_sentence_words: int = 30  # longer runs are cut (after a comma if possible)
    prompt_chars: int = 200       # confirmed text before the buffer, as Whisper prompt

    def __post_init__(self):
        if min(self.update_ms, self.min_update_ms, self.silence_ms) <= 0:
            raise ValueError("Stream durations must be positive")
        if not self.update_ms <= self.max_buffer_ms < self.force_commit_ms:
            raise ValueError("Need update_ms <= max_buffer_ms < force_commit_ms")
        if not 1 <= self.min_sentence_words <= self.max_sentence_words:
            raise ValueError("Need 1 <= min_sentence_words <= max_sentence_words")
        if self.prompt_chars < 0:
            raise ValueError("prompt_chars must not be negative")


@dataclass(frozen=True, slots=True)
class Profile:
    name: str
    mode: str = "phrases"               # phrases | stream
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)

    asr: str = "whisper"
    asr_model: str = "large-v3-turbo"
    asr_device: str = "auto"            # auto | cuda | cpu
    asr_compute_type: str = "auto"      # auto = float16 on cuda, int8 on cpu
    asr_beam: int = 2
    asr_draft_beam: int = 1
    asr_context: bool = False           # prompt Whisper with the previous final
    asr_cpu_threads: int = 0            # 0 = library default

    mt: str = "nllb"                    # nllb | opus | llm
    mt_model: str = ""                  # nllb/opus: model directory ("" = default); llm: catalog key
    mt_context: int = 0                 # llm: previous sentences shown as context
    mt_prompt: str = "auto"             # llm: auto (per model, measured) | plain | subtitle
    mt_glossary: str = ""               # llm: name ("gaming" -> glossaries/gaming.<src>-<tgt>.txt) or file
    mt_device: str = "auto"
    mt_compute_type: str = "auto"
    mt_beam: int = 2
    mt_cpu_threads: int = 4

    # Drafts are replaced within a second, so a big model translating them
    # mostly heats the GPU. mt_draft names a second, cheap translator for
    # drafts only ("" = drafts use `mt` too); finals always use `mt`.
    mt_draft: str = ""                  # "" | nllb | opus | llm
    mt_draft_model: str = ""            # like mt_model, for mt_draft
    mt_draft_device: str = "cpu"        # cpu keeps the GPU for recognition and finals

    translate_drafts: bool = True       # False: drafts show the recognised text
    max_final_lag_s: float = 10.0       # finals that waited this long in the queue are skipped
    max_draft_age_s: float = 1.5        # drafts whose audio is this old are skipped

    def __post_init__(self):
        if self.mode not in ("phrases", "stream"):
            raise ValueError(f"Unknown mode {self.mode!r}")
        from .engines import RECOGNIZERS, TRANSLATORS
        if self.asr not in RECOGNIZERS:
            raise ValueError(f"Unknown recogniser {self.asr!r}. Available: {', '.join(RECOGNIZERS)}")
        if self.mt not in TRANSLATORS:
            raise ValueError(f"Unknown translator {self.mt!r}. Available: {', '.join(TRANSLATORS)}")
        if self.mt_draft and self.mt_draft not in TRANSLATORS:
            raise ValueError(f"Unknown draft translator {self.mt_draft!r}. "
                             f"Available: {', '.join(TRANSLATORS)} (or empty: same as mt)")
        if self.mt_draft == "llm" and not self.mt_draft_model:
            raise ValueError("mt_draft=llm needs mt_draft_model=<key>")
        if self.mt_prompt not in ("auto", "plain", "subtitle"):
            raise ValueError("mt_prompt must be auto, plain or subtitle")
        if self.mt == "llm" and not self.mt_model:
            raise ValueError("mt=llm needs mt_model=<key>; see python -m tools.prepare_llm --list")
        if self.mt_context < 0:
            raise ValueError("mt_context must not be negative")
        if min(self.asr_beam, self.asr_draft_beam, self.mt_beam) < 1:
            raise ValueError("Beam sizes must be at least 1")
        if self.max_final_lag_s <= 0 or self.max_draft_age_s <= 0:
            raise ValueError("Lag limits must be positive")


PROFILES = {
    # RTX-class GPU: large Whisper in stream mode + Hy-MT2-7B (llama.cpp).
    # Measured live on benchmark.wav (RTX 4070): chrF 61.7 vs 55.0 for NLLB,
    # 8.5 GB VRAM for the whole card, models busy 54%, first subtitle 2.0 s.
    # TranslateGemma-12B scored 62.4 but needs 11.5 GB: --set mt_model=translategemma-12b.
    # Stream vs phrases: WER 2.8% -> 2.1%. Add --set mt_glossary=gaming for games.
    # Drafts via OPUS-MT on the CPU (en->ru; other pairs fall back to the LLM):
    # models busy 54% -> 26%, drafts 0.6 -> 0.3 s, first subtitle 1.95 -> 1.63 s,
    # same chrF; finals 0.33 s later (they no longer reuse the LLM's draft).
    "desktop-gpu": Profile(name="desktop-gpu", mode="stream", mt="llm", mt_model="hy-mt2-7b",
                           mt_draft="opus"),
    # No usable GPU: a small Whisper, fewer drafts, drafts not translated.
    # Phrases, not stream, for now: on a Ryzen 7 5700X stream mode was better
    # (WER 6.4% -> 5.3%, chrF 52.6 -> 56.3) but kept the CPU 99% busy, with
    # finals 5.1 s late instead of 3.2 s; a weaker laptop CPU would fall
    # behind. Revisit with a faster recogniser. A starting point, not tuned.
    "laptop-cpu": Profile(
        name="laptop-cpu", mode="phrases",
        segmenter=SegmenterConfig(draft_every_ms=2000, min_draft_ms=1500),
        asr_model="small", asr_device="cpu", asr_beam=1,
        # Translation stays NLLB: on 8 CPU threads it takes 0.36 s per sentence;
        # Hy-MT2-7B takes 3.7 s (cannot keep up), small LLMs broke in tests.
        mt="nllb", mt_device="cpu", mt_beam=1,
        translate_drafts=False, max_final_lag_s=15.0, max_draft_age_s=3.0,
    ),
}


def _coerce(raw: str, current):
    if isinstance(current, bool):
        if raw.lower() in ("1", "true", "yes", "on"):
            return True
        if raw.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Expected a boolean, got {raw!r}")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    return raw


def with_overrides(profile: Profile, assignments: list[str]) -> Profile:
    """Apply `field=value` / `segmenter.field=value` strings to a profile.

    All assignments are applied first and validated once at the end, so
    settings that depend on each other (mt=llm + mt_model=...) can be given
    in any order.
    """
    values = as_dict(profile)
    assigned = set()
    for assignment in assignments:
        key, sep, raw = assignment.partition("=")
        if not sep:
            raise ValueError(f"Expected field=value, got {assignment!r}")
        assigned.add(key.strip())
        _assign(profile, values, key.strip().split("."), raw.strip())
    # mt_model means different things per translator (a directory, a catalog
    # key): switching translator without naming a model selects its default.
    for engine, model in (("mt", "mt_model"), ("mt_draft", "mt_draft_model")):
        if engine in assigned and model not in assigned and values[engine] != getattr(profile, engine):
            values[model] = ""
    return _build(type(profile), profile, values)


def _assign(obj, values: dict, path: list[str], raw: str) -> None:
    names = {f.name for f in fields(obj)}
    if path[0] not in names:
        raise ValueError(f"Unknown setting {path[0]!r}. Known: {', '.join(sorted(names))}")
    current = getattr(obj, path[0])
    if len(path) > 1:
        if not is_dataclass(current):
            raise ValueError(f"{path[0]!r} has no nested settings")
        _assign(current, values[path[0]], path[1:], raw)
    elif is_dataclass(current):
        raise ValueError(f"Set a field inside {path[0]!r}, e.g. {path[0]}.<field>=...")
    else:
        values[path[0]] = _coerce(raw, current)


def _build(cls, template, values: dict):
    """Rebuild a (nested) dataclass from values; validation runs here, once per level."""
    return cls(**{name: (_build(type(getattr(template, name)), getattr(template, name), value)
                         if is_dataclass(getattr(template, name)) else value)
                  for name, value in values.items()})


def as_dict(profile: Profile) -> dict:
    def convert(obj):
        return {f.name: (convert(getattr(obj, f.name)) if is_dataclass(getattr(obj, f.name))
                         else getattr(obj, f.name)) for f in fields(obj)}
    return convert(profile)
