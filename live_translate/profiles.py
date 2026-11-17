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
class Profile:
    name: str
    vad: str = "silero"                 # silero | energy
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)

    asr: str = "whisper"
    asr_model: str = "large-v3-turbo"
    asr_device: str = "auto"            # auto | cuda | cpu
    asr_compute_type: str = "auto"      # auto = float16 on cuda, int8 on cpu
    asr_beam: int = 2
    asr_draft_beam: int = 1
    asr_context: bool = False           # prompt Whisper with the previous final
    asr_cpu_threads: int = 0            # 0 = library default

    mt: str = "nllb"                    # nllb | opus
    mt_model: str = ""                  # "" = the backend's default directory
    mt_device: str = "auto"
    mt_compute_type: str = "auto"
    mt_beam: int = 2
    mt_cpu_threads: int = 4

    translate_drafts: bool = True       # False: drafts show the recognised text
    max_final_lag_s: float = 10.0       # finals older than this are skipped
    max_draft_age_s: float = 1.5        # drafts older than this are skipped

    def __post_init__(self):
        if self.vad not in ("silero", "energy"):
            raise ValueError(f"Unknown VAD {self.vad!r}")
        if self.mt not in ("nllb", "opus"):
            raise ValueError(f"Unknown translator {self.mt!r}")
        if min(self.asr_beam, self.asr_draft_beam, self.mt_beam) < 1:
            raise ValueError("Beam sizes must be at least 1")
        if self.max_final_lag_s <= 0 or self.max_draft_age_s <= 0:
            raise ValueError("Lag limits must be positive")


PROFILES = {
    # RTX-class GPU: the large model, frequent drafts, drafts translated too.
    "desktop-gpu": Profile(name="desktop-gpu"),
    # No usable GPU: a small Whisper, fewer drafts, drafts not translated.
    # A starting point to measure, not a tuned configuration yet.
    "laptop-cpu": Profile(
        name="laptop-cpu",
        segmenter=SegmenterConfig(draft_every_ms=2000, min_draft_ms=1500),
        asr_model="small", asr_device="cpu", asr_beam=1,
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
    """Apply `field=value` / `segmenter.field=value` strings to a profile."""
    for assignment in assignments:
        key, sep, raw = assignment.partition("=")
        if not sep:
            raise ValueError(f"Expected field=value, got {assignment!r}")
        path = key.strip().split(".")
        profile = _set(profile, path, raw.strip())
    return profile


def _set(obj, path, raw):
    names = {f.name for f in fields(obj)}
    if path[0] not in names:
        raise ValueError(f"Unknown setting {path[0]!r}. Known: {', '.join(sorted(names))}")
    current = getattr(obj, path[0])
    if len(path) > 1:
        if not is_dataclass(current):
            raise ValueError(f"{path[0]!r} has no nested settings")
        return replace(obj, **{path[0]: _set(current, path[1:], raw)})
    if is_dataclass(current):
        raise ValueError(f"Set a field inside {path[0]!r}, e.g. {path[0]}.<field>=...")
    return replace(obj, **{path[0]: _coerce(raw, current)})


def as_dict(profile: Profile) -> dict:
    def convert(obj):
        return {f.name: (convert(getattr(obj, f.name)) if is_dataclass(getattr(obj, f.name))
                         else getattr(obj, f.name)) for f in fields(obj)}
    return convert(profile)
