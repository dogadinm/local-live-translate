from pathlib import Path

import ctranslate2
from contextlib import nullcontext
from transformers import NllbTokenizer  # tokenizer only — no torch needed

from device import best_device
from langs import flores
from translation_text import translation_units

TRANSLATION_POLICY = "english-sentence-groups-v1-beam2"

CACHE_DIR = Path.home() / ".cache" / "live_translate" / "nllb-ct2"


class Translator:
    """NLLB-200: any of 200 languages to any other, in one model.

    Both directions are just tag tokens, so switching languages costs nothing —
    no reload, no second model. The source language is passed in per phrase
    rather than stored, because it is a property of that audio, not of the app.
    """

    def __init__(self, model_dir: Path = CACHE_DIR, metrics=None):
        self.metrics = metrics
        if not model_dir.exists():
            raise RuntimeError(
                f"Model not found: {model_dir}\nRun first:  python convert_model.py"
            )
        device, _ = best_device()  # weights are already int8, so compute_type is moot
        print(f"[nllb] loading on {device}")
        self.translator = ctranslate2.Translator(
            str(model_dir),
            device=device,
            inter_threads=1 if device == "cuda" else 4,
        )
        # NllbTokenizer works without torch (pure sentencepiece)
        self.tokenizer = NllbTokenizer.from_pretrained(str(model_dir))

    def warmup(self, settings) -> None:
        # Always choose different languages so the model is actually executed.
        source, text = (("cs", "Dobrý den.") if settings.target_language == "en"
                        else ("en", "Hello, this is a short test."))
        self._translate(text, source, settings.target_language, metric_stage="warmup_nllb")

    def translate(self, text: str, src_iso: str | None, tgt_iso: str) -> str:
        return self._translate(text, src_iso, tgt_iso)

    def _translate(self, text: str, src_iso: str | None, tgt_iso: str,
                   metric_stage: str = "nllb") -> str:
        """Translate using an explicit target belonging to this job."""
        if flores(tgt_iso) is None:
            raise ValueError(f"Unsupported target language: {tgt_iso}")
        if not text.strip():
            return ""
        if src_iso == tgt_iso:
            return text  # already in the target language
        src, tgt = flores(src_iso or ""), flores(tgt_iso)
        if src is None:
            return f"[{src_iso or '?'}: not in the NLLB language set]"

        # NLLB source format is [src_lang] tokens </s>; built explicitly so we do
        # not depend on the tokenizer's mutable src_lang state across threads
        units = translation_units(text, src_iso)
        tokens = []
        for unit in units:
            ids = self.tokenizer.encode(unit, add_special_tokens=False)
            tokens.append([src] + self.tokenizer.convert_ids_to_tokens(ids) + ["</s>"])

        metrics = getattr(self, "metrics", None)
        with metrics.measure(metric_stage) if metrics else nullcontext():
            result = self.translator.translate_batch(
                tokens,
                target_prefix=[[tgt] for _ in tokens],
                max_decoding_length=200,
                beam_size=2,
            )
        if len(result) != len(units):
            raise RuntimeError("Translation result count does not match sentence groups")
        translated = []
        for item in result:
            out = self.tokenizer.convert_tokens_to_ids(item.hypotheses[0])
            translated.append(self.tokenizer.decode(out, skip_special_tokens=True).strip())
        return " ".join(translated)
