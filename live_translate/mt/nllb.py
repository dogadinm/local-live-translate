"""NLLB-200: any of 200 languages into any other with one model.

Languages are just tag tokens, so switching them costs nothing. Licence:
CC-BY-NC 4.0 (non-commercial use only).
"""
from pathlib import Path

from .. import devices
from ..languages import flores
from ..text.sentences import sentence_groups
from .base import MODELS_DIR

DEFAULT_DIR = MODELS_DIR / "nllb-ct2"


class NllbTranslator:
    def __init__(self, model_dir: str | Path = "", device: str = "auto", compute_type: str = "auto",
                 beam_size: int = 2, cpu_threads: int = 4):
        import ctranslate2
        from tokenizers import Tokenizer  # tokenizer.json: no transformers/torch at runtime

        model_dir = Path(model_dir or DEFAULT_DIR)
        if not (model_dir / "model.bin").exists():
            raise RuntimeError(f"NLLB model not found in {model_dir}\n"
                               "Run once:  python -m tools.convert_nllb")
        self.device = devices.resolve(device)
        # Weights are stored int8; "default" keeps them as converted.
        self.compute_type = "default" if compute_type == "auto" else devices.resolve_compute_type(
            self.device, compute_type)
        self.beam_size = beam_size
        self.model_dir = model_dir
        print(f"[mt] loading NLLB on {self.device}")
        self.model = ctranslate2.Translator(
            str(model_dir), device=self.device, compute_type=self.compute_type,
            inter_threads=1, intra_threads=cpu_threads if self.device == "cpu" else 0)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def describe(self) -> dict:
        return {"engine": "nllb-ct2", "model": str(self.model_dir), "device": self.device,
                "compute_type": str(self.model.compute_type), "beam_size": self.beam_size,
                "input": "english-sentence-groups-v1"}

    def warmup(self) -> None:
        self.translate("Hello, this is a short test.", "en", "ru")

    def supports(self, source: str | None, target: str) -> bool:
        return flores(target) is not None and (source is None or flores(source) is not None)

    def translate(self, text: str, source: str | None, target: str) -> str:
        if not text.strip():
            return ""
        if source == target:
            return text
        src, tgt = flores(source or ""), flores(target)
        if src is None or tgt is None:
            raise ValueError(f"NLLB has no language pair {source!r} -> {target!r}")
        groups = sentence_groups(text, source)
        # NLLB input is "[src_lang] tokens </s>"; built explicitly so no shared
        # tokenizer state is involved across threads.
        batch = [[src] + self.tokenizer.encode(group, add_special_tokens=False).tokens + ["</s>"]
                 for group in groups]
        results = self.model.translate_batch(batch, target_prefix=[[tgt]] * len(batch),
                                             beam_size=self.beam_size, max_decoding_length=200)
        out = []
        for result in results:
            ids = [self.tokenizer.token_to_id(token) for token in result.hypotheses[0]]
            out.append(self.tokenizer.decode([i for i in ids if i is not None],
                                             skip_special_tokens=True).strip())
        return " ".join(out)


def from_profile(profile) -> NllbTranslator:
    return NllbTranslator(profile.mt_model, device=profile.mt_device, compute_type=profile.mt_compute_type,
                          beam_size=profile.mt_beam, cpu_threads=profile.mt_cpu_threads)
