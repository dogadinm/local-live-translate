"""OPUS-MT (Marian): one small model per language pair. Licence: CC-BY 4.0.

About 75M parameters against NLLB's 600M, so it is the candidate for CPU-only
machines. Prepare a pair with `python -m tools.prepare_opus en-ru`.
"""
import unicodedata
from pathlib import Path

from .. import devices
from ..text.sentences import sentence_groups
from .base import MODELS_DIR


def normalize(text: str) -> str:
    """Marian vocabularies know ASCII quotes better than typographic ones."""
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"',
                                         "”": '"', "…": "..."}))
    text = "".join(c for c in text if c.isspace() or not unicodedata.category(c).startswith("C"))
    return " ".join(text.split())


class OpusTranslator:
    def __init__(self, model_dir: str | Path = "", pair: str = "en-ru", device: str = "auto",
                 compute_type: str = "auto", beam_size: int = 4, cpu_threads: int = 4):
        import ctranslate2
        import sentencepiece as spm

        self.source, self.target = pair.split("-")
        model_dir = Path(model_dir or MODELS_DIR / f"opus-{pair}")
        if not (model_dir / "ct2" / "model.bin").exists():
            raise RuntimeError(f"OPUS-MT model not found in {model_dir}\n"
                               f"Run once:  python -m tools.prepare_opus {pair}")
        self.device = devices.resolve(device)
        self.compute_type = devices.resolve_compute_type(self.device, compute_type)
        self.beam_size = beam_size
        self.model_dir = model_dir
        print(f"[mt] loading OPUS-MT {pair} on {self.device} ({self.compute_type})")
        self.model = ctranslate2.Translator(
            str(model_dir / "ct2"), device=self.device, compute_type=self.compute_type,
            inter_threads=1, intra_threads=cpu_threads if self.device == "cpu" else 0)
        self.source_spm = spm.SentencePieceProcessor(model_file=str(model_dir / "source.spm"))
        self.target_spm = spm.SentencePieceProcessor(model_file=str(model_dir / "target.spm"))

    def describe(self) -> dict:
        return {"engine": "opus-mt-ct2", "model": str(self.model_dir), "device": self.device,
                "compute_type": self.compute_type, "beam_size": self.beam_size,
                "input": "english-sentence-groups-v1"}

    def warmup(self) -> None:
        self.translate("Hello, this is a short test.", self.source, self.target)

    def supports(self, source: str | None, target: str) -> bool:
        return source == self.source and target == self.target

    def translate(self, text: str, source: str | None, target: str) -> str:
        if not text.strip():
            return ""
        if source == target:
            return text
        if not self.supports(source, target):
            raise ValueError(f"This OPUS-MT model only translates {self.source} -> {self.target}")
        groups = sentence_groups(text, source)
        batch = [self.source_spm.encode(normalize(group), out_type=str) for group in groups]
        results = self.model.translate_batch(batch, beam_size=self.beam_size, max_decoding_length=256)
        return " ".join(self.target_spm.decode(r.hypotheses[0]).strip() for r in results)


def from_profile(profile) -> OpusTranslator:
    return OpusTranslator(profile.mt_model, device=profile.mt_device, compute_type=profile.mt_compute_type,
                          beam_size=profile.mt_beam, cpu_threads=profile.mt_cpu_threads)
