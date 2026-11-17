"""Pinned downloads for the LLM translator: llama.cpp builds and GGUF models.

Everything is pinned by URL and SHA-256, so a download is either exactly the
file that was measured or rejected. To try a new model, add an entry here
and run `python -m tools.prepare_llm <key>`.
"""
from dataclasses import dataclass

from .base import MODELS_DIR

LLAMA_DIR = MODELS_DIR / "llama.cpp"
GGUF_DIR = MODELS_DIR / "gguf"


@dataclass(frozen=True)
class Download:
    url: str
    sha256: str
    size: int | None = None


@dataclass(frozen=True)
class LlamaBuild:
    key: str                       # e.g. "b12477-win-cuda12.4"
    archives: tuple[Download, ...]  # extracted into one directory
    server: str = "llama-server.exe"


@dataclass(frozen=True)
class LlmModel:
    key: str
    file: Download
    prompt: str        # prompt style, see mt/llm.py PROMPTS
    licence: str
    note: str = ""
    # Best prompt mode measured on benchmark.wav (tools.translation_report):
    # "subtitle" stops censoring in some models and makes others invent swearing.
    prompt_mode: str = "subtitle"

    @property
    def filename(self) -> str:
        return self.file.url.rsplit("/", 1)[1]


_GH = "https://github.com/ggml-org/llama.cpp/releases/download/b12477/"

BUILDS = {
    "b12477-win-cuda12.4": LlamaBuild("b12477-win-cuda12.4", (
        Download(_GH + "llama-b12477-bin-win-cuda-12.4-x64.zip",
                 "4ec4a6bf665003bd951e4c91f836c23c3bb5842dbe9155be78704e2a924adf54"),
        Download(_GH + "cudart-llama-bin-win-cuda-12.4-x64.zip",
                 "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),
    )),
    "b12477-win-vulkan": LlamaBuild("b12477-win-vulkan", (
        Download(_GH + "llama-b12477-bin-win-vulkan-x64.zip",
                 "846c47a25198dea5721056867cd047013a2d84b60ab844daa65f74076ac4e22f"),
    )),
}
DEFAULT_BUILD = {"cuda": "b12477-win-cuda12.4", "vulkan": "b12477-win-vulkan", "cpu": "b12477-win-cuda12.4"}

_HF = "https://huggingface.co/{repo}/resolve/main/{file}"

MODELS = {
    "translategemma-4b": LlmModel(
        "translategemma-4b",
        Download(_HF.format(repo="mradermacher/translategemma-4b-it-GGUF", file="translategemma-4b-it.Q4_K_M.gguf"),
                 "81200d03e843d2ec1ece6eeafe7d13cb6e5211e1fcd336ade55790b683a08330", 2489909760),
        prompt="translategemma", licence="Gemma terms of use",
        note="Google, Jan 2026; trained for translation, 55 languages"),
    "hunyuan-mt-7b": LlmModel(
        "hunyuan-mt-7b",
        Download(_HF.format(repo="mradermacher/Hunyuan-MT-7B-GGUF", file="Hunyuan-MT-7B.Q4_K_M.gguf"),
                 "08b4dd8f25002592526194defd2481febcc9008fe37e67accde9bbe29d28cecf", 4624950272),
        prompt="hunyuan", licence="Tencent Hunyuan licence (not reviewed)",
        note="Tencent, Sep 2025; trained for translation, 33+ languages"),
    "eurollm-9b": LlmModel(
        "eurollm-9b",
        Download(_HF.format(repo="mradermacher/EuroLLM-9B-Instruct-2512-GGUF",
                            file="EuroLLM-9B-Instruct-2512.Q4_K_M.gguf"),
                 "fe9b50d4ba67eb0131f1ceeaab2e56ea8fb6b2bbc37391d3219c791c3b140a28", 5582838912),
        prompt="eurollm", licence="Apache 2.0",
        note="EU-funded, Dec 2025 release; all EU languages plus Russian"),
    "hy-mt2-7b": LlmModel(
        "hy-mt2-7b",
        Download(_HF.format(repo="tencent/Hy-MT2-7B-GGUF", file="Hy-MT2-7B-Q4_K_M.gguf"),
                 "9f96256500f3fc1ab4d64336b58f52a949a95ad7516b0c229476eef782f9f77b", 4620000000),
        prompt="hymt2", licence="Apache 2.0", prompt_mode="plain",
        note="Tencent, May 2026, official GGUF; 33 languages incl. cs, ru; subtitle notes make it swear"),
    "hy-mt2-1.8b": LlmModel(
        "hy-mt2-1.8b",
        Download(_HF.format(repo="tencent/Hy-MT2-1.8B-GGUF", file="Hy-MT2-1.8B-Q4_K_M.gguf"),
                 "dc5f44fcf1fa496ee7ad725982c0c8c553a4de00259b53af84c4b89fb0c06699", 1130000000),
        prompt="hymt2", licence="Apache 2.0", prompt_mode="plain",
        note="small; unreliable in tests (echoes the prompt)"),
    "translategemma-12b": LlmModel(
        "translategemma-12b",
        Download(_HF.format(repo="mradermacher/translategemma-12b-it-GGUF", file="translategemma-12b-it.Q4_K_M.gguf"),
                 "b7aac4b4be7ab0c49b6556c29c4467e74313df7f1e95d9f9676bb2adf0afa528", 7300000000),
        prompt="translategemma", licence="Gemma terms of use", note="larger TranslateGemma"),
    "eurollm-1.7b": LlmModel(
        "eurollm-1.7b",
        Download(_HF.format(repo="mradermacher/EuroLLM-1.7B-Instruct-GGUF", file="EuroLLM-1.7B-Instruct.Q8_0.gguf"),
                 "2a8567f5247eb288dd7cd19efe541fa1c34f9a689ba7ed2974264499255b73f0", 1763775712),
        prompt="eurollm", licence="Apache 2.0", note="small; laptop candidate"),
}
