"""Translation with a local language model, served by llama.cpp's llama-server.

The app starts llama-server as a child process on a free localhost port and
talks to it over HTTP; one request per sentence. llama.cpp runs the same GGUF
model on CUDA, Vulkan, Metal or CPU, so this backend is also the path to
non-NVIDIA GPUs. Models and builds are pinned in llm_catalog.py and fetched
with `python -m tools.prepare_llm`.

Unlike NLLB/OPUS, a language model can be shown the previous sentences
(`context_sentences`), which helps keep gender, names and terms consistent.
Whether it helps a given model is measured, not assumed.
"""
import atexit
import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

from .. import devices
from ..languages import english_name
from .llm_catalog import BUILDS, DEFAULT_BUILD, GGUF_DIR, LLAMA_DIR, MODELS, LlmModel

STARTUP_TIMEOUT_S = 180
REQUEST_TIMEOUT_S = 60


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# --- prompts ----------------------------------------------------------------
# Each style turns (text, languages, context) into a llama-server request.
# Formats follow the model cards; "raw" styles build the full prompt
# themselves instead of relying on the chat template inside the GGUF.

def _context_block(context: list[tuple[str, str]], src: str) -> str:
    if not context:
        return ""
    lines = "\n".join(source for source, _ in context)
    return f"Previous {src} sentences, for context only (do not translate them):\n{lines}\n\n"


def _notes_block(notes: list[str]) -> str:
    return "Instructions:\n" + "".join(f"- {note}\n" for note in notes) + "\n" if notes else ""


def _translategemma(text, src, tgt, s, t, context, notes):
    instruction = (f"You are a professional {src} ({s}) to {tgt} ({t}) translator. Your goal is to "
                   f"accurately convey the meaning and nuances of the original {src} text while adhering "
                   f"to {tgt} grammar, vocabulary, and cultural sensitivities.\n{_notes_block(notes)}"
                   f"Produce only the {tgt} translation, without any additional explanations or commentary. "
                   f"{_context_block(context, src)}Please translate the following {src} text into {tgt}:"
                   f"\n\n\n{text}")
    prompt = f"<start_of_turn>user\n{instruction}<end_of_turn>\n<start_of_turn>model\n"
    return "/completion", {"prompt": prompt}


def _hunyuan(text, src, tgt, s, t, context, notes):
    content = (f"{_context_block(context, src)}{_notes_block(notes)}Translate the following segment into "
               f"{tgt}, without additional explanation.\n\n{text}")
    return "/v1/chat/completions", {"messages": [{"role": "user", "content": content}],
                                    "repeat_penalty": 1.05}


def _hymt2(text, src, tgt, s, t, context, notes):
    """Hy-MT2 model card formats: "Default Translation", or "Personalization"
    when there are preferences (tone, terminology, fragments)."""
    if notes:
        tasks = "".join(f"{i}. {note}\n" for i, note in enumerate(notes, 1))
        content = (f"{_context_block(context, src)}[Source Text]\n{text}\n\n[Translation Tasks]\n{tasks}"
                   f"{len(notes) + 1}. Translate the [Source Text] into {tgt}.")
    else:
        content = (f"{_context_block(context, src)}Translate the following text into {tgt}. Note that you "
                   f"should only output the translated result without any additional explanation:\n\n{text}")
    return "/v1/chat/completions", {"messages": [{"role": "user", "content": content}],
                                    "repeat_penalty": 1.05}


def _eurollm(text, src, tgt, s, t, context, notes):
    content = (f"{_context_block(context, src)}{_notes_block(notes)}Translate the following {src} source "
               f"text to {tgt}:\n{src}: {text}\n{tgt}: ")
    return "/v1/chat/completions", {"messages": [{"role": "user", "content": content}]}


PROMPTS = {"translategemma": _translategemma, "hunyuan": _hunyuan, "hymt2": _hymt2, "eurollm": _eurollm}

PROMPT_MODES = ("auto", "plain", "subtitle")


def subtitle_notes(tgt: str) -> list[str]:
    """What live subtitles need that a generic translation prompt does not say."""
    # Measured: a plain "never soften swearing" made Hy-MT2 swear where the
    # source does not; the second half of the first note is there for that.
    return [
        f"This is one line of live subtitles of casual speech. Keep the speaker's tone and register exactly: "
        f"where the original swears or insults, use {tgt} swearing of the same strength (do not soften or "
        f"censor it); where the original does not swear, do not add any.",
        "The line may be an unfinished sentence. Translate only what is there; do not complete it, "
        "explain it or add anything.",
    ]


class Glossary:
    """`term = translation` lines; entries whose term occurs in a sentence go into its prompt.

    A term matches as a word prefix, case-insensitively ("tank" matches
    "tanks", "tanking"); lines starting with # are comments.
    """

    def __init__(self, entries: list[tuple[str, str]]):
        self.entries = [(term, translation, re.compile(rf"\b{re.escape(term)}\w*", re.IGNORECASE))
                        for term, translation in entries]

    @classmethod
    def load(cls, path: str | Path) -> "Glossary":
        entries = []
        for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            term, sep, translation = line.partition("=")
            if not sep or not term.strip() or not translation.strip():
                raise ValueError(f"{path}:{number}: expected 'term = translation'")
            entries.append((term.strip(), translation.strip()))
        return cls(entries)

    def describe(self) -> str:
        return f"{len(self.entries)} terms"

    def notes(self, text: str, source: str | None = None, target: str | None = None) -> list[str]:
        found = [f'"{term}" means "{translation}"' for term, translation, pattern in self.entries
                 if pattern.search(text)]
        return [f"Terminology: {'; '.join(found)}."] if found else []


def clean(output: str) -> str:
    """One subtitle line: no surrounding quotes, labels or line breaks."""
    text = " ".join(line.strip() for line in output.strip().splitlines() if line.strip())
    for quote in ('"', "«", "“"):
        closing = {"«": "»", "“": "”"}.get(quote, quote)
        if len(text) > 1 and text.startswith(quote) and text.endswith(closing):
            text = text[1:-1].strip()
    return text


GLOSSARY_DIR = Path(__file__).resolve().parents[2] / "glossaries"


class GlossarySet:
    """A glossary by name, one file per language pair, or a single file.

    "gaming"                -> glossaries/gaming.<source>-<target>.txt for
                               the pair being translated (none if missing)
    "path/to/terms.txt"     -> that file, whatever the pair
    """

    def __init__(self, name: str, directory: Path = GLOSSARY_DIR):
        self.name = name
        self.directory = directory
        self._cache: dict[tuple, Glossary | None] = {}

    @classmethod
    def from_setting(cls, value: str) -> "Glossary | GlossarySet":
        if value.endswith(".txt") or "/" in value or "\\" in value:
            return Glossary.load(value)
        return cls(value)

    def describe(self) -> str:
        return f"{self.name} (per language pair)"

    def notes(self, text: str, source: str | None, target: str | None) -> list[str]:
        key = (source, target)
        if key not in self._cache:
            path = self.directory / f"{self.name}.{source}-{target}.txt"
            self._cache[key] = Glossary.load(path) if path.exists() else None
        glossary = self._cache[key]
        return glossary.notes(text) if glossary else []


class LlmTranslator:
    def __init__(self, model: str, device: str = "auto", build: str | None = None,
                 context_sentences: int = 0, threads: int = 0, prompt_mode: str = "auto",
                 glossary: "Glossary | GlossarySet | None" = None):
        if model not in MODELS:
            raise ValueError(f"Unknown LLM {model!r}. Known: {', '.join(MODELS)}")
        if prompt_mode not in PROMPT_MODES:
            raise ValueError(f"prompt_mode must be one of {', '.join(PROMPT_MODES)}")
        self.glossary = glossary
        self.spec: LlmModel = MODELS[model]
        self.prompt_mode = self.spec.prompt_mode if prompt_mode == "auto" else prompt_mode
        path = GGUF_DIR / self.spec.filename
        if not path.exists():
            raise RuntimeError(f"Model file missing: {path}\nRun once:  python -m tools.prepare_llm {model}")
        self.device = devices.resolve(device)
        self.build = build or DEFAULT_BUILD[self.device]
        server = LLAMA_DIR / self.build / BUILDS[self.build].server
        if not server.exists():
            raise RuntimeError(f"llama.cpp build missing: {server}\n"
                               f"Run once:  python -m tools.prepare_llm --build {self.build}")
        self.context_sentences = context_sentences
        self._history: deque[tuple[str, str]] = deque(maxlen=max(0, context_sentences))
        self._pair: tuple | None = None
        self._style = PROMPTS[self.spec.prompt]
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        command = [str(server), "-m", str(path), "--host", "127.0.0.1", "--port", str(self.port),
                   "-c", "4096", "-np", "1", "-ngl", "999" if self.device == "cuda" else "0"]
        if threads:
            command += ["-t", str(threads)]
        self.log_path = LLAMA_DIR / f"server-{model}.log"
        print(f"[mt] starting llama-server ({model}, {self.device}) on port {self.port}")
        self._log = self.log_path.open("w", encoding="utf-8", errors="replace")
        self._process = subprocess.Popen(
            command, stdout=self._log, stderr=subprocess.STDOUT, cwd=server.parent,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        atexit.register(self.close)  # never leave a server holding VRAM behind
        self._wait_ready()

    # --- lifecycle ----------------------------------------------------------

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                self.close()
                raise RuntimeError(f"llama-server exited ({self._process.returncode}):\n{self._log_tail()}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.5)
        self.close()
        raise RuntimeError(f"llama-server did not become ready in {STARTUP_TIMEOUT_S}s:\n{self._log_tail()}")

    def _log_tail(self, lines: int = 15) -> str:
        try:
            return "\n".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
        except OSError:
            return "(no log)"

    def close(self) -> None:
        process = getattr(self, "_process", None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        if getattr(self, "_log", None) is not None and not self._log.closed:
            self._log.close()

    # --- Translator ---------------------------------------------------------

    def describe(self) -> dict:
        return {"engine": "llama.cpp", "model": self.spec.key, "file": self.spec.filename,
                "build": self.build, "device": self.device, "prompt": self.spec.prompt,
                "prompt_mode": self.prompt_mode, "glossary": self.glossary.describe() if self.glossary else None,
                "context_sentences": self.context_sentences, "licence": self.spec.licence}

    def warmup(self) -> None:
        self.translate("Hello, this is a short test.", "en", "ru")
        self._history.clear()

    def supports(self, source: str | None, target: str) -> bool:
        return english_name(source) is not None and english_name(target) is not None

    def translate(self, text: str, source: str | None, target: str) -> str:
        if not text.strip():
            return ""
        if source == target:
            return text
        src, tgt = english_name(source), english_name(target)
        if src is None or tgt is None:
            raise ValueError(f"No language name for {source!r} -> {target!r}")
        if self._pair != (source, target):
            self._pair = (source, target)
            self._history.clear()  # context in another language would mislead
        notes = subtitle_notes(tgt) if self.prompt_mode == "subtitle" else []
        if self.glossary is not None:
            notes += self.glossary.notes(text, source, target)
        path, body = self._style(text.strip(), src, tgt, source, target, list(self._history), notes)
        budget = min(512, 48 + 4 * len(text.split()))
        body.update({"temperature": 0.0, "top_k": 1, "cache_prompt": True,
                     ("n_predict" if path == "/completion" else "max_tokens"): budget})
        reply = self._post(path, body)
        output = reply["content"] if path == "/completion" else reply["choices"][0]["message"]["content"]
        translation = clean(output)
        if self.context_sentences:
            self._history.append((text.strip(), translation))
        return translation

    def _post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            return json.loads(response.read())


def model_path(key: str) -> Path:
    return GGUF_DIR / MODELS[key].filename


def from_profile(profile) -> LlmTranslator:
    return LlmTranslator(profile.mt_model, device=profile.mt_device, context_sentences=profile.mt_context,
                         threads=profile.mt_cpu_threads if profile.mt_device == "cpu" else 0,
                         prompt_mode=profile.mt_prompt,
                         glossary=GlossarySet.from_setting(profile.mt_glossary) if profile.mt_glossary else None)
