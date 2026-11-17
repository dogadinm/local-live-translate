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


def _translategemma(text, src, tgt, s, t, context):
    instruction = (f"You are a professional {src} ({s}) to {tgt} ({t}) translator. Your goal is to "
                   f"accurately convey the meaning and nuances of the original {src} text while adhering "
                   f"to {tgt} grammar, vocabulary, and cultural sensitivities.\nProduce only the {tgt} "
                   f"translation, without any additional explanations or commentary. "
                   f"{_context_block(context, src)}Please translate the following {src} text into {tgt}:"
                   f"\n\n\n{text}")
    prompt = f"<start_of_turn>user\n{instruction}<end_of_turn>\n<start_of_turn>model\n"
    return "/completion", {"prompt": prompt}


def _hunyuan(text, src, tgt, s, t, context):
    content = (f"{_context_block(context, src)}Translate the following segment into {tgt}, "
               f"without additional explanation.\n\n{text}")
    return "/v1/chat/completions", {"messages": [{"role": "user", "content": content}],
                                    "repeat_penalty": 1.05}


def _eurollm(text, src, tgt, s, t, context):
    content = (f"{_context_block(context, src)}Translate the following {src} source text to {tgt}:\n"
               f"{src}: {text}\n{tgt}: ")
    return "/v1/chat/completions", {"messages": [{"role": "user", "content": content}]}


PROMPTS = {"translategemma": _translategemma, "hunyuan": _hunyuan, "eurollm": _eurollm}


def clean(output: str) -> str:
    """One subtitle line: no surrounding quotes, labels or line breaks."""
    text = " ".join(line.strip() for line in output.strip().splitlines() if line.strip())
    for quote in ('"', "«", "“"):
        closing = {"«": "»", "“": "”"}.get(quote, quote)
        if len(text) > 1 and text.startswith(quote) and text.endswith(closing):
            text = text[1:-1].strip()
    return text


class LlmTranslator:
    def __init__(self, model: str, device: str = "auto", build: str | None = None,
                 context_sentences: int = 0, threads: int = 0):
        if model not in MODELS:
            raise ValueError(f"Unknown LLM {model!r}. Known: {', '.join(MODELS)}")
        self.spec: LlmModel = MODELS[model]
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
        path, body = self._style(text.strip(), src, tgt, source, target, list(self._history))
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
