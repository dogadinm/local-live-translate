# Local Live Translate

Live subtitles for anything playing on your PC: a video in the browser, a
player, Discord, a game. Speech is recognised, translated and shown in a strip
on top of every window. Everything runs locally: no cloud, no API keys.

## How it works

```
system audio (WASAPI loopback) or a WAV file
      │
      ▼
Silero VAD + segmenter          ingest thread, CPU, ~0.1 ms per 32 ms of audio
      │   drafts while a phrase is spoken, one final when a pause ends it
      ▼
Scheduler                       one worker per device (cuda / cpu)
      │   1. finals, deepest stage first   2. newest draft per stage, if idle
      ├──► recognise  (Whisper via faster-whisper)
      └──► translate  (NLLB-200 or OPUS-MT via CTranslate2)
      ▼
subtitle strip (two lines: previous phrase + current one) or console
```

Two modes decide what gets recognised and translated as one unit
(`--set mode=...`):

- **stream**: Whisper re-reads a growing buffer about once a second and
  returns words with timestamps. A word is confirmed once two passes in a
  row agree on it (LocalAgreement-2). Confirmed words are assembled into
  sentences; each sentence is translated once, and the audio up to it is
  dropped, so the buffer stays about one sentence long. Unconfirmed words
  are shown as a draft. A pause ends the utterance and confirms everything.
- **phrases**: the VAD cuts audio into phrases at pauses (forced cut at
  8 s). Each phrase is recognised and translated whole: drafts while it is
  spoken, one final after the pause.

The design choices that matter:

- **One ordered queue per device instead of a queue per stage.** A GPU runs
  one model call at a time anyway. Finals always go first; drafts fill the
  time that is left. A fast GPU shows drafts often, a slow laptop shows fewer,
  and nothing has to be tuned for that.
- **A draft slot, not a draft queue.** A newer draft replaces the waiting one,
  and a final cancels its drafts. Work that waited longer than the profile's
  lag budget is dropped and counted, never silently kept.
- **Settings snapshots.** Every job carries the language settings it was
  created with. Changing a language clears waiting work; a job never switches
  language midway.
- **Profiles.** Models, devices, beams, segmentation and budgets live in one
  place (`live_translate/profiles.py`). The pipeline itself is the same on
  every machine.

## Install

```
pip install -r requirements.txt
python -m tools.prepare_llm hy-mt2-7b         # desktop translator: llama.cpp CUDA build + model (~5 GB, SHA-256 checked)
pip install -r requirements-tools.txt torch   # only for the one-off NLLB conversion below
python -m tools.convert_nllb                  # NLLB-200 600M -> int8 CTranslate2 (~630 MB); laptop translator
```

Whisper weights download on first run. Optional, for the OPUS-MT translator:
`python -m tools.prepare_opus en-ru`.

## Translators

| | Used by | Quality (chrF / swearing kept) | Cost |
|---|---|---|---|
| Hy-MT2-7B (llama.cpp) | `desktop-gpu` default | 61.7 / 4 of 6 | 8.5 GB VRAM for the card, 0.3 s per sentence |
| TranslateGemma-12B | `--set mt_model=translategemma-12b` | 62.4, fewest meaning errors | 11.5 GB VRAM: too much while gaming |
| NLLB-200 600M | `laptop-cpu`, `--set mt=nllb` | 55.0, literal | 0.36 s per sentence on 8 CPU threads |

Measured live on `data/benchmark.wav` (English gaming video -> Russian, RTX 4070).
`python -m tools.prepare_llm --list` shows every pinned model. The app starts
`llama-server` itself on a free localhost port and stops it on exit.

**Glossaries.** `--set mt_glossary=gaming` adds the terms from
`glossaries/gaming.<source>-<target>.txt` that occur in each sentence to the
prompt (no file for the pair = no glossary). Without it, models misread game
slang ("tanking" became "deliberate losing", "kick him" became "swat him").
One translation per term: models copy anything extra into the subtitle.

**Draft translator** (`mt_draft`). Drafts are replaced within a second, so
`desktop-gpu` translates them with OPUS-MT on the CPU and keeps the LLM for
finished sentences. Measured on `benchmark.wav` (Hy-MT2-7B; TranslateGemma-12B
in brackets):

| | LLM translates drafts too | OPUS translates drafts |
|---|---|---|
| models busy on the GPU | 53% (59%) | 26% (30%) |
| GPU utilisation, median | 48% (65%) | 2% (0%) |
| draft on screen after its audio | 0.59 s | 0.27 s |
| first subtitle after speech starts | 1.95 s | 1.64 s |
| finished sentence after speech ends | 1.74 s | 2.06 s |
| chrF of the finals | 61.6 (62.9) | 61.6 (62.6) |
| CPU, % of one core / RAM | 12% / 760 MB | 37% / 860 MB |

Finals come 0.3 s later because they no longer reuse an LLM translation of
the last draft. VRAM does not change. OPUS-MT knows one pair (en->ru); for
other pairs drafts use the main translator as before. `--set mt_draft=nllb`
covers every pair but took 0.44 s per draft and 1.3 CPU cores;
`--set mt_draft=` turns the split off.

**Prompt mode** (`mt_prompt`): `auto` uses what measured best per model;
`subtitle` tells the model to keep swearing at the source's strength and not
to complete unfinished sentences. It stops TranslateGemma from censoring, but
makes Hy-MT2 swear where the source does not, so Hy-MT2 runs `plain`.

## Run

```
python -m live_translate                       # system audio -> Russian, source auto-detected
python -m live_translate --tgt en --src cs
python -m live_translate --profile laptop-cpu
python -m live_translate --set asr_model=small --set segmenter.silence_ms=500
python -m live_translate --srt talk.srt --obs  # also write an .srt and serve an OBS page
python -m live_translate --show-hardware       # what was detected, which profile auto picks
python -m live_translate --show-profile        # print the effective settings
python -m live_translate --list-devices
```

| Flag | |
|---|---|
| `--profile` | `auto` (default: `desktop-gpu` with CUDA, otherwise `laptop-cpu`), `desktop-gpu` (stream mode, Hy-MT2-7B) or `laptop-cpu` (phrases mode, NLLB on CPU) |
| `--srt FILE` | Also write final subtitles to a new .srt file, timed from when capture started |
| `--srt-text` | `translation` (default), `source`, or `both` (two lines) |
| `--obs [PORT]` | Serve the subtitles as a web page for an OBS browser source (default 8765, localhost only) |
| `--set FIELD=VALUE` | Override any profile field; repeatable; nested with a dot |
| `--src`, `--tgt` | Source (default: detect per phrase) and target language |
| `--audio-file` | PCM16 mono 16 kHz WAV instead of system audio, paced in real time |
| `--fast` | With `--audio-file`: as fast as possible, no drafts. Quick quality checks in phrases mode; stream mode depends on timing, measure it in real time |
| `--headless` | No window: final subtitles go to the console |
| `--metrics DIR` | Record timings, resources and final texts to a new directory |
| `--out-device` | System audio of a specific output device |
| `--input-device` | A microphone or virtual device (BlackHole, VB-CABLE) instead of system audio; `default` follows the default input |

In the window: **Source** and **Translate to** pickers, drag with the mouse,
`Esc` or `✕` to quit.

**OBS:** start with `--obs`, add a *Browser* source with URL
`http://127.0.0.1:8765/` (append `?size=48` for bigger text), size it to the
canvas. The background is transparent; it shows the same two lines as the
window. Combine with `--headless` if you do not want the window as well.

## Comparing translators

`tools.retranslate` feeds the recognised sentences of an existing run to
another translator, so every translator gets identical input and chrF
differences come from translation alone:

```
python -m tools.retranslate runs/stream-03 runs/mt-gemma --set mt=llm --set mt_model=translategemma-4b
python -m tools.evaluate runs/stream-03 runs/mt-gemma
python -m tools.review runs/review-01 runs/mt-nllb runs/mt-gemma ...   # blind A/B page
python -m tools.translation_report runs/mt-nllb runs/mt-gemma --show   # swearing kept/added, invented or dropped text
```

chrF against a single reference misses meaning errors (OPUS scored well
while turning "tanking" into "dancing"), and the Russian reference was
written by a language model, which may favour LLM-style output. The
blind review by a native speaker is the deciding measurement.

## Measuring changes

Every change should be checked for both speed and quality on the same file:

```
python -m live_translate --headless --audio-file data/benchmark.wav --src en --tgt ru --metrics runs/x-01
python -m tools.compare_runs runs/before-01 runs/x-01    # latency, calls, RAM, VRAM, model busy %
python -m tools.evaluate     runs/before-01 runs/x-01    # WER (recognition), chrF (translation)
```

- `tools.evaluate` scores against `data/reference/benchmark.{en,ru}.txt`, a
  silver reference (see `data/reference/README.md`). Scores are computed over
  the whole recording, so different phrase boundaries do not matter.
- `model busy %` is model time divided by audio time: how much of the device
  the subtitles occupy. This is the number that has to shrink for a laptop.
- `--fast` runs give the same final-quality numbers in a fraction of the
  time, but their latencies mean nothing.
- Both tools also read runs made before the rewrite (git tag `baseline-v1`),
  e.g. `runs/quality-01`.
- Run each configuration more than once; GPU timings vary between runs.

## Layout

```
live_translate/
  events.py        data passed between stages (Phrase, Utterance, Subtitle, ...)
  profiles.py      hardware profiles and --set overrides
  app.py, cli.py   lifecycle and command line
  core/            scheduler.py (who runs what next), pipeline.py (the stages)
  audio/           base.py (AudioSource: the single entrance), file.py (WAV),
                   capture/ (sound-device drivers), vad.py (Silero), segmenter.py
  asr/             whisper.py
  mt/              nllb.py, opus.py
  text/            agreement.py (confirm words), sentences.py (sentence boundaries)
  hardware.py      accelerator probes (CUDA, Vulkan, Metal, CPU) and the auto profile
  ui/              overlay (Tk), console, lines.py (what is on screen, shared)
  sinks/           extra outputs: srt.py (.srt file), obs.py (OBS browser source)
  metrics/         run recorder, nvidia-smi sampler
tools/             evaluate, compare_runs, retranslate, review (blind A/B page),
                   prepare_llm, convert_nllb, prepare_opus, convert_audio
tests/             python -m unittest discover -s tests -t .
data/              benchmark audio (git-ignored) and reference texts
```

## Tests

```
python -m unittest discover -s tests -t .
```

No model weights, audio devices or windows needed: models and VAD are
replaced by test doubles. The Silero test runs if onnxruntime is installed.

## Licences of the models

Whisper: MIT. OPUS-MT: CC-BY 4.0. **NLLB-200: CC-BY-NC 4.0, non-commercial
use only.** Silero VAD: MIT. LLM translators: EuroLLM Apache 2.0, TranslateGemma
Gemma terms of use, Hunyuan-MT Tencent licence (not reviewed); llama.cpp MIT.

## Platforms

Developed and measured on **Windows + NVIDIA**. Everything platform-specific
sits behind an interface, so another platform means adding an
implementation, not changing the pipeline.

Audio follows "one entrance, a driver per technology":

```
AudioSource (audio/base.py)          what the pipeline sees
  ├─ FileAudioSource (audio/file.py)   same everywhere
  └─ audio/capture/                     sound devices
       __init__.py          tables: platform -> driver; system_audio(), input_device()
       soundcard_driver.py  WASAPI (Windows), PulseAudio (Linux), CoreAudio inputs (macOS)
       <new>_driver.py      e.g. screencapturekit_driver.py for macOS system audio
```

A new driver is a module with a `Driver` class (`system_audio`,
`input_device`, `devices`) plus one line in the table; nothing else changes.

| Part | Where | Windows | Linux | macOS |
|---|---|---|---|---|
| System audio | `audio/capture/` | ✅ WASAPI loopback | via SoundCard driver, untested | ❌ no driver yet: use `--input-device` with BlackHole |
| Microphone / virtual device | `audio/capture/` | ✅ | via SoundCard driver, untested | via SoundCard driver, untested |
| Recognition, translation | `asr/`, `mt/` via `devices.py` | ✅ CUDA, CPU | CUDA, CPU (untested) | CPU only with CTranslate2; Metal needs a whisper.cpp / llama.cpp backend |
| Subtitle window | `ui/overlay.py` (Tk) | ✅ | untested | untested |
| Memory metrics | `metrics/recorder.py` | current | current (/proc) | peak (recorded as such) |

Next for other GPUs: a whisper.cpp backend (Vulkan for AMD/Intel, Metal for
Mac), to be measured against faster-whisper on NVIDIA first.

## Limits

- **All system audio at once**, not a chosen application.
- Whisper always encodes a 30 s window, however short the audio is. That is
  why drafts are costly, and why they only run in spare time.
- `large-v3-turbo` cannot translate to English by itself; with `--tgt en` a
  model like `small` or `large-v3` skips the translator, others use it.
