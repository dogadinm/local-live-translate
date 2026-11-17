"""Build a local audio/text review of two benchmark runs; never changes the pipeline."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import wave

import numpy as np

from audio import SAMPLE_RATE, SpeechSegmenter
from audio_sources import FileAudioSource
from config import ProcessingSettings
from events import AudioChunk


def read_finals(directory):
    events = [json.loads(line) for line in (Path(directory) / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    finals = [e for e in events if e["event"] == "display" and e["meta"]["is_final"]]
    keys = [e["meta"]["phrase_id"] for e in finals]
    if len(set(keys)) != len(keys) or len({e["meta"]["stream_id"] for e in finals}) > 1:
        raise ValueError("Audit requires a single file stream with unique final phrase IDs")
    return dict(zip(keys, finals))


def replay(samples):
    segmenter = SpeechSegmenter()
    finals = {}
    for offset in range(0, len(samples), 1600):
        for event in segmenter.push(AudioChunk("audit", offset / SAMPLE_RATE, SAMPLE_RATE, samples[offset:offset + 1600])):
            if event.meta.is_final:
                finals[event.meta.phrase_id] = event
    for event in segmenter.finish():
        finals[event.meta.phrase_id] = event
    return finals


def audit(audio, before, after, output, recognize_context=False):
    reports = [json.loads((Path(d) / "summary.json").read_text(encoding="utf-8")) for d in (before, after)]
    audio = Path(audio)
    fingerprint = hashlib.sha256(audio.read_bytes()).hexdigest()
    for report in reports:
        if report["metadata"].get("audio_sha256") != fingerprint:
            raise ValueError("WAV fingerprint differs from run or is missing")
        if report["counts"].get("settings_changes", 0):
            raise ValueError("Runs with settings changes are not supported")
    left, right = read_finals(before), read_finals(after)
    if left.keys() != right.keys():
        raise ValueError("Final phrase IDs differ; cannot align this audit automatically")
    with wave.open(str(audio), "rb") as reader:
        FileAudioSource._validate(reader)
        pcm = reader.readframes(reader.getnframes())
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    segments = replay(samples)
    for phrase, event in left.items():
        segment = segments[phrase]
        for actual in (event, right[phrase]):
            meta = actual["meta"]
            if (meta["revision"] != segment.meta.revision or
                abs(meta["ended_at"] - meta["started_at"] - len(segment.samples) / SAMPLE_RATE) > .001):
                raise ValueError("Segmentation differs from recorded run; cannot locate audio safely")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    recognizer = None
    if recognize_context:
        from transcriber import Transcriber
        recognizer = Transcriber(reports[0]["metadata"]["whisper"], compute_type="float16")
    settings = ProcessingSettings(reports[0]["metadata"].get("source_language"), reports[0]["metadata"].get("target_language", "ru"))
    rows = []
    for phrase, a in left.items():
        b = right[phrase]
        if (a["source_text"], a["text"]) == (b["source_text"], b["text"]):
            continue
        segment = segments[phrase]
        start, end = segment.meta.started_at, segment.meta.ended_at
        lo, hi = max(0, round((start - 2) * SAMPLE_RATE)), min(len(samples), round((end + 2) * SAMPLE_RATE))
        clip = f"phrase-{phrase:03d}.wav"
        with wave.open(str(output / clip), "wb") as writer:
            writer.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            writer.writeframes(pcm[lo * 2:hi * 2])
        row = {"phrase_id": phrase, "start_s": start, "end_s": end,
               "near_six_second_limit": 5.97 <= end - start <= 6.06,
               "clip_start_s": lo / SAMPLE_RATE, "clip": clip,
               "before_source": a["source_text"], "after_source": b["source_text"],
               "before_translation": a["text"], "after_translation": b["text"]}
        if recognizer:
            row["context_asr"] = recognizer.transcribe(samples[lo:hi], partial=False, settings=settings).text
        rows.append(row)
        print(f"Reviewed phrase {phrase}: {start:.2f}-{end:.2f}s", flush=True)
    result = {"before": str(before), "after": str(after), "finals": len(left), "different": len(rows),
              "note": "Context ASR is another model prediction, not ground truth. Clips include up to 2s on either side. Six-second proximity is a heuristic, not proof of a forced cut.", "phrases": rows}
    (output / "review.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    esc = html.escape
    sections = []
    for row in rows:
        table = ''.join(f'<tr><th>{label}</th><td>{esc(row[a])}</td><td>{esc(row[b])}</td></tr>' for label, a, b in (
            ("ASR", "before_source", "after_source"), ("Translation", "before_translation", "after_translation")))
        context = f'<p>Context ASR (not ground truth): {esc(row["context_asr"])}</p>' if "context_asr" in row else ''
        sections.append(f'<section><h2>Phrase {row["phrase_id"]}: {row["start_s"]:.2f}–{row["end_s"]:.2f}s</h2>'
                        f'<p>Near 6s limit: {row["near_six_second_limit"]}. Clip starts at {row["clip_start_s"]:.2f}s.</p>'
                        f'<audio controls preload="none" src="{row["clip"]}"></audio>'
                        f'<table><tr><th></th><th>Before</th><th>After</th></tr>{table}</table>{context}</section>')
    document = '<!doctype html><meta charset="utf-8"><title>Subtitle review</title><style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:16px}td,th{border:1px solid #bbb;padding:12px;width:45%;vertical-align:top}table{border-collapse:collapse;width:100%}section{margin:40px 0}audio{width:100%}</style>'
    document += f'<h1>Subtitle review: {len(rows)} / {len(left)} differ</h1><p>{esc(str(before))} → {esc(str(after))}</p><p>{esc(result["note"])}</p>' + ''.join(sections)
    (output / "review.html").write_text(document, encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("output")
    parser.add_argument("--recognize-context", action="store_true", help="Load FP16 Whisper for diagnostic context ASR")
    args = parser.parse_args()
    audit(args.audio, args.before, args.after, args.output, args.recognize_context)
