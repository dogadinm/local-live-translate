"""Read run directories written by live_translate, including runs made by the
app before the rewrite (git tag baseline-v1), such as runs/quality-01."""
import json
from pathlib import Path


def load_summary(run) -> dict:
    return json.loads((Path(run) / "summary.json").read_text(encoding="utf-8"))


def load_events(run) -> list[dict]:
    with (Path(run) / "events.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def final_subtitles(run) -> list[dict]:
    """Displayed finals in speech order, one per phrase (the last one shown)."""
    finals = {}
    for event in load_events(run):
        if event["event"] == "display" and event["meta"]["is_final"] and event.get("source_text"):
            meta = event["meta"]
            finals[(meta.get("stream_id"), meta["phrase_id"])] = event
    return sorted(finals.values(), key=lambda e: e["meta"]["started_at"])


def busy_seconds(run) -> dict[str, float]:
    """Total model time per stage, from individual call records."""
    totals: dict[str, float] = {}
    for event in load_events(run):
        if event["event"] == "call" and event.get("meta") is not None:
            totals[event["stage"]] = totals.get(event["stage"], 0.0) + event["duration_s"]
    return totals


def describe(summary: dict) -> str:
    meta = summary.get("metadata", {})
    if "profile" in meta:
        profile = meta["profile"]
        return (f"{profile['name']}: {profile.get('mode', 'phrases')}, "
                f"{profile['asr_model']} + {profile['mt']}")
    return f"baseline-v1: {meta.get('whisper')} {meta.get('recognition_compute_type', '')} + nllb"
