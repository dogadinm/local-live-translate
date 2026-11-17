"""Translate the recognised sentences of an existing run again, with another translator.

    python -m tools.retranslate runs/stream-03 runs/mt-opus --set mt=opus
    python -m tools.retranslate runs/stream-03 runs/mt-gemma --set mt=llm --set mt_model=translategemma-4b
    python -m tools.evaluate runs/stream-03 runs/mt-opus runs/mt-gemma

Every translator gets exactly the same source sentences in the same order,
so differences in chrF come from translation alone (WER stays identical).
Writes a run directory that tools.evaluate reads; timings are per call,
on an otherwise idle GPU, not live latency.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from live_translate.engines import create_translator
from live_translate.profiles import PROFILES, as_dict, with_overrides
from tools.runs import final_subtitles, load_summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="Run whose final subtitles provide the source sentences")
    parser.add_argument("output", help="New run directory")
    parser.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                        help="Translator settings, e.g. mt=llm mt_model=translategemma-4b mt_context=2")
    args = parser.parse_args(argv)

    source_summary = load_summary(args.run)
    finals = final_subtitles(args.run)
    profile = with_overrides(PROFILES["desktop-gpu"], args.set)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    started = time.monotonic()
    translator = create_translator(profile)
    load_s = time.monotonic() - started
    try:
        translator.warmup()
        rows, durations = [], []
        for event in finals:
            source, target = event["source_language"], event["target_language"]
            t0 = time.monotonic()
            text = translator.translate(event["source_text"], source, target)
            durations.append(time.monotonic() - t0)
            rows.append({**event, "text": text})
            print(f"{event['source_text']}\n  -> {text}", flush=True)
        described = translator.describe()
    finally:
        close = getattr(translator, "close", None)
        if close:
            close()

    with (output / "events.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    asr_profile = source_summary["metadata"].get("profile", {})
    summary = {
        "schema_version": 2, "outcome": "completed",
        "metadata": {**{k: v for k, v in source_summary["metadata"].items() if k != "profile"},
                     "profile": {**as_dict(profile), "name": "retranslate",
                                 "mode": asr_profile.get("mode", "?"),
                                 "asr_model": asr_profile.get("asr_model", "?"),
                                 "mt": profile.mt + (f":{profile.mt_model}" if profile.mt == "llm" else "")
                                       + (f" ctx{profile.mt_context}" if profile.mt_context else "")},
                     "translator": described, "retranslated_from": str(args.run)},
        "processing_s": sum(durations), "counts": {"translation_calls": len(durations)},
        "finals_not_displayed": 0,
        "stats": {"translation_s": {"count": len(durations), "median": statistics.median(durations),
                                    "p95": sorted(durations)[max(0, int(len(durations) * .95) - 1)],
                                    "max": max(durations), "total": sum(durations)},
                  "load_translation_s": {"count": 1, "median": load_s, "p95": load_s, "max": load_s,
                                         "total": load_s}},
        "notes": ["Offline re-translation of another run's recognised sentences; per-call timings."],
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(rows)} sentences, median {statistics.median(durations) * 1000:.0f} ms, "
          f"total {sum(durations):.1f} s, load {load_s:.1f} s -> {output}")


if __name__ == "__main__":
    main()
