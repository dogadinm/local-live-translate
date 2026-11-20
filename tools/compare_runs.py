"""Side-by-side speed and resource numbers for runs (current and baseline-v1 formats).

    python -m tools.compare_runs runs/before runs/after

"busy" is total model time divided by processing time: how much of the
device the subtitles occupy. It is what has to shrink for a laptop.
"""
import argparse
from pathlib import Path

from tools.runs import busy_seconds, describe, load_summary

ROWS = [
    ("first subtitle after phrase start, s", "first_display_since_phrase_start_s", "median"),
    ("  p95", "first_display_since_phrase_start_s", "p95"),
    ("final shown after phrase end, s", "display_final_lag_s", "median"),
    ("  p95", "display_final_lag_s", "p95"),
    ("draft shown after its audio, s", "display_draft_lag_s", "median"),
    ("recognition call, s", "recognition_s", "median"),
    ("  p95", "recognition_s", "p95"),
    ("translation call, s", "translation_s", "median"),
    ("RAM, MB (max)", "rss_mb", "max"),
    ("CPU, % of one core (median)", "cpu_percent_one_core", "median"),
]
COUNTS = ["segments_final", "segments_draft", "recognition_calls", "translation_calls",
          "displayed_final", "displayed_draft"]


def gpu_stat(summary: dict, suffix: str, field: str):
    values = [stat[field] for name, stat in summary["stats"].items()
              if name.startswith("gpu_") and name.endswith(suffix) and stat[field] is not None]
    return max(values) if values else None


def fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}" if abs(value) < 100 else f"{value:.0f}"
    return str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args(argv)
    summaries = [load_summary(run) for run in args.runs]
    width = max(14, *(len(Path(r).name) for r in args.runs))
    label_width = 40

    def row(label, values):
        print(f"{label:<{label_width}}" + "".join(f"{fmt(v):>{width + 2}}" for v in values))

    print(f"{'':<{label_width}}" + "".join(f"{Path(r).name:>{width + 2}}" for r in args.runs))
    for run, summary in zip(args.runs, summaries):
        print(f"  {Path(run).name}: {describe(summary)} [{summary['outcome']}]")
    print()
    row("processing, s", [s.get("processing_s") for s in summaries])
    for name in COUNTS:
        row(name, [s["counts"].get(name, 0) for s in summaries])
    row("finals not displayed", [s.get("finals_not_displayed") for s in summaries])
    print()
    for label, key, field in ROWS:
        row(label, [s["stats"].get(key, {}).get(field) for s in summaries])
    row("GPU memory, MiB (max, whole card)", [gpu_stat(s, "_memory_mib", "max") for s in summaries])
    row("GPU utilisation, % (median)", [gpu_stat(s, "_utilization_percent", "median") for s in summaries])
    busy = [busy_seconds(run) for run in args.runs]
    row("model busy, % of processing time",
        [100 * (b.get("recognition", 0) + b.get("translation", 0)) / s["processing_s"]
         if s.get("processing_s") else None for b, s in zip(busy, summaries)])
    if any("draft_translation" in b for b in busy):
        row("draft translator busy, % (own device)",
            [100 * b.get("draft_translation", 0) / s["processing_s"] if s.get("processing_s") else None
             for b, s in zip(busy, summaries)])

    mismatched = {key for s in summaries for key in ("audio_sha256", "source_language", "target_language")
                  if s["metadata"].get(key) != summaries[0]["metadata"].get(key)}
    if mismatched:
        print(f"\nWARNING: runs differ in {', '.join(sorted(mismatched))}; numbers are not comparable")
    if any(s["outcome"] != "completed" for s in summaries):
        print("WARNING: some runs did not complete")
    if any(not s["metadata"].get("realtime", True) for s in summaries):
        print("NOTE: --fast runs have no real-time latency; compare their quality, not timings")


if __name__ == "__main__":
    main()
