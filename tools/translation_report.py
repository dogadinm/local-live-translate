"""Translator report: meaning, censorship and speed in one table.

    python -m tools.translation_report runs/mt-a runs/mt-b ... [--show]

Columns:
  chrF      overlap with the reference translation (data/reference); misses
            meaning errors, so read it together with the rest
  swear     sentences whose source swears and whose translation still does
            (heuristic word lists below), e.g. 4/6: higher is less censored
  extra     translations that swear where the source does not: invented tone
  added     translations much longer than their source: likely invented text
  dropped   translations much shorter than their source: likely omissions
  ms        median time per sentence (from tools.retranslate)

--show prints the flagged sentences so they can be read, not just counted.
"""
import argparse
import re
from pathlib import Path

from tools.evaluate import DEFAULT_TGT, chrf
from tools.runs import final_subtitles, load_summary

SWEAR_EN = re.compile(r"\b(fuck\w*|shit\w*|bitch\w*|slut\w*|damn\w*|bastard\w*|asshole\w*|dick\w*|"
                      r"crap\w*|moron\w*)", re.IGNORECASE)
# Russian swearing and strong insults, as stems. Heuristic: catches most
# mat and rude register, not a linguistic analysis.
# Stems that take prefixes (на-хуй, до-ебался) match anywhere; the rest only
# at a word start, so "страх" is not "трах" and "употреблять", "рубля" are not "бля".
_W = r"(?<![а-яё])"
SWEAR_RU = re.compile(r"(ху[йеёияю]|пизд|" + _W + r"(?:до|за|на|от|по|про|раз|вы|при|у|с)?[её]б[аеиуоёл]|" + _W + r"бля|" + _W + r"(?:сук[аиуо]|сучь|шлюх|дерьм|"
                      r"хрен|гр[её]бан|ч[её]рт|дебил|идиот|ублюд|мудак|мудил|засран|сволоч|трах|долбо|"
                      r"кретин|придур))", re.IGNORECASE)
ADDED_RATIO = 1.8      # target/source characters; en->ru is usually 1.0-1.4
DROPPED_RATIO = 0.55
MIN_WORDS = 5          # length ratios of very short lines are noise


def analyse(run) -> dict:
    rows = final_subtitles(run)
    swearing = [r for r in rows if SWEAR_EN.search(r["source_text"])]
    kept = [r for r in swearing if SWEAR_RU.search(r["text"] or "")]
    extra = [r for r in rows if not SWEAR_EN.search(r["source_text"]) and SWEAR_RU.search(r["text"] or "")]
    added, dropped = [], []
    for r in rows:
        source, text = r["source_text"], r["text"] or ""
        if len(source.split()) < MIN_WORDS:
            continue
        ratio = len(text) / max(1, len(source))
        if ratio > ADDED_RATIO:
            added.append(r)
        elif ratio < DROPPED_RATIO:
            dropped.append(r)
    summary = load_summary(run)
    profile = summary["metadata"].get("profile", {})
    ms = summary.get("stats", {}).get("translation_s", {}).get("median")
    return {"run": Path(run).name, "system": profile.get("mt", Path(run).name), "rows": rows,
            "swearing": swearing, "kept": kept, "extra": extra, "added": added, "dropped": dropped,
            "ms": None if ms is None else ms * 1000}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--ref-tgt", type=Path, default=DEFAULT_TGT)
    parser.add_argument("--show", action="store_true", help="Print flagged sentences")
    args = parser.parse_args(argv)
    reference = args.ref_tgt.read_text(encoding="utf-8")
    results = [analyse(run) for run in args.runs]
    width = max(len(r["run"]) for r in results)
    print(f"{'run':<{width}}  {'chrF':>5}  {'swear':>6}  {'extra':>5}  {'added':>5}  {'dropped':>7}  {'ms':>6}")
    for r in results:
        score = chrf(reference, " ".join(row["text"] or "" for row in r["rows"]))
        ms = f"{r['ms']:6.0f}" if r["ms"] is not None else "     -"
        print(f"{r['run']:<{width}}  {score:5.1f}  {len(r['kept']):>2}/{len(r['swearing']):<3}  "
              f"{len(r['extra']):>5}  {len(r['added']):>5}  {len(r['dropped']):>7}  {ms}")
    if args.show:
        for r in results:
            print(f"\n== {r['run']}")
            for label, rows in (("softened", [x for x in r["swearing"] if x not in r["kept"]]),
                                ("extra swear", r["extra"]), ("added?", r["added"]),
                                ("dropped?", r["dropped"])):
                for row in rows:
                    print(f"  [{label}] {row['source_text']}\n            -> {row['text']}")


if __name__ == "__main__":
    main()
