"""Score runs against a reference: WER for recognition, chrF for translation.

    python -m tools.evaluate runs/before runs/after
    python -m tools.evaluate runs/x --ref-src data/reference/benchmark.en.txt --ref-tgt data/reference/benchmark.ru.txt

Both scores are computed over the whole recording, so different phrase
boundaries between runs do not matter. Lower WER and higher chrF are better.
A single silver reference makes these a comparison signal, not a final grade.
"""
import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path

from tools.runs import describe, final_subtitles, load_summary

DEFAULT_SRC = Path("data/reference/benchmark.en.txt")
DEFAULT_TGT = Path("data/reference/benchmark.ru.txt")


def words(text: str) -> list[str]:
    """Lowercase words without punctuation; apostrophes inside words kept."""
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def edit_counts(reference: list[str], hypothesis: list[str]) -> dict[str, int]:
    """Levenshtein alignment: substitutions, deletions, insertions."""
    rows = len(reference) + 1
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]  # (cost, sub, del, ins)
    for i in range(1, rows):
        current = [(i, 0, i, 0)]
        for j in range(1, len(hypothesis) + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                best = previous[j - 1]
            else:
                sub, dele, ins = previous[j - 1], previous[j], current[j - 1]
                best = min(
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                )
            current.append(best)
        previous = current
    cost, sub, dele, ins = previous[-1]
    return {"errors": cost, "substitutions": sub, "deletions": dele, "insertions": ins,
            "reference_words": len(reference)}


def wer(reference: str, hypothesis: str) -> dict:
    counts = edit_counts(words(reference), words(hypothesis))
    counts["wer"] = counts["errors"] / max(1, counts["reference_words"])
    return counts


def _char_ngrams(text: str, n: int) -> Counter:
    text = "".join(text.split())  # chrF ignores whitespace
    return Counter(text[i:i + n] for i in range(len(text) - n + 1))


def chrf(reference: str, hypothesis: str, order: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (sacrebleu-style chrF, 0..100)."""
    precisions, recalls = [], []
    for n in range(1, order + 1):
        ref, hyp = _char_ngrams(reference, n), _char_ngrams(hypothesis, n)
        if not ref or not hyp:
            continue
        match = sum((ref & hyp).values())
        precisions.append(match / sum(hyp.values()))
        recalls.append(match / sum(ref.values()))
    if not precisions:
        return 0.0
    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    if p == 0 and r == 0:
        return 0.0
    return 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def evaluate(run, ref_src: str, ref_tgt: str | None) -> dict:
    finals = final_subtitles(run)
    source = " ".join(f["source_text"] for f in finals)
    target = " ".join(f["text"] or "" for f in finals)
    result = {"run": str(run), "phrases": len(finals), **wer(ref_src, source)}
    if ref_tgt is not None:
        result["chrf"] = chrf(ref_tgt, target)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--ref-src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--ref-tgt", type=Path, default=DEFAULT_TGT)
    args = parser.parse_args(argv)
    ref_src = args.ref_src.read_text(encoding="utf-8")
    ref_tgt = args.ref_tgt.read_text(encoding="utf-8") if args.ref_tgt.exists() else None
    print(f"{'run':<28} {'WER %':>7} {'sub':>4} {'del':>4} {'ins':>4} {'chrF':>6}  phrases  config")
    for run in args.runs:
        r = evaluate(run, ref_src, ref_tgt)
        chrf_text = f"{r['chrf']:6.1f}" if "chrf" in r else "     -"
        print(f"{Path(run).name:<28} {100 * r['wer']:7.2f} {r['substitutions']:4d} {r['deletions']:4d} "
              f"{r['insertions']:4d} {chrf_text}  {r['phrases']:7d}  {describe(load_summary(run))}")


if __name__ == "__main__":
    main()
