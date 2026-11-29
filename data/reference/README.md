# Reference for data/benchmark.wav (silver, needs a listening pass)

- `benchmark.en.txt` — what is said. Built from an offline large-v3-turbo pass
  (beam 5, full context) cross-checked against streaming output. Not verified
  by ear. Uncertain spots:
  - 0:52 "Chapter 1. Tanxiety" (missed by the offline pass, heard by streaming)
  - 1:41 "You moved the **boss**" (offline heard "bars")
  - 1:54 "let's **kick** him" (streaming heard "let's get-")
  - 2:24 "one **fateful** night" (both passes heard "faithful")
- `benchmark.ru.txt` — human-style reference translation, one line per English
  line. Written by Claude; a native speaker should review it.

Evaluate with `python -m tools.evaluate runs/<run>`. Scores against a single
reference are a rough signal: use them to compare configurations, not as an
absolute quality number. Fix this reference first if you change it — scores
from different reference versions are not comparable.
