# Legacy app (before the core rewrite)

Kept unchanged (tag `baseline-v1`) so new runs can be compared with it. Run it
from this directory:

```
cd legacy
python main.py --audio-file ../data/benchmark.wav --src en --tgt ru --metrics ../runs/legacy-xx
python -m unittest test_audio_sources test_app test_metrics test_scheduling test_warmup test_compute_gpu test_segmenter test_pause_segmentation test_translation_text test_audit_subtitles
```

`python -m tools.compare_runs` and `python -m tools.evaluate` (from the repo
root) read its runs. Delete this directory once the new app has replaced it.
