import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import wave
from dataclasses import asdict

import numpy as np

from audit_subtitles import audit, replay


class AuditTests(unittest.TestCase):
    def test_audio_alignment_clips_html_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "input.wav"
            samples = (.2 * np.sin(2 * np.pi * 180 * np.arange(32000) / 16000))
            pcm = (samples * 32767).astype("<i2").tobytes()
            with wave.open(str(wav), "wb") as writer:
                writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                writer.writeframes(pcm)
            segments = replay(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768)
            segment = next(iter(segments.values()))
            for name in ("before", "after"):
                run = root / name
                run.mkdir()
                report = {"metadata": {"audio_sha256": hashlib.sha256(wav.read_bytes()).hexdigest()}, "counts": {}}
                (run / "summary.json").write_text(json.dumps(report))
                event = {"event": "display", "meta": asdict(segment.meta), "source_text": name, "text": "<script>"}
                (run / "events.jsonl").write_text(json.dumps(event))
            # No model is needed for a plain review.
            result = audit(wav, root / "before", root / "after", root / "review")
            self.assertEqual(result["different"], 1)
            self.assertIn("&lt;script&gt;", (root / "review/review.html").read_text(encoding="utf-8"))
            with wave.open(str(root / "review/phrase-001.wav"), "rb") as reader:
                self.assertEqual(reader.readframes(reader.getnframes()), pcm)
            with self.assertRaises(FileExistsError):
                audit(wav, root / "before", root / "after", root / "review")
            report["metadata"]["audio_sha256"] = "wrong"
            (root / "after/summary.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                audit(wav, root / "before", root / "after", root / "invalid")


if __name__ == "__main__":
    unittest.main()
