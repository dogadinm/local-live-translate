import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from live_translate.audio.file import FileAudioSource
from live_translate.events import AudioChunk, AudioStreamEnded
from live_translate.profiles import PROFILES, with_overrides
from tools.evaluate import chrf, wer, words


class ProfileTests(unittest.TestCase):
    def test_overrides_coerce_types_and_nest(self):
        p = with_overrides(PROFILES["desktop-gpu"], ["asr_model=small", "asr_beam=5", "asr_context=true",
                                                     "segmenter.silence_ms=500", "max_final_lag_s=3.5"])
        self.assertEqual((p.asr_model, p.asr_beam, p.asr_context, p.segmenter.silence_ms, p.max_final_lag_s),
                         ("small", 5, True, 500, 3.5))
        self.assertEqual(PROFILES["desktop-gpu"].asr_beam, 2)  # original untouched

    def test_bad_overrides_are_rejected(self):
        for bad in (["nope=1"], ["asr_beam"], ["segmenter=1"], ["asr_context=maybe"], ["mt=google"],
                    ["segmenter.neg_threshold=0.9"]):
            with self.assertRaises(ValueError, msg=bad):
                with_overrides(PROFILES["desktop-gpu"], bad)


class EvaluateTests(unittest.TestCase):
    def test_words_normalisation(self):
        self.assertEqual(words("I'm   kinda NEW... “Really”?"), ["i'm", "kinda", "new", "really"])

    def test_wer_counts(self):
        r = wer("the cat sat on the mat", "the cat sat on mat today")
        self.assertEqual((r["deletions"], r["insertions"], r["substitutions"]), (1, 1, 0))
        self.assertAlmostEqual(r["wer"], 2 / 6)
        self.assertEqual(wer("a b", "a b")["wer"], 0)

    def test_chrf_bounds(self):
        self.assertAlmostEqual(chrf("привет мир", "привет мир"), 100)
        self.assertEqual(chrf("привет", ""), 0)
        self.assertLess(chrf("кризис личности", "проблемы с личностью"), chrf("кризис личности", "кризис личностей"))


class FileSourceTests(unittest.TestCase):
    def test_reads_blocks_with_timestamps_then_eof(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "a.wav"
            with wave.open(str(path), "wb") as writer:
                writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                writer.writeframes(np.arange(4000, dtype="<i2").tobytes())
            source = FileAudioSource(path, realtime=False)
            source.start()
            events = [source.queue.get(timeout=2) for _ in range(4)]
            source.stop()
            self.assertTrue(all(isinstance(e, AudioChunk) for e in events[:3]))
            self.assertEqual([len(e.samples) for e in events[:3]], [1600, 1600, 800])
            self.assertAlmostEqual(events[1].started_at - events[0].started_at, 0.1)
            self.assertIsInstance(events[3], AudioStreamEnded)
            self.assertTrue(events[3].source_finished)

    def test_rejects_wrong_format(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "a.wav"
            with wave.open(str(path), "wb") as writer:
                writer.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
                writer.writeframes(b"\0" * 400)
            with self.assertRaises(ValueError):
                FileAudioSource(path)


class GpuParseTests(unittest.TestCase):
    def test_parse_handles_missing_values(self):
        from live_translate.metrics.gpu import parse
        rows = parse("GPU-1, RTX, 4051, 37\nGPU-2, Other, [N/A], [N/A]\nbroken\n")
        self.assertEqual(rows[0], {"uuid": "GPU-1", "name": "RTX", "memory_used_mib": 4051.0,
                                   "utilization_percent": 37.0})
        self.assertIsNone(rows[1]["memory_used_mib"])
        self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()


class HardwareTests(unittest.TestCase):
    def hardware(self, **available):
        from live_translate.hardware import Accelerator, Hardware
        used = {"cuda": True, "cpu": True}
        return Hardware("win32", "AMD64", 8, tuple(
            Accelerator(name, available.get(name, name == "cpu"), "test", used=used.get(name, False))
            for name in ("cuda", "vulkan", "metal", "cpu")))

    def test_cuda_picks_desktop(self):
        from live_translate.hardware import choose_profile
        self.assertEqual(choose_profile(self.hardware(cuda=True))[0], "desktop-gpu")

    def test_no_cuda_picks_laptop_and_mentions_unused_gpu(self):
        from live_translate.hardware import choose_profile
        name, reason = choose_profile(self.hardware(vulkan=True))
        self.assertEqual(name, "laptop-cpu")
        self.assertIn("vulkan available but not used yet", reason)

    def test_cli_auto_and_explicit_profiles(self):
        from live_translate.cli import build_profile, parse_args
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            auto = build_profile(parse_args([]), detect=lambda: self.hardware())
        self.assertEqual(auto.name, "laptop-cpu")
        explicit = build_profile(parse_args(["--profile", "desktop-gpu"]),
                                 detect=lambda: self.fail("must not detect"))
        self.assertEqual(explicit.name, "desktop-gpu")

    def test_probes_run_on_this_machine(self):
        from live_translate.hardware import detect
        hardware = detect()
        self.assertTrue(hardware.has("cpu"))
        self.assertEqual([a.name for a in hardware.accelerators], ["cuda", "vulkan", "metal", "cpu"])


class ReviewTests(unittest.TestCase):
    def make_run(self, root, name, texts, sources=("One.", "Two.")):
        run = Path(root) / name
        run.mkdir()
        (run / "summary.json").write_text(json.dumps({"metadata": {"profile": {"name": "retranslate", "mt": name}}}))
        with (run / "events.jsonl").open("w", encoding="utf-8") as f:
            for i, (source, text) in enumerate(zip(sources, texts)):
                f.write(json.dumps({"event": "display", "meta": {"phrase_id": i + 1, "is_final": True,
                                                                 "started_at": float(i)},
                                    "source_text": source, "text": text}) + "\n")
        return str(run)

    def test_identical_translations_are_merged_and_systems_hidden_in_markup(self):
        from tools.review import build
        with tempfile.TemporaryDirectory() as temp:
            a = self.make_run(temp, "a", ["Раз.", "Два."])
            b = self.make_run(temp, "b", ["Раз.", "Двa!"])
            page = build(Path(temp) / "review", [a, b]).read_text(encoding="utf-8")
            data = json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])
        self.assertEqual(data["systems"], ["a", "b"])
        self.assertEqual([len(item["candidates"]) for item in data["items"]], [1, 2])
        self.assertEqual(data["items"][0]["candidates"][0]["systems"], ["a", "b"])

    def test_runs_with_different_sentences_are_rejected(self):
        from tools.review import build
        with tempfile.TemporaryDirectory() as temp:
            a = self.make_run(temp, "a", ["Раз.", "Два."])
            b = self.make_run(temp, "b", ["Раз.", "Два."], sources=("One.", "Other."))
            with self.assertRaises(SystemExit):
                build(Path(temp) / "review", [a, b])


class TranslatorSwitchTests(unittest.TestCase):
    def test_switching_translator_resets_model_unless_given(self):
        base = PROFILES["desktop-gpu"]
        self.assertEqual((base.mt, base.mt_model), ("llm", "hy-mt2-7b"))
        self.assertEqual(with_overrides(base, ["mt=nllb"]).mt_model, "")
        self.assertEqual(with_overrides(base, ["mt_model=translategemma-12b"]).mt_model, "translategemma-12b")
        self.assertEqual(with_overrides(base, ["mt=llm", "mt_model=eurollm-9b"]).mt_model, "eurollm-9b")
        with self.assertRaises(ValueError):  # llm without a model is still an error
            with_overrides(PROFILES["laptop-cpu"], ["mt=llm"])

    def test_draft_translator_setting(self):
        from live_translate.engines import create_draft_translator
        base = with_overrides(PROFILES["desktop-gpu"], ["mt_draft=opus", "mt_draft_model=some/dir"])
        self.assertEqual(with_overrides(base, ["mt_draft=nllb"]).mt_draft_model, "")
        self.assertEqual(with_overrides(base, ["mt_draft="]).mt_draft, "")
        for bad in (["mt_draft=google"], ["mt_draft=llm"]):
            with self.assertRaises(ValueError):
                with_overrides(base, bad)
        # No separate translator when drafts use mt or are not translated at all.
        self.assertIsNone(create_draft_translator(with_overrides(base, ["mt_draft="])))
        self.assertIsNone(create_draft_translator(with_overrides(base, ["translate_drafts=false"])))

    def test_auto_prompt_mode_follows_the_catalog(self):
        from live_translate.mt.llm_catalog import MODELS
        self.assertEqual(MODELS["hy-mt2-7b"].prompt_mode, "plain")
        self.assertEqual(MODELS["translategemma-12b"].prompt_mode, "subtitle")
