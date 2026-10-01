"""Warmup lifecycle and instrumentation, without loading real model weights."""
import json
import tempfile
import threading
import unittest
from types import SimpleNamespace

from app import ApplicationController
from config import ProcessingSettings
from metrics import Metrics
from test_app import FakeOverlay, FakeSource


class WarmupTests(unittest.TestCase):
    def test_capture_and_measurement_start_only_after_both_warmups(self):
        with tempfile.TemporaryDirectory() as directory:
            metrics = Metrics(directory)
            source, overlay = FakeSource(), FakeOverlay()
            calls = []

            def warmup(name):
                def run(settings):
                    self.assertFalse(source.started.is_set())
                    self.assertIsNone(metrics._processing_started)
                    self.assertEqual(settings.target_language, "ru")
                    calls.append(name)
                return run

            app = ApplicationController(source, overlay,
                lambda: SimpleNamespace(warmup=warmup("recognition")),
                lambda: SimpleNamespace(warmup=warmup("translation")), metrics=metrics)
            try:
                app.start()
                self.assertTrue(source.started.wait(2))
            finally:
                app.stop()
            self.assertEqual(calls, ["recognition", "translation"])
            report = json.loads((metrics.directory / "summary.json").read_text())
            self.assertEqual(report["metadata"]["warmup"], "pre-capture-v1")
            self.assertEqual(report["counts"]["warmup_recognition_calls"], 1)
            self.assertEqual(report["counts"]["warmup_translation_calls"], 1)
            self.assertNotIn("recognition_calls", report["counts"])
            self.assertNotIn("translation_calls", report["counts"])
            self.assertEqual(overlay.messages, [])

    def test_failure_in_either_warmup_prevents_capture(self):
        for failed_stage in ("recognition", "translation"):
            with self.subTest(stage=failed_stage):
                source, overlay = FakeSource(), FakeOverlay()

                def warmup(name):
                    def run(settings):
                        if name == failed_stage:
                            raise RuntimeError("warmup failed")
                    return run

                app = ApplicationController(source, overlay,
                    lambda: SimpleNamespace(warmup=warmup("recognition")),
                    lambda: SimpleNamespace(warmup=warmup("translation")))
                try:
                    app.start()
                    self.assertTrue(overlay.failed.wait(2))
                finally:
                    app.stop()
                self.assertFalse(source.started.is_set())
                self.assertIn("Warmup", overlay.statuses[-1].message)

    def test_close_during_warmup_does_not_start_source_or_second_warmup(self):
        source, overlay = FakeSource(), FakeOverlay()
        entered, release = threading.Event(), threading.Event()
        second = []

        def warmup(settings):
            entered.set()
            release.wait(3)

        app = ApplicationController(source, overlay,
            lambda: SimpleNamespace(warmup=warmup),
            lambda: SimpleNamespace(warmup=lambda settings: second.append(True)))
        try:
            app.start()
            self.assertTrue(entered.wait(2))
            app.stop()
        finally:
            release.set()
            app.stop()
        self.assertFalse(source.started.is_set())
        self.assertEqual(second, [])

    def test_whisper_warmup_consumes_lazy_decoding_and_initializes_vad(self):
        from transcriber import Transcriber
        engine = Transcriber.__new__(Transcriber)
        engine._can_translate = True
        calls, decoded = [], []

        def infer(audio, **kwargs):
            self.assertEqual(len(audio), 16000)
            calls.append(kwargs)

            def segments():
                decoded.append(True)
                yield SimpleNamespace(text="unused warmup text")

            return segments(), SimpleNamespace(language="en")

        engine.model = SimpleNamespace(transcribe=infer)
        engine.warmup(ProcessingSettings("en", "ru"))
        self.assertEqual([call["vad_filter"] for call in calls], [False, True])
        self.assertEqual(len(decoded), 2)

    def test_nllb_warmup_never_bypasses_and_uses_separate_metric_stage(self):
        from translator import Translator
        engine = Translator.__new__(Translator)
        calls = []
        engine._translate = lambda text, source, target, **kw: calls.append((text, source, target, kw))
        for target in ("en", "ru", "cs"):
            engine.warmup(ProcessingSettings(target_language=target))
        for text, source, target, options in calls:
            self.assertTrue(text)
            self.assertNotEqual(source, target)
            self.assertEqual(options["metric_stage"], "warmup_nllb")


if __name__ == "__main__":
    unittest.main(verbosity=2)
