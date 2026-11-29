import queue
import tempfile
import threading
import unittest
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

from live_translate.app import App
from live_translate.audio.file import FileAudioSource
from live_translate.core.pipeline import PhrasePipeline
from live_translate.events import AudioStreamEnded, Settings
from live_translate.profiles import PROFILES, SegmenterConfig
from live_translate.ui.console import ConsoleOutput
from tests.helpers import Collector, FakeRecognizer, FakeTranslator, LoudnessVad, chunks, silence, speech

PROFILE = replace(PROFILES["desktop-gpu"], mode="phrases",
                  segmenter=SegmenterConfig(draft_every_ms=800, min_draft_ms=1000))
TWO_PHRASES = np.concatenate([silence(0.5), speech(2.5), silence(1), speech(1.5), silence(1)])


class Harness:
    def __init__(self, profile=PROFILE, recognizer=None, translator=None, settings=Settings("en", "ru"),
                 draft_translator=None):
        self.settings = settings
        self.subtitles = Collector()
        self.finished = threading.Event()
        self.recognizer = recognizer or FakeRecognizer()
        self.translator = translator or FakeTranslator()
        self.pipeline = PhrasePipeline(profile, self.recognizer, self.translator,
                                 get_settings=lambda: self.settings, on_subtitle=self.subtitles,
                                 on_finished=self.finished.set, make_vad=LoudnessVad, clock=lambda: 0.0,
                                 draft_translator=draft_translator)

    def feed(self, audio, stream_id="s1", run_between=False):
        for chunk in chunks(audio, stream_id=stream_id):
            self.pipeline.ingest(chunk)
            if run_between:
                self.run()

    def end(self):
        self.pipeline.ingest(AudioStreamEnded("s1", source_finished=True))

    def run(self):
        """Run queued work on this thread until the scheduler is empty."""
        while True:
            ran = False
            for lane in self.pipeline.scheduler.lanes:
                job = self.pipeline.scheduler.next(lane, timeout=0)
                if job is not None:
                    try:
                        job.run()
                    finally:
                        self.pipeline.scheduler.done(job)
                    ran = True
            if not ran:
                return


class PipelineTests(unittest.TestCase):
    def test_finals_are_recognised_translated_and_finish_fires(self):
        h = Harness()
        h.feed(TWO_PHRASES)
        h.end()
        h.run()
        finals = h.subtitles.finals()
        self.assertEqual([s.phrase.phrase_id for s in finals], [1, 2])
        self.assertEqual(finals[0].text, "ru:HELLO WORLD")
        self.assertEqual(finals[0].source_text, "hello world")
        self.assertTrue(h.finished.is_set())

    def test_drafts_run_only_in_idle_time_and_newest_wins(self):
        h = Harness()
        h.feed(TWO_PHRASES)  # nothing runs while feeding: drafts pile into one slot
        h.end()
        h.run()
        draft_calls = [c for c in h.recognizer.calls if c["draft"]]
        self.assertEqual(draft_calls, [])  # every draft was superseded by its final
        h2 = Harness()
        h2.feed(TWO_PHRASES, run_between=True)  # idle device: drafts do run
        self.assertTrue(any(c["draft"] for c in h2.recognizer.calls))
        self.assertTrue(any(not s.phrase.is_final for s in h2.subtitles.items))

    def test_untranslated_drafts_show_source_text(self):
        h = Harness(profile=replace(PROFILE, translate_drafts=False))
        h.feed(TWO_PHRASES, run_between=True)
        drafts = [s for s in h.subtitles.items if not s.phrase.is_final]
        self.assertTrue(drafts and all(s.text is None for s in drafts))
        self.assertTrue(all(call[0] == "hello world" for call in h.translator.calls))

    def test_settings_change_skips_old_jobs(self):
        h = Harness()
        h.feed(TWO_PHRASES)
        h.settings = Settings("en", "de", version=1)
        h.end()
        h.run()
        self.assertEqual(h.subtitles.items, [])
        self.assertEqual(h.recognizer.calls, [])

    def test_jobs_use_their_own_snapshot(self):
        h = Harness()
        h.feed(np.concatenate([speech(1.5), silence(1)]))
        h.settings = Settings("en", "de", version=0)  # same version: snapshot already taken
        h.run()
        self.assertEqual(h.recognizer.calls[0]["target"], "ru")

    def test_unsupported_pair_shows_source_only(self):
        h = Harness(translator=FakeTranslator(pairs={("en", "de")}))
        h.feed(np.concatenate([speech(1.5), silence(1)]))
        h.run()
        self.assertEqual(h.subtitles.finals()[0].text, None)
        self.assertEqual(h.translator.calls, [])

    def test_same_language_skips_translation(self):
        h = Harness(settings=Settings("ru", "ru"))
        h.feed(np.concatenate([speech(1.5), silence(1)]))
        h.run()
        self.assertEqual(h.subtitles.finals()[0].text, "hello world")
        self.assertEqual(h.translator.calls, [])

    def test_empty_recognition_produces_no_subtitle(self):
        h = Harness(recognizer=FakeRecognizer(text=""))
        h.feed(np.concatenate([speech(1.5), silence(1)]))
        h.run()
        self.assertEqual(h.subtitles.items, [])

    def test_previous_final_is_used_as_prompt_when_enabled(self):
        texts = lambda n: f"sentence {n}"
        h = Harness(profile=replace(PROFILE, asr_context=True, segmenter=SegmenterConfig(draft_every_ms=0)),
                    recognizer=FakeRecognizer(text=texts))
        h.feed(TWO_PHRASES, run_between=True)
        self.assertEqual([c["prompt"] for c in h.recognizer.calls], ["", "sentence 1"])

    def test_separate_devices_get_separate_lanes(self):
        h = Harness(recognizer=FakeRecognizer(device="cuda"), translator=FakeTranslator(device="cpu"))
        self.assertEqual(h.pipeline.scheduler.lanes, ["cuda", "cpu"])
        h.feed(np.concatenate([speech(1.5), silence(1)]))
        h.run()
        self.assertEqual(len(h.subtitles.finals()), 1)

    def test_drafts_use_the_draft_translator_on_its_own_lane(self):
        main, cheap = FakeTranslator(device="cuda"), FakeTranslator(device="cpu")
        h = Harness(recognizer=FakeRecognizer(device="cuda"), translator=main, draft_translator=cheap)
        self.assertEqual(h.pipeline.scheduler.lanes, ["cuda", "cpu"])
        h.feed(TWO_PHRASES, run_between=True)
        h.end()
        h.run()
        self.assertTrue(cheap.calls)
        drafts = [s for s in h.subtitles.items if not s.phrase.is_final]
        self.assertTrue(drafts and all(s.text is not None for s in drafts))
        # Finals went to the main translator although the cheap one had already
        # translated the same text (the cache is per translator); the second
        # final, same text again, is a cache hit of the main translator.
        self.assertIn(("hello world", "en", "ru"), cheap.calls)
        self.assertEqual(main.calls, [("hello world", "en", "ru")])
        self.assertEqual(len(h.subtitles.finals()), 2)

    def test_final_supersedes_waiting_draft_on_another_lane(self):
        from live_translate.events import Phrase, Recognition
        main, cheap = FakeTranslator(device="cuda"), FakeTranslator(device="cpu")
        h = Harness(recognizer=FakeRecognizer(device="cuda"), translator=main, draft_translator=cheap)
        recognition = Recognition("hello world", "en", "en")
        h.pipeline._submit_translation(Phrase(1, 1, False, 0.0, 1.0), h.settings, recognition)
        h.pipeline._submit_translation(Phrase(1, 2, True, 0.0, 1.5), h.settings, recognition)
        h.run()
        self.assertEqual(cheap.calls, [])
        self.assertEqual([s.phrase.is_final for s in h.subtitles.items], [True])

    def test_draft_translator_without_the_pair_falls_back_to_main(self):
        main, cheap = FakeTranslator(device="cuda"), FakeTranslator(device="cpu", pairs={("en", "de")})
        h = Harness(recognizer=FakeRecognizer(device="cuda"), translator=main, draft_translator=cheap)
        h.feed(TWO_PHRASES, run_between=True)
        drafts = [s for s in h.subtitles.items if not s.phrase.is_final]
        self.assertTrue(drafts and all(s.text == "ru:HELLO WORLD" for s in drafts))
        self.assertEqual(cheap.calls, [])

    def test_new_stream_finishes_old_phrase(self):
        h = Harness(profile=replace(PROFILE, segmenter=SegmenterConfig(draft_every_ms=0)))
        h.feed(speech(1.5), stream_id="a")
        h.feed(np.concatenate([speech(1.5), silence(1)]), stream_id="b")
        h.run()
        self.assertEqual([s.phrase.phrase_id for s in h.subtitles.finals()], [1, 2])


def write_wav(path, audio):
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes((audio * 32767).astype("<i2").tobytes())


class AppTests(unittest.TestCase):
    def test_headless_file_run_completes_and_records_metrics(self):
        from live_translate.metrics.recorder import Recorder
        from tools.evaluate import evaluate
        for mode in ("phrases", "stream"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                wav = Path(temp) / "a.wav"
                write_wav(wav, TWO_PHRASES)
                metrics = Recorder(Path(temp) / "run", {"realtime": False}, gpu=False)
                output = ConsoleOutput()
                profile = replace(PROFILE, mode=mode)
                app = App(profile, FileAudioSource(wav, realtime=False), output, Settings("en", "ru"),
                          recognizer_factory=FakeRecognizer, translator_factory=FakeTranslator,
                          metrics=metrics, make_vad=LoudnessVad)
                thread = threading.Thread(target=app.run)
                thread.start()
                thread.join(10)
                self.assertFalse(thread.is_alive())
                self.assertTrue(app.completed.is_set())
                result = evaluate(Path(temp) / "run", "hello world hello world",
                                  "ru:HELLO WORLD ru:HELLO WORLD")
                self.assertEqual(result["phrases"], 2)
                self.assertEqual(result["wer"], 0.0)
                self.assertEqual(round(result["chrf"]), 100)

    def test_settings_change_clears_output_and_bumps_version(self):
        output = ConsoleOutput()
        cleared = []
        output.clear = lambda: cleared.append(1)
        source = type("Source", (), {"queue": queue.Queue(), "start": lambda self: None,
                                     "stop": lambda self: None})()
        app = App(PROFILE, source, output, Settings(None, "ru"),
                  recognizer_factory=FakeRecognizer, translator_factory=FakeTranslator)
        output.on_target_change("de")
        output.on_target_change("de")
        self.assertEqual(app.settings(), Settings(None, "de", 1))
        self.assertEqual(cleared, [1])
        with self.assertRaises(ValueError):
            app.set_target_language("xx")


if __name__ == "__main__":
    unittest.main()
