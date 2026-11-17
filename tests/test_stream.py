"""Stream mode end to end with a scripted recogniser (no models)."""
import threading
import unittest
from dataclasses import replace

import numpy as np

from live_translate.core.pipeline import StreamPipeline
from live_translate.events import SAMPLE_RATE, AudioChunk, AudioStreamEnded, Recognition, Settings, Word
from live_translate.profiles import PROFILES, StreamConfig
from tests.helpers import Collector, FakeTranslator, LoudnessVad

BASE, STEP = 0.3, 1e-7  # speech samples encode their own stream position


def script(sentences, start, word_s=0.4):
    """[(text, start, end)] for consecutive words; returns words and end time."""
    out, t = [], start
    for sentence in sentences:
        for word in sentence.split():
            out.append((word, t, t + word_s - 0.05))
            t += word_s
    return out, t


def audio_for(speech_ranges, total_s):
    audio = np.zeros(int(total_s * SAMPLE_RATE), dtype=np.float32)
    for start, end in speech_ranges:
        a, b = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
        audio[a:b] = BASE + np.arange(a, b) * STEP
    return audio


class ScriptedRecognizer:
    """Hears exactly the scripted words inside the buffer it is given.

    A word cut by the end of the buffer comes back garbled, the way Whisper
    guesses at a word that is still being spoken.
    """
    device = "cpu"

    def __init__(self, words):
        self.words = words
        self.calls = []

    def describe(self):
        return {}

    def warmup(self):
        pass

    def recognize(self, samples, *, language, target_language, draft, prompt=None, words=False):
        voiced = np.flatnonzero(samples)
        if not len(voiced):
            return Recognition("", "en", "en")
        j = voiced[0]
        first = int(round((samples[j] - BASE) / STEP)) - j
        start, end = first / SAMPLE_RATE, (first + len(samples)) / SAMPLE_RATE
        self.calls.append({"start": start, "end": end, "prompt": prompt})
        heard = []
        for text, ws, we in self.words:
            if ws >= start - 0.01 and ws < end:
                spoken = text if we <= end else text.rstrip(".!?,") + "-"
                heard.append(Word(ws - start, min(we, end) - start, " " + spoken))
        return Recognition("".join(w.text for w in heard).strip(), "en", "en", tuple(heard))


SENTENCES_1 = ["Lately I've been having a crisis.", "See I am known for the mage.",
               "But lately there is a temptress whispering.", "A pull I can no longer ignore."]
SENTENCES_2 = ["And that responsibility often falls"]  # no ending: flushed at the pause


class Harness:
    def __init__(self, translate_drafts=True, stream=StreamConfig()):
        words1, end1 = script(SENTENCES_1, start=0.5)
        words2, end2 = script(SENTENCES_2, start=end1 + 1.5)
        self.audio = audio_for([(0.5, end1), (end1 + 1.5, end2)], end2 + 1.5)
        self.recognizer = ScriptedRecognizer(words1 + words2)
        self.subtitles = Collector()
        self.finished = threading.Event()
        self.settings = Settings("en", "ru")
        profile = replace(PROFILES["desktop-gpu"], mode="stream", translate_drafts=translate_drafts,
                          stream=stream)
        self.pipeline = StreamPipeline(profile, self.recognizer, FakeTranslator(),
                                       get_settings=lambda: self.settings,
                                       on_subtitle=self.subtitles, on_finished=self.finished.set,
                                       make_vad=LoudnessVad, clock=lambda: 0.0)

    def change_settings(self, **changes):
        """What App does when a picker changes."""
        self.settings = replace(self.settings, **changes, version=self.settings.version + 1)
        self.pipeline.scheduler.clear("settings_changed")

    def run(self, between=True, at=None):
        """`at`: (seconds, callback) to fire once while audio is being fed."""
        for start in range(0, len(self.audio), 1600):
            if at and start / SAMPLE_RATE >= at[0]:
                at[1]()
                at = None
            self.pipeline.ingest(AudioChunk("s", start / SAMPLE_RATE, SAMPLE_RATE, self.audio[start:start + 1600]))
            if between:
                self.work()
        self.pipeline.ingest(AudioStreamEnded("s", source_finished=True))
        self.work()

    def work(self):
        scheduler = self.pipeline.scheduler
        while (job := scheduler.next("cpu", timeout=0)) is not None:
            try:
                job.run()
            finally:
                scheduler.done(job)


class StreamTests(unittest.TestCase):
    def test_each_sentence_translated_once_in_order(self):
        h = Harness()
        h.run()
        finals = h.subtitles.finals()
        self.assertEqual([s.source_text for s in finals], SENTENCES_1 + SENTENCES_2)
        self.assertEqual(finals[0].text, "ru:" + SENTENCES_1[0].upper())
        self.assertEqual([s.phrase.phrase_id for s in finals], [1, 2, 3, 4, 5])
        self.assertTrue(h.finished.is_set())

    def test_buffer_is_trimmed_to_about_a_sentence(self):
        h = Harness()
        h.run()
        longest = max(c["end"] - c["start"] for c in h.recognizer.calls)
        utterance = 14 * 0.4 + 9 * 0.4  # ~9 s of continuous speech
        self.assertGreater(utterance, 8)
        self.assertLess(longest, 5.5)

    def test_drafts_precede_finals_on_the_same_line(self):
        h = Harness()
        h.run()
        items = h.subtitles.items
        drafts = [s for s in items if not s.phrase.is_final]
        self.assertTrue(drafts)
        final_ids = {s.phrase.phrase_id for s in items if s.phrase.is_final}
        self.assertTrue({d.phrase.phrase_id for d in drafts} <= final_ids)
        for d in drafts:  # a draft never arrives after its own final
            final_index = next(i for i, s in enumerate(items) if s.phrase.is_final
                               and s.phrase.phrase_id == d.phrase.phrase_id)
            self.assertLess(items.index(d), final_index)

    def test_prompt_is_confirmed_text_before_the_buffer(self):
        h = Harness()
        h.run()
        prompts = [c["prompt"] for c in h.recognizer.calls if c["prompt"]]
        self.assertTrue(prompts)
        self.assertTrue(all(p.startswith("Lately") or "." in p for p in prompts))

    def test_busy_device_still_gets_every_word(self):
        h = Harness()
        h.run(between=False)  # nothing runs until the end: only final passes
        self.assertEqual([s.source_text for s in h.subtitles.finals()], SENTENCES_1 + SENTENCES_2)

    def test_language_change_mid_sentence_keeps_the_sentence(self):
        h = Harness()
        # Sentence 2 runs from 2.9 s to 5.7 s; switch target in the middle of it.
        h.run(at=(4.0, lambda: h.change_settings(target_language="de")))
        finals = h.subtitles.finals()
        ru = [s.source_text for s in finals if s.target_language == "ru"]
        de = [s.source_text for s in finals if s.target_language == "de"]
        self.assertEqual(ru, SENTENCES_1[:1])
        self.assertEqual(de, SENTENCES_1[1:] + SENTENCES_2)
        self.assertTrue(all(s.text.startswith("de:") for s in finals if s.target_language == "de"))
        # The new settings take effect without waiting for a pause.
        first_de = next(i for i, s in enumerate(h.subtitles.items) if s.target_language == "de")
        self.assertLess(h.subtitles.items[first_de].phrase.started_at, 6.0)
        ids = [s.phrase.phrase_id for s in finals]
        self.assertEqual(ids, sorted(set(ids)))

    def test_source_change_resets_prompt(self):
        h = Harness()
        h.run(at=(4.0, lambda: h.change_settings(source_language="cs")))
        after = [c for c in h.recognizer.calls if c["start"] >= 2.0]
        self.assertTrue(after)
        first_new = h.recognizer.calls[next(i for i, c in enumerate(h.recognizer.calls)
                                            if c is after[0]):]
        # Text confirmed under the old language is not fed as a prompt afterwards.
        self.assertTrue(any(c["prompt"] is None for c in first_new))

    def test_untranslated_drafts_show_source(self):
        h = Harness(translate_drafts=False)
        h.run()
        drafts = [s for s in h.subtitles.items if not s.phrase.is_final]
        self.assertTrue(drafts and all(d.text is None for d in drafts))

    def test_forced_commit_when_nothing_agrees(self):
        class Unstable(ScriptedRecognizer):
            def recognize(self, samples, **kwargs):
                result = super().recognize(samples, **kwargs)
                n = len(self.calls)  # every pass hears different words: nothing agrees
                garbled = tuple(Word(w.start, w.end, f" {w.text.strip()}{n}") for w in result.words)
                return Recognition(result.text, "en", "en", garbled)
        h = Harness(stream=StreamConfig(max_buffer_ms=3000, force_commit_ms=4000))
        h.recognizer = Unstable(h.recognizer.words)
        h.pipeline.recognizer = h.recognizer
        h.run()
        self.assertGreaterEqual(len(h.subtitles.finals()), 2)
        longest = max(c["end"] - c["start"] for c in h.recognizer.calls)
        self.assertLess(longest, 6)


if __name__ == "__main__":
    unittest.main()
