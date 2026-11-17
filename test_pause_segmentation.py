import unittest

import numpy as np

from audio import FRAME, SAMPLE_RATE, SpeechSegmenter
from events import AudioChunk


def tone(seconds):
    t = np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (.2 * np.sin(2 * np.pi * 180 * t) * (1 + .5 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def run(samples, **options):
    segmenter = SpeechSegmenter(**options)
    events = []
    for i in range(0, len(samples), 1600):
        events.extend(segmenter.push(AudioChunk("test", i / SAMPLE_RATE, SAMPLE_RATE, samples[i:i + 1600])))
    events.extend(segmenter.finish())
    return events


class PauseSegmentationTests(unittest.TestCase):
    def test_waits_past_target_and_keeps_drafts_until_short_pause(self):
        samples = np.concatenate([tone(6.9), np.zeros(2880, dtype=np.float32), tone(1)])
        events = run(samples)
        finals = [e for e in events if e.meta.is_final]
        self.assertEqual(len(finals), 2)
        self.assertAlmostEqual(finals[0].meta.ended_at, 7.05)
        self.assertTrue(any(not e.meta.is_final and e.meta.ended_at > 6 for e in events))
        # Every voiced sample belongs to exactly one final; only silent pre-roll may overlap.
        coverage = np.zeros(len(samples), dtype=int)
        for event in finals:
            a, b = round(event.meta.started_at * SAMPLE_RATE), round(event.meta.ended_at * SAMPLE_RATE)
            np.testing.assert_array_equal(event.samples, samples[a:b])
            coverage[a:b] += 1
        self.assertTrue(np.all(coverage[np.abs(samples) > .01] == 1))

    def test_short_pause_before_target_does_not_finish_phrase(self):
        events = run(np.concatenate([tone(2), np.zeros(2880, dtype=np.float32), tone(2)]))
        self.assertEqual(sum(e.meta.is_final for e in events), 1)

    def test_hard_limit_preserves_continuous_speech_exactly(self):
        samples = tone(19.123)
        finals = [e for e in run(samples) if e.meta.is_final]
        self.assertEqual(len(finals), 3)
        self.assertTrue(all(len(e.samples) < 8 * SAMPLE_RATE + FRAME for e in finals))
        np.testing.assert_array_equal(np.concatenate([e.samples for e in finals]), samples)
        for a, b in zip(finals, finals[1:]):
            self.assertEqual(a.meta.ended_at, b.meta.started_at)

    def test_hard_limit_also_applies_during_silence(self):
        finals = [e for e in run(np.concatenate([tone(7.98), np.zeros(8000, dtype=np.float32)])) if e.meta.is_final]
        self.assertEqual(len(finals), 1)
        self.assertLess(len(finals[0].samples), 8 * SAMPLE_RATE + FRAME)

    def test_regular_pause_still_finishes_before_target(self):
        finals = [e for e in run(np.concatenate([tone(2.1), np.zeros(8000, dtype=np.float32), tone(1)])) if e.meta.is_final]
        self.assertEqual(len(finals), 2)
        self.assertAlmostEqual(finals[0].meta.ended_at, 2.49)

    def test_invalid_durations(self):
        for options in ({"max_speech_ms": 0}, {"short_pause_ms": 500}, {"pad_ms": -1}):
            with self.assertRaises(ValueError):
                SpeechSegmenter(**options)


if __name__ == "__main__":
    unittest.main()
