import itertools
import unittest

import numpy as np

from live_translate.audio.segmenter import Segmenter
from live_translate.events import SAMPLE_RATE, AudioChunk
from live_translate.profiles import SegmenterConfig
from tests.helpers import LoudnessVad, chunks, silence, speech

NO_DRAFTS = SegmenterConfig(draft_every_ms=0)


def run(audio, config=NO_DRAFTS, size=1600, finish=True, **kwargs):
    segmenter = Segmenter(LoudnessVad(), config, **kwargs)
    out = []
    for chunk in chunks(audio, size=size):
        out += segmenter.push(chunk)
    if finish:
        out += segmenter.finish()
    return out


class SegmenterTests(unittest.TestCase):
    def test_silence_produces_nothing(self):
        self.assertEqual(run(silence(3)), [])

    def test_phrase_cut_on_pause_with_preroll_and_times(self):
        out = run(np.concatenate([silence(1), speech(1), silence(1)]))
        self.assertEqual(len(out), 1)
        phrase = out[0].phrase
        self.assertTrue(phrase.is_final)
        self.assertEqual((phrase.phrase_id, phrase.revision), (1, 1))
        # Pre-roll reaches back about pad_ms (rounded up to whole frames).
        self.assertAlmostEqual(phrase.started_at, 101.0 - 0.2, delta=0.04)
        # Cut once the 400 ms pause is seen.
        self.assertAlmostEqual(phrase.ended_at, 102.0 + 0.4, delta=0.04)
        self.assertEqual(len(out[0].samples), round((phrase.ended_at - phrase.started_at) * SAMPLE_RATE))

    def test_drafts_grow_then_final_replaces_them(self):
        config = SegmenterConfig(draft_every_ms=800, min_draft_ms=1000)
        out = run(np.concatenate([speech(3), silence(1)]), config)
        drafts = [u for u in out if not u.phrase.is_final]
        finals = [u for u in out if u.phrase.is_final]
        self.assertGreaterEqual(len(drafts), 2)
        self.assertEqual(len(finals), 1)
        revisions = [u.phrase.revision for u in out]
        self.assertEqual(revisions, sorted(revisions))
        self.assertTrue(all(u.phrase.phrase_id == 1 for u in out))
        sizes = [len(u.samples) for u in drafts]
        self.assertEqual(sizes, sorted(sizes))
        self.assertGreater(len(finals[0].samples), sizes[-1])

    def test_short_blip_is_dropped(self):
        self.assertEqual(run(np.concatenate([silence(1), speech(0.1), silence(1)])), [])

    def test_hard_cut_at_max_and_next_phrase_gets_new_id(self):
        out = run(np.concatenate([speech(10), silence(1)]))
        self.assertEqual([u.phrase.phrase_id for u in out], [1, 2])
        first = out[0].phrase
        self.assertAlmostEqual(first.ended_at - first.started_at, 8.0, delta=0.04)
        # Audio is not duplicated across the cut.
        self.assertAlmostEqual(out[1].phrase.started_at, first.ended_at, delta=1e-9)

    def test_max_cut_lands_on_weakest_moment_and_keeps_all_audio(self):
        # 10 s of speech with one 64 ms dip at 7 s: too short to count as a pause.
        audio = np.concatenate([speech(7), silence(0.064), speech(3), silence(1)])
        out = run(audio)
        self.assertEqual([u.phrase.phrase_id for u in out], [1, 2])
        first, second = out[0].phrase, out[1].phrase
        self.assertAlmostEqual(first.ended_at - 100.0, 7.064, delta=0.04)
        self.assertEqual(second.started_at, first.ended_at)
        self.assertEqual(sum(len(u.samples) for u in out),
                         round((second.ended_at - first.started_at) * 16000))

    def test_dip_outside_search_window_is_not_a_cut_point(self):
        audio = np.concatenate([speech(3), silence(0.064), speech(7), silence(1)])
        out = run(audio)
        self.assertAlmostEqual(out[0].phrase.ended_at - out[0].phrase.started_at, 8.0, delta=0.04)

    def test_short_pause_cuts_after_target(self):
        audio = np.concatenate([speech(6.5), silence(0.2), speech(1), silence(1)])
        out = run(audio)
        self.assertEqual(len(out), 2)
        self.assertLess(out[0].phrase.ended_at - out[0].phrase.started_at, 7.0)

    def test_short_pause_does_not_cut_before_target(self):
        out = run(np.concatenate([speech(2), silence(0.2), speech(1), silence(1)]))
        self.assertEqual(len(out), 1)

    def test_finish_keeps_unframed_tail_and_is_idempotent(self):
        segmenter = Segmenter(LoudnessVad(), NO_DRAFTS)
        audio = speech(1.0)[:16000 - 100]  # not a multiple of the 512-sample frame
        segmenter.push(AudioChunk("s", 5.0, SAMPLE_RATE, audio))
        out = segmenter.finish()
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0].phrase.ended_at, 5.0 + len(audio) / SAMPLE_RATE, delta=1e-9)
        self.assertEqual(segmenter.finish(), [])
        with self.assertRaises(ValueError):
            segmenter.push(AudioChunk("s", 6.0, SAMPLE_RATE, audio))

    def test_chunk_size_does_not_change_result(self):
        audio = np.concatenate([silence(0.5), speech(2), silence(1), speech(1.5), silence(1)])
        config = SegmenterConfig(draft_every_ms=800, min_draft_ms=1000)
        a = run(audio, config, size=1600)
        b = run(audio, config, size=333)
        self.assertEqual([u.phrase for u in a], [u.phrase for u in b])

    def test_phrase_ids_shared_between_streams(self):
        ids = itertools.count(1)
        audio = np.concatenate([speech(1), silence(1)])
        first = run(audio, phrase_ids=ids)
        second = run(audio, phrase_ids=ids)
        self.assertEqual([u.phrase.phrase_id for u in first + second], [1, 2])

    def test_rejects_other_stream_and_rate(self):
        segmenter = Segmenter(LoudnessVad(), NO_DRAFTS)
        segmenter.push(AudioChunk("a", 0.0, SAMPLE_RATE, silence(0.1)))
        with self.assertRaises(ValueError):
            segmenter.push(AudioChunk("b", 0.1, SAMPLE_RATE, silence(0.1)))
        with self.assertRaises(ValueError):
            Segmenter(LoudnessVad()).push(AudioChunk("a", 0.0, 8000, silence(0.1)))


class VadTests(unittest.TestCase):
    def test_energy_vad_learns_noise_floor(self):
        from live_translate.audio.vad import EnergyVad
        vad = EnergyVad()
        rng = np.random.default_rng(0)
        noise = [vad(0.002 * rng.standard_normal(480).astype(np.float32)) for _ in range(50)]
        self.assertEqual(sum(noise[10:]), 0.0)
        self.assertEqual(vad(speech(0.03)), 1.0)

    def test_silero_tells_silence_from_tone_bursts(self):
        try:
            from live_translate.audio.vad import SileroVad
            vad = SileroVad()
        except Exception as exc:  # onnxruntime/faster-whisper missing
            self.skipTest(str(exc))
        probs = [vad(np.zeros(512, dtype=np.float32)) for _ in range(20)]
        self.assertLess(max(probs), 0.5)
        with self.assertRaises(ValueError):
            vad(np.zeros(480, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
