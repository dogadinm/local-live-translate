"""Device capture with a fake SoundCard module: no audio hardware is opened."""
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from live_translate.audio import capture
from live_translate.audio.capture import InputDeviceSource, SystemAudioSource, list_devices
from live_translate.cli import make_source, parse_args
from live_translate.events import AudioChunk, AudioStreamEnded


class FakeSoundCard:
    def __init__(self, speakers=("Speakers", "Headphones"), microphones=("Mic", "BlackHole 2ch")):
        self.speakers = list(speakers)
        self.microphones = list(microphones)
        self.default_out = self.speakers[0]
        self.default_in = self.microphones[0]
        self.opened = []      # (name, include_loopback)
        self.fail_open = 0    # this many opens raise first

    def default_speaker(self):
        return SimpleNamespace(name=self.default_out)

    def default_microphone(self):
        return SimpleNamespace(name=self.default_in)

    def all_speakers(self):
        return [SimpleNamespace(name=n) for n in self.speakers]

    def all_microphones(self, include_loopback=False):
        return [SimpleNamespace(name=n) for n in self.microphones]

    def get_microphone(self, name, include_loopback=False):
        if self.fail_open:
            self.fail_open -= 1
            raise RuntimeError("device busy")
        self.opened.append((name, include_loopback))
        return SimpleNamespace(recorder=lambda samplerate, blocksize: _Recorder())


class _Recorder:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def record(self, numframes):
        return np.full((numframes, 2), 0.25, dtype=np.float64)  # stereo, wrong dtype on purpose


def take(source, n, timeout=2):
    return [source.queue.get(timeout=timeout) for _ in range(n)]


SUPPORTED = lambda: (True, "test loopback")


class CaptureTests(unittest.TestCase):
    def test_system_audio_opens_loopback_of_default_output(self):
        sc = FakeSoundCard()
        source = SystemAudioSource(soundcard=lambda: sc, platform_support=SUPPORTED)
        source.start()
        chunks = take(source, 3)
        source.stop()
        self.assertEqual(sc.opened[0], ("Speakers", True))
        self.assertTrue(all(isinstance(c, AudioChunk) for c in chunks))
        self.assertEqual({c.stream_id for c in chunks}, {chunks[0].stream_id})
        self.assertEqual(chunks[0].samples.dtype, np.float32)
        self.assertEqual(chunks[0].samples.shape, (1600,))  # stereo mixed to mono
        self.assertAlmostEqual(chunks[1].started_at - chunks[0].started_at, 0.1)

    def test_input_device_pinned_opens_without_loopback(self):
        sc = FakeSoundCard()
        source = InputDeviceSource("BlackHole 2ch", soundcard=lambda: sc)
        source.start()
        take(source, 1)
        source.stop()
        self.assertEqual(sc.opened[0], ("BlackHole 2ch", False))

    def test_default_device_change_starts_a_new_stream(self):
        sc = FakeSoundCard()
        with patch.object(capture, "DEVICE_CHECK_S", 0.0):
            source = SystemAudioSource(soundcard=lambda: sc, platform_support=SUPPORTED)
            source.start()
            first = take(source, 1)[0]
            sc.default_out = "Headphones"
            events = []
            while not any(isinstance(e, AudioChunk) and e.stream_id != first.stream_id for e in events):
                events.append(source.queue.get(timeout=2))
            source.stop()
        boundary = next(e for e in events if isinstance(e, AudioStreamEnded))
        self.assertEqual((boundary.stream_id, boundary.reason), (first.stream_id, "device_changed"))
        self.assertIn(("Headphones", True), sc.opened)

    def test_open_error_is_reported_then_retried(self):
        sc = FakeSoundCard()
        sc.fail_open = 1
        with patch.object(capture, "RETRY_S", 0.01):
            source = InputDeviceSource(soundcard=lambda: sc)
            source.start()
            error, chunk = take(source, 2)
            source.stop()
        self.assertIsInstance(error, AudioStreamEnded)
        self.assertEqual(error.reason, "error")
        self.assertFalse(error.source_finished)
        self.assertIn("device busy", error.error)
        self.assertIsInstance(chunk, AudioChunk)

    def test_unsupported_platform_explains_the_alternative(self):
        with patch.object(capture.sys, "platform", "darwin"):
            supported, detail = capture.system_audio_support()
            self.assertFalse(supported)
            self.assertIn("--input-device", detail)
            with self.assertRaises(RuntimeError):
                SystemAudioSource(soundcard=FakeSoundCard)

    def test_list_devices_shows_outputs_and_inputs(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            list_devices(soundcard=FakeSoundCard, platform_support=SUPPORTED)
        text = out.getvalue()
        self.assertIn("Speakers  <- default", text)
        self.assertIn("BlackHole 2ch", text)
        self.assertIn("--input-device", text)


class CliSourceTests(unittest.TestCase):
    def test_input_device_default_follows_system_default(self):
        source = make_source(parse_args(["--input-device", "default"]))
        self.assertIsInstance(source, InputDeviceSource)
        self.assertIsNone(source._pinned)
        self.assertEqual(make_source(parse_args(["--input-device", "Mic"]))._pinned, "Mic")

    def test_sources_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--input-device", "Mic", "--out-device", "Speakers"])


if __name__ == "__main__":
    unittest.main()
