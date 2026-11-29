"""Device capture: the factory and the SoundCard driver (fake SoundCard, no hardware)."""
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from live_translate.audio import capture
from live_translate.audio.capture import UnsupportedPlatform, driver_for, print_devices
from live_translate.audio.capture import soundcard_driver
from live_translate.audio.capture.soundcard_driver import Driver, InputSource, LoopbackSource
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


class SoundCardDriverTests(unittest.TestCase):
    def setUp(self):
        self.sc = FakeSoundCard()
        self.driver = Driver(soundcard=lambda: self.sc)

    def test_system_audio_is_loopback_of_default_output(self):
        source = self.driver.system_audio(None)
        source.start()
        chunks = take(source, 3)
        source.stop()
        self.assertEqual(self.sc.opened[0], ("Speakers", True))
        self.assertTrue(all(isinstance(c, AudioChunk) for c in chunks))
        self.assertEqual({c.stream_id for c in chunks}, {chunks[0].stream_id})
        self.assertEqual(chunks[0].samples.dtype, np.float32)
        self.assertEqual(chunks[0].samples.shape, (1600,))  # stereo mixed to mono
        self.assertAlmostEqual(chunks[1].started_at - chunks[0].started_at, 0.1)

    def test_pinned_input_device_opens_without_loopback(self):
        source = self.driver.input_device("BlackHole 2ch")
        source.start()
        take(source, 1)
        source.stop()
        self.assertEqual(self.sc.opened[0], ("BlackHole 2ch", False))

    def test_default_device_change_starts_a_new_stream(self):
        with patch.object(soundcard_driver, "DEVICE_CHECK_S", 0.0):
            source = self.driver.system_audio(None)
            source.start()
            first = take(source, 1)[0]
            self.sc.default_out = "Headphones"
            events = []
            while not any(isinstance(e, AudioChunk) and e.stream_id != first.stream_id for e in events):
                events.append(source.queue.get(timeout=2))
            source.stop()
        boundary = next(e for e in events if isinstance(e, AudioStreamEnded))
        self.assertEqual((boundary.stream_id, boundary.reason), (first.stream_id, "device_changed"))
        self.assertIn(("Headphones", True), self.sc.opened)

    def test_open_error_is_reported_then_retried(self):
        self.sc.fail_open = 1
        with patch.object(soundcard_driver, "RETRY_S", 0.01):
            source = self.driver.input_device(None)
            source.start()
            error, chunk = take(source, 2)
            source.stop()
        self.assertIsInstance(error, AudioStreamEnded)
        self.assertEqual(error.reason, "error")
        self.assertFalse(error.source_finished)
        self.assertIn("device busy", error.error)
        self.assertIsInstance(chunk, AudioChunk)

    def test_device_listing(self):
        listing = self.driver.devices()
        self.assertEqual(listing.outputs, ["Speakers", "Headphones"])
        self.assertEqual((listing.default_output, listing.default_input), ("Speakers", "Mic"))


class FactoryTests(unittest.TestCase):
    """Which driver serves which platform; no device is opened."""

    def test_windows_and_linux_use_soundcard_for_everything(self):
        for platform in ("win32", "linux"):
            self.assertIsInstance(driver_for("system_audio", platform), Driver)
            self.assertIsInstance(driver_for("input_device", platform), Driver)
        self.assertIsInstance(capture.system_audio("Speakers", platform="win32"), LoopbackSource)
        self.assertIsInstance(capture.input_device(None, platform="linux"), InputSource)

    def test_macos_has_inputs_but_no_system_audio_yet(self):
        self.assertIsInstance(capture.input_device("BlackHole 2ch", platform="darwin"), InputSource)
        with self.assertRaises(UnsupportedPlatform) as raised:
            capture.system_audio(platform="darwin")
        self.assertIn("--input-device", str(raised.exception))

    def test_unknown_platform_is_explicit(self):
        with self.assertRaises(UnsupportedPlatform):
            driver_for("input_device", "plan9")

    def test_print_devices_on_macos_lists_inputs_only(self):
        sc = FakeSoundCard()
        out = io.StringIO()
        with patch.object(soundcard_driver, "import_soundcard", lambda: sc), contextlib.redirect_stdout(out):
            print_devices(platform="darwin")
        text = out.getvalue()
        self.assertIn("System audio: unavailable", text)
        self.assertIn("BlackHole 2ch", text)

    def test_print_devices_on_windows_lists_both(self):
        sc = FakeSoundCard()
        out = io.StringIO()
        with patch.object(soundcard_driver, "import_soundcard", lambda: sc), contextlib.redirect_stdout(out):
            print_devices(platform="win32")
        self.assertIn("Speakers  <- default", out.getvalue())
        self.assertIn("Mic  <- default", out.getvalue())


class CliSourceTests(unittest.TestCase):
    def test_input_device_default_follows_system_default(self):
        source = make_source(parse_args(["--input-device", "default"]))
        self.assertIsInstance(source, InputSource)
        self.assertIsNone(source._pinned)
        self.assertEqual(make_source(parse_args(["--input-device", "Mic"]))._pinned, "Mic")

    def test_sources_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--input-device", "Mic", "--out-device", "Speakers"])


if __name__ == "__main__":
    unittest.main()
