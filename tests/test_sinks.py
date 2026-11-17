import json
import queue
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from live_translate.app import App
from live_translate.events import Phrase, Settings, Subtitle
from live_translate.profiles import PROFILES
from live_translate.sinks.obs import ObsServer
from live_translate.sinks.srt import SrtWriter, timestamp
from live_translate.ui.console import ConsoleOutput
from live_translate.ui.lines import SubtitleLines, display_text
from tests.helpers import FakeRecognizer, FakeTranslator


def sub(pid, rev=1, final=True, text="перевод", source="source", start=10.0, end=12.0):
    return Subtitle(Phrase(pid, rev, final, start, end), 0, source, "en", text, "ru")


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class LinesTests(unittest.TestCase):
    def test_final_beats_draft_and_late_final_keeps_its_line(self):
        lines = SubtitleLines(2)
        self.assertTrue(lines.accept(sub(1, final=False, text="draft 1")))
        self.assertTrue(lines.accept(sub(2, final=False, text=None, source="src 2")))
        self.assertTrue(lines.accept(sub(1, rev=2, text="final 1")))  # late final, own line
        self.assertFalse(lines.accept(sub(1, rev=1, final=False, text="stale")))
        self.assertEqual([display_text(s) for s in lines.shown()], ["final 1", "src 2"])

    def test_older_than_everything_shown_is_ignored(self):
        lines = SubtitleLines(2)
        for pid in (5, 6):
            lines.accept(sub(pid))
        self.assertFalse(lines.accept(sub(4)))
        self.assertTrue(lines.accept(sub(7)))
        self.assertEqual([s.phrase.phrase_id for s in lines.shown()], [6, 7])

    def test_quiet_period_clears(self):
        clock = Clock()
        lines = SubtitleLines(2, clear_after_s=8, clock=clock)
        lines.accept(sub(1))
        clock.now = 5
        self.assertFalse(lines.expire())
        clock.now = 9
        self.assertTrue(lines.expire())
        self.assertEqual(lines.shown(), [None, None])


class SrtTests(unittest.TestCase):
    def test_timestamp(self):
        self.assertEqual(timestamp(3725.0456), "01:02:05,046")
        self.assertEqual(timestamp(-1), "00:00:00,000")

    def write(self, subtitles, text="translation"):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out.srt"
            writer = SrtWriter(path, text=text)
            writer.start(origin=10.0)
            for s in subtitles:
                writer.show(s)
            writer.close()
            return path.read_text(encoding="utf-8")

    def test_finals_only_relative_times_and_numbering(self):
        out = self.write([sub(1, final=False), sub(1, start=10.5, end=13.25),
                          sub(2, text="второй", start=14.0, end=14.2), sub(3, text="", source="")])
        self.assertEqual(out, "1\n00:00:00,500 --> 00:00:03,250\nперевод\n\n"
                              "2\n00:00:04,000 --> 00:00:05,000\nвторой\n\n")  # min 1 s on screen

    def test_text_modes(self):
        both = self.write([sub(1, text="перевод", source="the  source")], text="both")
        self.assertIn("перевод\nthe source\n", both)
        self.assertIn("\nthe source\n", self.write([sub(1)], text="source").replace("source\n\n", "the source\n"))
        untranslated = self.write([sub(1, text=None, source="only source")])
        self.assertIn("only source", untranslated)

    def test_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out.srt"
            path.write_text("keep me")
            with self.assertRaises(FileExistsError):
                SrtWriter(path)
            self.assertEqual(path.read_text(), "keep me")


class ObsTests(unittest.TestCase):
    def setUp(self):
        self.server = ObsServer(port=0)  # any free port
        self.server.start(origin=0.0)

    def tearDown(self):
        self.server.close()

    def get(self, path):
        with urllib.request.urlopen(self.server.url.rstrip("/") + path, timeout=5) as response:
            return response.read().decode()

    def test_page_and_state(self):
        self.assertIn("EventSource", self.get("/"))
        self.server.show(sub(1, final=False, text="черновик"))
        self.server.show(sub(2, text="готово"))
        state = json.loads(self.get("/state"))
        self.assertEqual(state["lines"], [{"text": "черновик", "final": False, "newest": False},
                                          {"text": "готово", "final": True, "newest": True}])
        self.server.clear()
        self.assertEqual(json.loads(self.get("/state"))["lines"], [None, None])

    def test_events_stream_pushes_updates(self):
        received = queue.Queue()

        def listen():
            with urllib.request.urlopen(self.server.url + "events", timeout=5) as response:
                for raw in response:
                    line = raw.decode().strip()
                    if line.startswith("data: "):
                        received.put(json.loads(line[6:]))

        threading.Thread(target=listen, daemon=True).start()
        self.assertEqual(received.get(timeout=5)["lines"], [None, None])  # initial state
        self.server.show(sub(1, text="привет"))
        self.assertEqual(received.get(timeout=5)["lines"][-1]["text"], "привет")

    def test_busy_port_fails_at_construction(self):
        with self.assertRaises(OSError):
            ObsServer(port=self.server.port)


class FanOutTests(unittest.TestCase):
    def test_every_sink_gets_subtitles_and_a_broken_one_is_isolated(self):
        class Recording:
            name = "rec"

            def __init__(self):
                self.calls = []

            def start(self, origin):
                self.calls.append("start")

            def show(self, subtitle):
                self.calls.append(subtitle.text)

            def clear(self):
                self.calls.append("clear")

            def close(self):
                self.calls.append("close")

        class Broken(Recording):
            name = "broken"

            def show(self, subtitle):
                raise OSError("disk full")

        good, broken = Recording(), Broken()
        output = ConsoleOutput()
        statuses = []
        output.status = lambda message, error=False: statuses.append((message, error))
        source = type("S", (), {"queue": queue.Queue(), "start": lambda s: None, "stop": lambda s: None})()
        app = App(PROFILES["desktop-gpu"], source, output, Settings("en", "ru"),
                  recognizer_factory=FakeRecognizer, translator_factory=FakeTranslator,
                  sinks=[broken, good])
        app._show(sub(1, text="a"))
        app._show(sub(2, text="b"))
        app.set_target_language("de")
        app._show(sub(3, text="old settings"))  # version 0 after a change: not shown anywhere
        app.stop()
        self.assertEqual(good.calls, ["a", "b", "clear", "close"])
        self.assertEqual(sum(1 for m, e in statuses if "broken" in m and e), 1)


if __name__ == "__main__":
    unittest.main()
