"""Headless output: final subtitles to stdout. For benchmarks and servers."""
import threading
from collections.abc import Callable

from ..events import Subtitle


class ConsoleOutput:
    def __init__(self, show_drafts: bool = False):
        self.on_source_change: Callable[[str | None], None] = lambda iso: None
        self.on_target_change: Callable[[str], None] = lambda iso: None
        self.on_close: Callable[[], None] = lambda: None
        self.show_drafts = show_drafts
        self._done = threading.Event()

    def show(self, subtitle: Subtitle) -> None:
        if subtitle.phrase.is_final or self.show_drafts:
            mark = "" if subtitle.phrase.is_final else "~ "
            print(f"{mark}[{subtitle.source_language}] {subtitle.source_text}", flush=True)
            if subtitle.text is not None:
                print(f"{mark}   -> {subtitle.text}", flush=True)

    def status(self, message: str, error: bool = False) -> None:
        print(f"[{'error' if error else 'status'}] {message}", flush=True)

    def detected(self, language: str) -> None:
        pass

    def clear(self) -> None:
        pass

    def finished(self) -> None:
        self._done.set()

    def run(self) -> None:
        try:
            while not self._done.wait(0.2):
                pass
        except KeyboardInterrupt:
            pass

    def close(self) -> None:
        self._done.set()
        self.on_close()
