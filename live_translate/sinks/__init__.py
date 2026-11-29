"""Where subtitles go besides the main window: one interface, several sinks.

The app sends every subtitle that passed its settings check to the main
output (Tk window or console) and to each sink. A sink must not block and
must not fail the pipeline: the app logs its errors and keeps going.

    srt.py   SrtWriter  final subtitles into an .srt file
    obs.py   ObsServer  a local web page for an OBS browser source
"""
from typing import Protocol

from ..events import Subtitle


class SubtitleSink(Protocol):
    name: str

    def start(self, origin: float) -> None:
        """Called once before audio starts; `origin` is the capture clock's zero."""

    def show(self, subtitle: Subtitle) -> None: ...

    def clear(self) -> None:
        """Languages changed: what is shown is obsolete."""

    def close(self) -> None: ...
