"""Final subtitles into an .srt file, written as they arrive.

Times are relative to when capture started, so a recording started at the
same moment lines up (to within the capture latency). Each block is flushed
immediately: a crash loses nothing already shown.
"""
from pathlib import Path

from ..events import Subtitle

MIN_DURATION_S = 1.0
TEXT_MODES = ("translation", "source", "both")


def timestamp(seconds: float) -> str:
    millis = max(0, int(round(seconds * 1000)))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


class SrtWriter:
    name = "srt"

    def __init__(self, path: str | Path, text: str = "translation"):
        if text not in TEXT_MODES:
            raise ValueError(f"text must be one of {', '.join(TEXT_MODES)}")
        self.path = Path(path)
        self.text = text
        # Never overwrite an earlier file; fail before models load.
        self._file = self.path.open("x", encoding="utf-8")
        self._origin = 0.0
        self._index = 0

    def start(self, origin: float) -> None:
        self._origin = origin

    def show(self, subtitle: Subtitle) -> None:
        if not subtitle.phrase.is_final:
            return
        body = self._body(subtitle)
        if not body:
            return
        start = subtitle.phrase.started_at - self._origin
        end = max(subtitle.phrase.ended_at - self._origin, start + MIN_DURATION_S)
        self._index += 1
        self._file.write(f"{self._index}\n{timestamp(start)} --> {timestamp(end)}\n{body}\n\n")
        self._file.flush()

    def _body(self, subtitle: Subtitle) -> str:
        translation = (subtitle.text or "").strip()
        source = subtitle.source_text.strip()
        if self.text == "source":
            lines = [source]
        elif self.text == "both" and translation and translation != source:
            lines = [translation, source]
        else:
            lines = [translation or source]
        # A blank line would end the SRT block early.
        return "\n".join(" ".join(line.split()) for line in lines if line.strip())

    def clear(self) -> None:
        pass  # an .srt keeps history; nothing on it is "on screen"

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()
