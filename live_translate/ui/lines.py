"""What is on screen: the most recent phrases, each updated in place.

Shared by every display (Tk window, OBS page) so they agree on what to show.
A phrase's line is replaced only by a newer revision of it; a final beats
its drafts; phrases older than everything shown are ignored.
"""
import time

from ..events import Subtitle

CLEAR_AFTER_S = 8.0


class SubtitleLines:
    def __init__(self, count: int = 2, clear_after_s: float = CLEAR_AFTER_S, clock=time.monotonic):
        self.count = count
        self.clear_after_s = clear_after_s
        self._clock = clock
        self._lines: dict[int, Subtitle] = {}
        self._updated = 0.0

    def accept(self, subtitle: Subtitle) -> bool:
        """Take a subtitle; True if what is shown changed."""
        phrase = subtitle.phrase
        old = self._lines.get(phrase.phrase_id)
        if old is not None and not phrase.supersedes(old.phrase):
            return False
        if old is None and len(self._lines) >= self.count and phrase.phrase_id < min(self._lines):
            return False  # older than everything on screen
        self._lines[phrase.phrase_id] = subtitle
        for stale in sorted(self._lines)[:-self.count]:
            del self._lines[stale]
        self._updated = self._clock()
        return True

    def clear(self) -> bool:
        changed = bool(self._lines)
        self._lines.clear()
        return changed

    def expire(self) -> bool:
        """Clear after a quiet period; True if that changed anything."""
        if self._lines and self._clock() - self._updated > self.clear_after_s:
            return self.clear()
        return False

    def shown(self) -> list[Subtitle | None]:
        """Oldest first, padded with None at the top to `count` lines."""
        shown = [self._lines[key] for key in sorted(self._lines)]
        return [None] * (self.count - len(shown)) + shown


def display_text(subtitle: Subtitle) -> str:
    """The translation, or the recognised text while there is none."""
    return subtitle.text if subtitle.text is not None else subtitle.source_text
