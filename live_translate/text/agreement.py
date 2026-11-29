"""Decide which recognised words are stable enough to show as final.

Whisper re-reads a growing buffer, and the last words of each pass are
guesses: the speaker has not finished them yet. LocalAgreement-2 (Macháček
et al., "Turning Whisper into Real-Time Transcription System", 2023) commits
a word once two consecutive passes agree on it, as the longest common prefix
of their uncommitted parts. Committed words never change again.

All times are absolute (stream clock), so passes over a trimmed buffer still
line up with earlier ones.
"""
import re

from ..events import Word

_NON_WORD = re.compile(r"[^\w']+")


def normalize(text: str) -> str:
    """Compare words without case and punctuation: 'Lately,' == 'lately'."""
    return _NON_WORD.sub("", text.lower().replace("’", "'"))


class LocalAgreement:
    # A new pass may re-read audio just before the last committed word;
    # words starting before this margin are treated as already handled.
    START_MARGIN_S = 0.1
    MAX_OVERLAP_WORDS = 5

    def __init__(self):
        self.committed: list[Word] = []   # everything committed so far
        self._pending: list[Word] = []    # previous pass, after the committed part
        self._last_time = float("-inf")   # end of the last committed word

    @property
    def tentative(self) -> list[Word]:
        """Words heard but not yet confirmed (shown as a draft)."""
        return list(self._pending)

    def insert(self, words: list[Word]) -> list[Word]:
        """Add a pass; return the words it newly commits."""
        new = self._unseen(words)
        commit = []
        while new and self._pending and normalize(new[0].text) == normalize(self._pending[0].text):
            commit.append(new.pop(0))
            self._pending.pop(0)
        self._pending = new
        self._commit(commit)
        return commit

    def commit_all(self, words: list[Word]) -> list[Word]:
        """The audio ended: everything this pass heard is final."""
        commit = self._unseen(words)
        self._pending = []
        self._commit(commit)
        return commit

    def _unseen(self, words: list[Word]) -> list[Word]:
        new = [w for w in words if normalize(w.text) and w.start > self._last_time - self.START_MARGIN_S]
        # Word timestamps wobble: the first new words may repeat the last
        # committed ones. Drop the longest such overlap (up to 5 words).
        if new and self.committed and abs(new[0].start - self._last_time) < 1.0:
            for n in range(min(self.MAX_OVERLAP_WORDS, len(self.committed), len(new)), 0, -1):
                tail = [normalize(w.text) for w in self.committed[-n:]]
                head = [normalize(w.text) for w in new[:n]]
                if tail == head:
                    new = new[n:]
                    break
        return new

    def _commit(self, words: list[Word]) -> None:
        if words:
            self.committed.extend(words)
            self._last_time = words[-1].end
