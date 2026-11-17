"""Sentence boundaries: what gets translated as one unit."""
import re

from ..events import Word

ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e"}
_CLOSERS = '"”’)»'
_END = re.compile(r"([.!?。！？]+)[" + re.escape(_CLOSERS) + r"]*$")


def ends_sentence(word: str) -> bool:
    """Does this word (with its punctuation) end a sentence?

    Not after abbreviations or initials ("Dr.", "J."), and not after "..."
    or "..", which Whisper uses for trailing, unfinished clauses.
    """
    word = word.strip()
    match = _END.search(word)
    if not match:
        return False
    punctuation = match.group(1)
    if ".." in punctuation or "…" in word:
        return False
    if punctuation == ".":
        stem = word[:match.start()].lower()
        if stem in ABBREVIATIONS or re.fullmatch(r"(?:[a-z]\.)*[a-z]", stem):
            return False
    return True


def join_words(words: list[Word]) -> str:
    """Whisper words carry their own leading spaces."""
    return "".join(w.text for w in words).strip()


class SentenceAssembler:
    """Collect committed words; hand out complete sentences.

    A sentence shorter than `min_words` is not closed on its own ("Hey!"):
    alone, tiny fragments translate badly, so it joins the next sentence. A
    run of `max_words` without an ending is cut after its last comma in the
    second half, or as a whole.
    """

    def __init__(self, min_words: int = 3, max_words: int = 30):
        if not 1 <= min_words <= max_words:
            raise ValueError("Need 1 <= min_words <= max_words")
        self.min_words = min_words
        self.max_words = max_words
        self.pending: list[Word] = []

    def add(self, words: list[Word]) -> list[list[Word]]:
        sentences = []
        for word in words:
            self.pending.append(word)
            if len(self.pending) >= self.min_words and ends_sentence(word.text):
                sentences.append(self.pending)
                self.pending = []
            elif len(self.pending) >= self.max_words:
                sentences.append(self._cut_long())
        return sentences

    def flush(self) -> list[list[Word]]:
        sentences, self.pending = ([self.pending] if self.pending else []), []
        return sentences

    def _cut_long(self) -> list[Word]:
        half = len(self.pending) // 2
        cut = len(self.pending)
        for i in range(len(self.pending) - 1, half - 1, -1):
            if self.pending[i].text.rstrip().endswith((",", ";", ":", "—", "-")):
                cut = i + 1
                break
        sentence, self.pending = self.pending[:cut], self.pending[cut:]
        return sentence


def sentence_groups(text: str, language: str | None) -> list[str]:
    """Split one recognised phrase into translation inputs (phrase mode).

    Conservative: English only until other languages have regression
    examples; a boundary needs a capital letter after it; tiny pieces stay
    with a neighbour.
    """
    text = text.strip()
    if language != "en":
        return [text] if text else []
    parts = []
    start = 0
    for match in re.finditer(r'[.!?]+["”’\)]*\s+(?=[A-Z])', text):
        prefix = text[start:match.start()]
        word = prefix.split()[-1] if prefix.split() else ""
        punctuation = match.group().strip().rstrip('"”’)')
        if punctuation == "." and (word.lower() in ABBREVIATIONS
                                    or re.fullmatch(r'(?:[A-Za-z]\.)*[A-Za-z]', word)):
            continue
        if ".." in punctuation:
            continue
        parts.append(text[start:match.end()].strip())
        start = match.end()
    parts.append(text[start:].strip())
    grouped = []
    for part in parts:
        if not part:
            continue
        # Tiny fragments are prone to hallucinated completions in isolation.
        if grouped and (len(part.split()) < 3 or len(grouped[-1].split()) < 3):
            grouped[-1] += " " + part
        else:
            grouped.append(part)
    return grouped
