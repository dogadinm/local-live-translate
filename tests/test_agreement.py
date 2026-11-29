import unittest

from live_translate.events import Word
from live_translate.text.agreement import LocalAgreement, normalize
from live_translate.text.sentences import SentenceAssembler, ends_sentence, join_words


def words(text, start=0.0, step=0.5):
    return [Word(start + i * step, start + i * step + 0.4, " " + w) for i, w in enumerate(text.split())]


def texts(ws):
    return [w.text.strip() for w in ws]


class AgreementTests(unittest.TestCase):
    def test_commits_common_prefix_of_two_passes(self):
        a = LocalAgreement()
        self.assertEqual(a.insert(words("Lately I've been hav-")), [])
        committed = a.insert(words("Lately, I've been having a bit"))
        self.assertEqual(texts(committed), ["Lately,", "I've", "been"])  # punctuation ignored
        self.assertEqual(texts(a.tentative), ["having", "a", "bit"])
        self.assertEqual(texts(a.insert(words("Lately, I've been having a bit of"))), ["having", "a", "bit"])

    def test_disagreement_commits_nothing_more(self):
        a = LocalAgreement()
        a.insert(words("the cat sat"))
        self.assertEqual(texts(a.insert(words("the hat sat"))), ["the"])
        self.assertEqual(texts(a.tentative), ["hat", "sat"])

    def test_words_already_committed_are_not_repeated_after_trim(self):
        a = LocalAgreement()
        a.insert(words("one two three four"))
        a.insert(words("one two three four five"))  # commits one..four (end 1.9)
        # Buffer trimmed: the next pass starts near the end, timestamps wobble.
        later = [Word(1.5, 1.9, " four"), Word(2.0, 2.4, " five"), Word(2.5, 2.9, " six")]
        self.assertEqual(texts(a.insert(later)), ["five"])
        self.assertEqual(texts(a.committed), ["one", "two", "three", "four", "five"])

    def test_commit_all_takes_everything_new(self):
        a = LocalAgreement()
        a.insert(words("hello there"))
        a.insert(words("hello there general"))
        self.assertEqual(texts(a.commit_all(words("hello there general Kenobi"))), ["general", "Kenobi"])
        self.assertEqual(a.tentative, [])

    def test_normalize(self):
        self.assertEqual(normalize(" Lately,"), "lately")
        self.assertEqual(normalize("I’m"), "i'm")
        self.assertEqual(normalize(" ..."), "")


class SentenceTests(unittest.TestCase):
    def test_ends_sentence(self):
        for word in ("crisis.", "late!", "really?", 'said."', "end.)", "конец.", "完了。"):
            self.assertTrue(ends_sentence(word), word)
        for word in ("Dr.", "Mr.", "J.", "U.S.", "e.g.", "lately...", "call…", "wait,", "word"):
            self.assertFalse(ends_sentence(word), word)

    def test_assembler_cuts_on_endings_and_keeps_tiny_ones_together(self):
        s = SentenceAssembler(min_words=3)
        out = s.add(words("Hey! You moved the boss late. What is wrong with"))
        self.assertEqual([join_words(x) for x in out], ["Hey! You moved the boss late."])
        self.assertEqual(join_words(s.pending), "What is wrong with")
        self.assertEqual([join_words(x) for x in s.add(words("you?!"))], ["What is wrong with you?!"])
        self.assertEqual(s.flush(), [])

    def test_long_run_is_cut_after_comma(self):
        s = SentenceAssembler(min_words=3, max_words=8)
        out = s.add(words("one two three four five, six seven eight nine"))
        self.assertEqual([join_words(x) for x in out], ["one two three four five,"])
        self.assertEqual(join_words(s.pending), "six seven eight nine")

    def test_flush_returns_unfinished_sentence(self):
        s = SentenceAssembler()
        s.add(words("and that responsibility often falls"))
        self.assertEqual([join_words(x) for x in s.flush()], ["and that responsibility often falls"])
        self.assertEqual(s.pending, [])


if __name__ == "__main__":
    unittest.main()
