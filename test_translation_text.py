import unittest
from types import SimpleNamespace

from translation_text import translation_units


class TranslationTextTests(unittest.TestCase):
    def test_complete_sentences_split_and_tail_is_preserved(self):
        text = "Tanking is an important role. Now I know what you are thinking"
        self.assertEqual(translation_units(text, "en"),
                         ["Tanking is an important role.", "Now I know what you are thinking"])

    def test_abbreviations_decimals_and_ellipsis(self):
        for text in ("Dr. Smith has 3.5 points.", "I asked Mr. Smith about it.",
                     "We talked to J. Smith today.", "I think it might... Now I am unsure."):
            self.assertEqual(translation_units(text, "en"), [text])

    def test_short_fragments_stay_with_neighbor(self):
        self.assertEqual(translation_units("Bear Grylls. But...", "en"), ["Bear Grylls. But..."])
        self.assertEqual(translation_units("This is a complete sentence. Oh!", "en"),
                         ["This is a complete sentence. Oh!"])

    def test_non_english_is_unchanged(self):
        self.assertEqual(translation_units("A sentence. Another sentence.", "de"), ["A sentence. Another sentence."])

    def test_batch_preserves_order_and_language_prefixes(self):
        from translator import Translator
        engine = Translator.__new__(Translator)
        encoded = []
        def encode(text, **kwargs):
            encoded.append(text)
            return [len(encoded)]
        engine.tokenizer = SimpleNamespace(encode=encode,
            convert_ids_to_tokens=lambda ids: [str(ids[0])],
            convert_tokens_to_ids=lambda tokens: tokens,
            decode=lambda tokens, **kwargs: tokens[0])
        calls = []
        def translate(tokens, **kwargs):
            calls.append((tokens, kwargs))
            return [SimpleNamespace(hypotheses=[[f"translated-{i}"]]) for i in range(len(tokens))]
        engine.translator = SimpleNamespace(translate_batch=translate)
        text = "This is the first sentence. This is the second sentence."
        self.assertEqual(engine.translate(text, "en", "ru"), "translated-0 translated-1")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]['target_prefix'], [['rus_Cyrl'], ['rus_Cyrl']])
        self.assertTrue(all(t[0] == 'eng_Latn' and t[-1] == '</s>' for t in calls[0][0]))


if __name__ == "__main__":
    unittest.main()
