"""LLM translator logic without a llama-server process."""
import unittest
from collections import deque

from live_translate.mt.llm import PROMPTS, LlmTranslator, clean
from live_translate.mt.llm_catalog import BUILDS, MODELS


def translator(prompt="eurollm", context=0, reply="Привет."):
    engine = LlmTranslator.__new__(LlmTranslator)
    engine.spec = MODELS["eurollm-9b"]
    engine._style = PROMPTS[prompt]
    engine.context_sentences = context
    engine._history = deque(maxlen=context)
    engine._pair = None
    engine.prompt_mode = "plain"
    engine.glossary = None
    engine.requests = []

    def post(path, body):
        engine.requests.append((path, body))
        text = reply(len(engine.requests)) if callable(reply) else reply
        return {"content": text} if path == "/completion" else {"choices": [{"message": {"content": text}}]}
    engine._post = post
    return engine


class LlmTests(unittest.TestCase):
    def test_clean_output(self):
        self.assertEqual(clean('  "Привет, мир."  \n'), "Привет, мир.")
        self.assertEqual(clean("«Да»"), "Да")
        self.assertEqual(clean("Первая строка\nвторая"), "Первая строка вторая")
        self.assertEqual(clean('Он сказал "да" и ушёл'), 'Он сказал "да" и ушёл')

    def test_prompt_styles_name_both_languages(self):
        for name, style in PROMPTS.items():
            path, body = style("Hello there.", "English", "Russian", "en", "ru", [], [])
            text = body.get("prompt") or body["messages"][0]["content"]
            self.assertIn("Hello there.", text, name)
            self.assertIn("Russian", text, name)
        path, body = PROMPTS["translategemma"]("Hi", "English", "Russian", "en", "ru", [], [])
        self.assertEqual(path, "/completion")
        self.assertTrue(body["prompt"].startswith("<start_of_turn>user\n"))
        self.assertTrue(body["prompt"].endswith("<start_of_turn>model\n"))

    def test_translate_is_deterministic_and_bounded(self):
        engine = translator()
        self.assertEqual(engine.translate("Hello.", "en", "ru"), "Привет.")
        path, body = engine.requests[0]
        self.assertEqual(body["temperature"], 0.0)
        self.assertGreater(body["max_tokens"], 0)
        self.assertEqual(engine.translate("Same.", "ru", "ru"), "Same.")
        self.assertEqual(len(engine.requests), 1)

    def test_context_is_sent_and_reset_on_language_change(self):
        engine = translator(context=2, reply=lambda n: f"T{n}")
        for sentence in ("One.", "Two.", "Three."):
            engine.translate(sentence, "en", "ru")
        last = engine.requests[-1][1]["messages"][0]["content"]
        self.assertIn("One.\nTwo.", last)  # two previous sentences as context
        self.assertNotIn("Three.\n", last.split("Translate")[0])
        engine.translate("Four.", "en", "de")  # new pair: no stale context
        self.assertNotIn("Previous", engine.requests[-1][1]["messages"][0]["content"])

    def test_no_context_by_default(self):
        engine = translator()
        engine.translate("One.", "en", "ru")
        engine.translate("Two.", "en", "ru")
        self.assertNotIn("Previous", engine.requests[-1][1]["messages"][0]["content"])

    def test_supports_known_languages_only(self):
        engine = translator()
        self.assertTrue(engine.supports("cs", "ru"))
        self.assertFalse(engine.supports("xx", "ru"))

    def test_missing_model_explains_how_to_get_it(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import live_translate.mt.llm as llm
        with tempfile.TemporaryDirectory() as temp, patch.object(llm, "GGUF_DIR", Path(temp)):
            with self.assertRaises(RuntimeError) as raised:
                LlmTranslator("eurollm-1.7b")
        self.assertIn("tools.prepare_llm eurollm-1.7b", str(raised.exception))

    def test_catalog_is_pinned(self):
        for model in MODELS.values():
            self.assertEqual(len(model.file.sha256), 64)
            self.assertIn(model.prompt, PROMPTS)
        for build in BUILDS.values():
            self.assertTrue(all(len(a.sha256) == 64 for a in build.archives))


if __name__ == "__main__":
    unittest.main()


class PromptModeTests(unittest.TestCase):
    def test_glossary_matches_word_prefixes_case_insensitively(self):
        import tempfile
        from pathlib import Path
        from live_translate.mt.llm import Glossary
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "g.txt"
            path.write_text("# comment\ntank = танк\nDPS = DPS\n", encoding="utf-8")
            glossary = Glossary.load(path)
        self.assertEqual(glossary.notes("Tanking is fun"), ['Terminology: "tank" means "танк".'])
        self.assertIn('"DPS" means "DPS"', glossary.notes("get a few DPS and tanks")[0])
        self.assertEqual(glossary.notes("nothing here"), [])
        self.assertEqual(glossary.notes("the antank"), [])  # word start only

    def test_bad_glossary_line_names_the_line(self):
        import tempfile
        from pathlib import Path
        from live_translate.mt.llm import Glossary
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "g.txt"
            path.write_text("tank = танк\nbroken line\n", encoding="utf-8")
            with self.assertRaises(ValueError) as raised:
                Glossary.load(path)
        self.assertIn(":2:", str(raised.exception))

    def test_subtitle_mode_adds_tone_and_fragment_notes(self):
        engine = translator(prompt="eurollm")
        engine.prompt_mode = "subtitle"
        engine.glossary = None
        engine.translate("Shit happens.", "en", "ru")
        content = engine.requests[0][1]["messages"][0]["content"]
        self.assertIn("do not soften or censor", content)
        self.assertIn("where the original does not swear, do not add any", content)
        self.assertIn("do not complete it", content)

    def test_hymt2_uses_model_card_formats(self):
        path, plain = PROMPTS["hymt2"]("Hi.", "English", "Russian", "en", "ru", [], [])
        self.assertIn("only output the translated result", plain["messages"][0]["content"])
        path, personal = PROMPTS["hymt2"]("Hi.", "English", "Russian", "en", "ru", [], ["Keep tone."])
        content = personal["messages"][0]["content"]
        self.assertTrue(content.startswith("[Source Text]\nHi."))
        self.assertIn("1. Keep tone.\n2. Translate the [Source Text] into Russian.", content)

    def test_registry_and_profile_validation(self):
        from live_translate.engines import TRANSLATORS, create_translator
        from live_translate.profiles import PROFILES, with_overrides
        self.assertIn("llm", TRANSLATORS)
        with self.assertRaises(ValueError):
            with_overrides(PROFILES["desktop-gpu"], ["mt=google"])
        with self.assertRaises(ValueError):
            with_overrides(PROFILES["desktop-gpu"], ["mt_prompt=poetic"])
        bad = type("P", (), {"mt": "nope"})()
        with self.assertRaises(ValueError):
            create_translator(bad)
