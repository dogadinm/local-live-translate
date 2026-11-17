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
            path, body = style("Hello there.", "English", "Russian", "en", "ru", [])
            text = body.get("prompt") or body["messages"][0]["content"]
            self.assertIn("Hello there.", text, name)
            self.assertIn("Russian", text, name)
        path, body = PROMPTS["translategemma"]("Hi", "English", "Russian", "en", "ru", [])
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
        if (MODELS["eurollm-1.7b"].filename and
                __import__("live_translate.mt.llm", fromlist=["model_path"]).model_path("eurollm-1.7b").exists()):
            self.skipTest("model present on this machine")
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
