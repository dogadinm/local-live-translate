"""Which module implements which engine. The only place that knows the list.

    profile.asr = "whisper"            -> live_translate.asr.whisper
    profile.mt  = "nllb" | "opus" | "llm" -> live_translate.mt.<name>

Each backend module has `from_profile(profile)` returning an object that
implements the interface (asr/base.Recognizer, mt/base.Translator). Adding
an engine = a module with from_profile() + one line here. Modules are
imported only when chosen, so unused engines cost nothing.
"""
import importlib

RECOGNIZERS = {
    "whisper": "live_translate.asr.whisper",
}
TRANSLATORS = {
    "nllb": "live_translate.mt.nllb",
    "opus": "live_translate.mt.opus",
    "llm": "live_translate.mt.llm",
}


def _create(table: dict[str, str], kind: str, name: str, profile):
    module = table.get(name)
    if module is None:
        raise ValueError(f"Unknown {kind} {name!r}. Available: {', '.join(table)}")
    return importlib.import_module(module).from_profile(profile)


def create_recognizer(profile):
    return _create(RECOGNIZERS, "recogniser", profile.asr, profile)


def create_translator(profile):
    return _create(TRANSLATORS, "translator", profile.mt, profile)
