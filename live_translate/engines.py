"""Which module implements which engine. The only place that knows the list.

    profile.asr = "whisper"            -> live_translate.asr.whisper
    profile.mt  = "nllb" | "opus" | "llm" -> live_translate.mt.<name>

Each backend module has `from_profile(profile)` returning an object that
implements the interface (asr/base.Recognizer, mt/base.Translator). Adding
an engine = a module with from_profile() + one line here. Modules are
imported only when chosen, so unused engines cost nothing.
"""
import importlib
from dataclasses import replace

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


def create_draft_translator(profile):
    """The cheap translator for drafts, or None when drafts use the main one."""
    if not profile.mt_draft or not profile.translate_drafts:
        return None
    # Same settings as the main translator except engine, model and device;
    # beam 1, since a draft is on screen for about a second.
    draft = replace(profile, mt=profile.mt_draft, mt_model=profile.mt_draft_model,
                    mt_device=profile.mt_draft_device, mt_compute_type="auto", mt_beam=1)
    return _create(TRANSLATORS, "translator", draft.mt, draft)
