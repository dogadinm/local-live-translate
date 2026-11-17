"""Conservative sentence grouping for independent NLLB translation inputs."""
import re


def translation_units(text: str, language: str | None) -> list[str]:
    text = text.strip()
    # English boundaries only until other languages have regression examples.
    if language != "en":
        return [text] if text else []
    parts = []
    start = 0
    for match in re.finditer(r'[.!?]+["\u201d\u2019\)]*\s+(?=[A-Z])', text):
        prefix = text[start:match.start()]
        word = prefix.split()[-1] if prefix.split() else ""
        punctuation = match.group().strip().rstrip('"\u201d\u2019)')
        # Do not cut names, abbreviations or hesitant/unfinished clauses.
        if punctuation == "." and (word.lower() in {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc"}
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
