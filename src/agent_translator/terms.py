"""Small text helpers for the glossary. No AI here."""

from __future__ import annotations

import re
from collections import Counter

from .document import TAG

CAPITALISED = r"[^\W\d_a-z][\w’'-]*"
PHRASE = re.compile(rf"{CAPITALISED}(?:\s+(?:(?:of|the|and|de|la)\s+){{0,2}}{CAPITALISED}){{0,3}}")

SMALL_WORDS = set(
    "a an and as at but by for from he her his if in it its no not of on or our she so that the their "
    "then there these they this those thus to we what when who with you your".split()
)


def plain(markup: str) -> str:
    """The text without formatting tags."""
    return TAG.sub("", markup)


def frequent_phrases(texts: list[str], limit: int = 60) -> list[str]:
    """Capitalised phrases that recur, ignoring single words that merely start a sentence."""
    counts = Counter()
    for text in texts:
        for m in PHRASE.finditer(text):
            words = m.group().split()
            before = text[: m.start()].rstrip(" \"'“‘([")
            starts_sentence = not before or before[-1] in ".!?:–—"
            while words and words[0].lower() in SMALL_WORDS:
                words.pop(0)
                starts_sentence = False
            phrase = " ".join(words)
            if len(phrase) > 2 and (len(words) > 1 or not starts_sentence):
                counts[phrase] += 1
    return [phrase for phrase, n in counts.most_common(limit) if n > 1]


def is_term(text: str) -> bool:
    """False for whole sentences and for small words such as "the", which have no fixed translation."""
    words = text.lower().split()
    return len(words) <= 6 and words[0] not in SMALL_WORDS - {"the"} and not SMALL_WORDS.issuperset(words)


def terms_in(glossary: dict[str, str], texts: list[str]) -> dict[str, str]:
    """The part of the glossary these texts need, to keep requests small."""
    joined = " ".join(map(plain, texts))
    return {
        term: translation
        for term, translation in glossary.items()
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", joined, re.IGNORECASE)
    }
