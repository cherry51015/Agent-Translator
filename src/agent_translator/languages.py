"""Language names to codes. Hosted models accept any language name."""

CODES = {
    "albanian": "sq", "arabic": "ar", "azerbaijani": "az", "basque": "eu", "bengali": "bn",
    "bulgarian": "bg", "catalan": "ca", "chinese": "zh", "czech": "cs", "danish": "da",
    "dutch": "nl", "english": "en", "esperanto": "eo", "estonian": "et", "finnish": "fi",
    "french": "fr", "galician": "gl", "german": "de", "greek": "el", "hebrew": "he",
    "hindi": "hi", "hungarian": "hu", "indonesian": "id", "irish": "ga", "italian": "it",
    "japanese": "ja", "korean": "ko", "kyrgyz": "ky", "latvian": "lv", "lithuanian": "lt",
    "malay": "ms", "norwegian": "nb", "persian": "fa", "polish": "pl", "portuguese": "pt",
    "romanian": "ro", "russian": "ru", "slovak": "sk", "slovenian": "sl", "spanish": "es",
    "swahili": "sw", "swedish": "sv", "tagalog": "tl", "telugu": "te", "tamil": "ta",
    "thai": "th", "turkish": "tr", "ukrainian": "uk", "urdu": "ur", "vietnamese": "vi",
}  # fmt: skip
NAMES = {code: name.title() for name, code in CODES.items()}


def resolve(language: str) -> tuple[str, str | None]:
    """Return (display name, code or None) for a name such as "Hindi" or a code such as "hi"."""
    key = language.strip().lower()
    if key in NAMES:
        return NAMES[key], key
    return language.strip().title(), CODES.get(key)
