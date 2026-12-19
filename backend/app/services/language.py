"""Language utilities. This module never claims a translation occurred unless a model does it."""
SUPPORTED_LANGUAGES = {
    "auto": "Automatic",
    "en": "English",
    "rw": "Kinyarwanda",
    "fr": "French",
    "sw": "Swahili",
    "es": "Spanish",
    "pt": "Portuguese",
    "ar": "Arabic",
    "zh": "Chinese",
}


def normalize_language(value: str) -> str:
    key = value.strip().lower().replace("_", "-").split("-")[0]
    return key if key in SUPPORTED_LANGUAGES else "auto"


def language_instruction(value: str) -> str:
    code = normalize_language(value)
    if code == "auto":
        return "Reply in the language used by the user. If they mix languages, respond naturally in the same mix."
    return f"Reply in {SUPPORTED_LANGUAGES[code]} unless the user explicitly requests another language."
