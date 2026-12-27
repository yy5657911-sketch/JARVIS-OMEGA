"""Selectable profiles for the current accent comparison."""

from tempfile import NamedTemporaryFile
from pathlib import Path

PROFILES = {
    "american": ("American English", "Kokoro Michael · General American"),
    "neutral": ("Neutral English", "Kokoro Adam · General American"),
    "indian": ("Indian English", "Indic Tiny TTS · male Indian English"),
    "multilingual": ("Multilingual", "Kokoro Omega · English, Hindi and Hinglish"),
}

HINDI_TRIAL = "नमस्ते। मैंने दरवाज़े बंद कर दिए हैं। क्या आप कुछ पूछना चाहते हैं?"
HINGLISH_TRIAL = "Sir, मैंने आपके notes save कर दिए हैं। Would you like a quick update?"


def preferred_voice(path: Path) -> str:
    try:
        if path.resolve() != path.absolute() or path.stat().st_nlink != 1 or path.stat().st_size > 64:
            return "neutral"
        choice = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return "neutral"
    return choice if choice in PROFILES else "neutral"


def remember_voice(path: Path, choice: str) -> None:
    if choice not in PROFILES:
        raise ValueError("Unknown comparison voice.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="ascii", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        output.write(choice + "\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
