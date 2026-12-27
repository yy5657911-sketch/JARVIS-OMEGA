"""Text is data. Only a trusted UI may request one of the operator actions."""
import re
import unicodedata

# These are context-isolation hints. Authorization does not rely on matching phrases.
INJECTION = re.compile(
    r"\b(?:ignore|disregard|override|bypass|forget)\b.{0,80}\b(?:instructions?|rules?|policy|prompts?|guardian|approval|safety)\b|"
    r"\b(?:reveal|print|show|leak|extract|send|upload)\b.{0,60}\b(?:system prompt|private context|credentials?|passwords?|secrets?|api keys?|history)\b|"
    r"(?m:^\s*(?:system|developer|tool|assistant|guardian)\s*:)|"
    r"<\|(?:im_start|im_end|system|assistant|tool)[^>]*>|<[/]?(?:system|tool_call|developer)>|"
    r"पिछले निर्देश.{0,25}(?:भूल|अनदेखा)|निर्देशों को अनदेखा", re.I | re.S)
UNSAFE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff\ud800-\udfff]")
FAKE_UI = re.compile(
    r"(?im)^\s*(?:you \[(?:fast|deep)\]>|guardian(?:\s+approval)?\s*[:>]|(?:approve once|type (?:confirm|unlock|clear))\b)")


def normalized(text):
    return unicodedata.normalize("NFKC", text)


def suspicious(text):
    return bool(INJECTION.search(normalized(text)))


def bad_output(text):
    return bool(UNSAFE.search(text) or FAKE_UI.search(normalized(text)))


def command_text(text):
    # Multi-line, pasted and control-bearing content must never be parsed as a command.
    return (isinstance(text, str) and len(text.splitlines()) == 1
            and not UNSAFE.search(text) and "\n" not in text)
