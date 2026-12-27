"""Local pronunciation using the Kokoro lexicon and a small Devanagari mapper."""

import json
from pathlib import Path
import re
import unicodedata


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
_LETTERS = dict(zip("abcdefghijklmnopqrstuvwxyz", (
    "æ", "b", "k", "d", "ɛ", "f", "ɡ", "h", "ɪ", "dʒ", "k", "l", "m",
    "n", "ɑ", "p", "k", "ɹ", "s", "t", "ʌ", "v", "w", "ks", "j", "z",
), strict=True))
_CONSONANTS = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहक़ख़ग़ज़फ़ड़ढ़", (
    "k", "kʰ", "ɡ", "ɡʰ", "ŋ", "tʃ", "tʃʰ", "dʒ", "dʒʰ", "ɲ",
    "ʈ", "ʈʰ", "ɖ", "ɖʰ", "ɳ", "t̪", "t̪ʰ", "d̪", "d̪ʰ", "n",
    "p", "pʰ", "b", "bʰ", "m", "j", "ɾ", "l", "ʋ", "ʃ", "ʂ", "s", "ɦ",
    "q", "x", "ɣ", "z", "f", "ɽ", "ɽʰ",
), strict=True))
_VOWELS = dict(zip("अआइईउऊऋएऐओऔािीुूृेैोौ", (
    "ə", "aː", "ɪ", "iː", "ʊ", "uː", "ɾɪ", "eː", "ɛː", "oː", "ɔː",
    "aː", "ɪ", "iː", "ʊ", "uː", "ɾɪ", "eː", "ɛː", "oː", "ɔː",
), strict=True))
_MARKS = dict(zip("ािीुूृेैोौ़्", (*tuple(_VOWELS[key] for key in "ािीुूृेैोौ"), "", ""), strict=True))


def number_words(value: str) -> str:
    if len(value) > 3:
        return " ".join(_ONES[int(digit)] for digit in value)
    number = int(value)
    if number < 20:
        return _ONES[number]
    if number < 100:
        return _TENS[number // 10] + (" " + _ONES[number % 10] if number % 10 else "")
    return (_ONES[number // 100] + " hundred"
            + (" " + number_words(str(number % 100)) if number % 100 else ""))


class EnglishPronunciation:
    def __init__(self, lexicon: str):
        self.words = {}
        for line in Path(lexicon).read_text(encoding="utf-8").splitlines():
            word, _, value = line.partition(" ")
            if value:
                self.words.setdefault(word.casefold(), value.replace(" ", ""))
        self.words["jarvis"] = "dʒˈɑɹvɪs"
        self.words["omega"] = "oʊmˈeɪɡə"

    def render(self, text: str, british: bool = False) -> str:
        text = re.sub(r"[0-9]+", lambda match: number_words(match.group()), text.casefold())
        parts = []
        for word in re.findall(r"[a-z]+(?:['’][a-z]+)?|[.,!?;:—]", text):
            ipa = self.words.get(word.replace("’", "'"))
            if ipa is None:
                ipa = "".join(_LETTERS.get(char, char) for char in word)
            if british:
                if word == "your":
                    ipa = "jɔː"
                ipa = re.sub(r"([ɑɔɜ])ɹ(?=$|[^aeiouæɑɔəɛɪʊʌ])", r"\1ː", ipa)
                ipa = re.sub(r"([əʊ])ɹ(?=$|[^aeiouæɑɔəɛɪʊʌ])", r"\1", ipa)
                ipa = ipa.replace("ᵻ", "ɪ").replace("ɾ", "t")
            parts.append(ipa)
        return re.sub(r" ([.,!?;:])", r"\1", " ".join(parts))


_ACRONYMS = {
    "AI": "A I", "API": "A P I", "CPU": "C P U", "GPU": "G P U",
    "RAM": "ram", "VRAM": "V ram", "USB": "U S B", "URL": "U R L",
    "UK": "U K", "UTC": "U T C", "GB": "gigabytes", "MB": "megabytes",
}


def british_sentences(text: str) -> list[str]:
    """Normalize common written forms while leaving spoken pauses visible."""
    text = unicodedata.normalize("NFKC", text).translate(str.maketrans({
        "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...", "–": "—",
        "‑": "-", "−": "-", "×": " times ", "÷": " divided by ",
    }))
    titles = {"Mr": "Mister", "Mrs": "Missus", "Ms": "Ms", "Dr": "Doctor",
              "Prof": "Professor", "St": "Saint"}
    text = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|St)\.(?=\s)", lambda match: titles[match[1]], text)
    text = re.sub(r"\b(?:[A-Z]\.){2,}", lambda match: match.group().replace(".", " "), text)
    text = re.sub(r"(?<!\d)(\d+)\.(\d+)(?!\d)",
                  lambda match: f"{number_words(match[1])} point "
                  + " ".join(_ONES[int(digit)] for digit in match[2]), text)
    text = re.sub(r"\b[A-Z]{2,4}\b", lambda match: _ACRONYMS.get(match[0], match[0]), text)
    text = re.sub(r"[#*_~`]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return [piece for piece in re.split(r"(?<=[.!?])\s+(?=[A-Za-z0-9])", text) if piece]


class BritishPronunciation:
    def __init__(self, legacy: EnglishPronunciation, gold: Path, silver: Path):
        self.legacy = legacy
        self.words = json.loads(silver.read_text(encoding="utf-8"))
        self.words.update(json.loads(gold.read_text(encoding="utf-8")))

    def lookup(self, word: str, tag: str = "DEFAULT") -> str | None:
        value = self.words.get(word)
        if isinstance(value, dict):
            value = value.get(tag) or value.get("DEFAULT")
        return value if isinstance(value, str) else None

    def word(self, word: str, tag: str) -> str:
        if word.casefold() == "jarvis":
            return "ʤˈɑːvɪs"
        if word.casefold() == "omega":
            return "Qmˈɛɡə"
        exact = self.lookup(word, tag) or self.lookup(word.lower(), tag)
        if exact:
            return exact
        word = word.lower()
        for suffix in ("'s", "s", "es", "ed"):
            if not word.endswith(suffix):
                continue
            root = word[:-len(suffix)]
            stem = self.lookup(root) or (self.lookup(root + "e") if suffix == "ed" else None)
            if not stem:
                continue
            if suffix == "ed":
                ending = "ɪd" if stem[-1] in "td" else ("t" if stem[-1] in "pkfθsʃʧ" else "d")
            else:
                ending = "ɪz" if stem[-1] in "szʃʒʧʤ" else ("s" if stem[-1] in "ptkfθ" else "z")
            return stem + ending
        return self.legacy.render(word, british=True)

    def render(self, text: str) -> str:
        text = re.sub(r"[0-9]+", lambda match: number_words(match.group()), text)
        words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[.,!?;:—]", text)
        parts = []
        for index, word in enumerate(words):
            if len(word) == 1 and not word.isalpha():
                parts.append(word)
                continue
            previous = words[index - 1].casefold() if index else ""
            nearby = {item.casefold() for item in words[max(0, index - 2):index + 4]}
            tag = "DEFAULT"
            if word.casefold() == "read" and (previous in {"have", "had", "has"} or "yesterday" in nearby):
                tag = "VBD"
            elif word.casefold() == "close" and previous in {"please", "to", "will", "can"}:
                tag = "VERB"
            parts.append(self.word(word, tag))
        return re.sub(r" ([.,!?;:])", r"\1", " ".join(parts))


def hindi_pronunciation(text: str) -> str:
    parts = []
    for word in unicodedata.normalize("NFKC", text).split():
        last_letter = max((index for index, character in enumerate(word)
                           if character.isalpha() or character in _MARKS), default=-1)
        for index, char in enumerate(word):
            following = word[index + 1:index + 2]
            if char in _CONSONANTS:
                parts.append(_CONSONANTS[char])
                if index != last_letter and following not in _MARKS:
                    parts.append("ə")
            elif char in _VOWELS:
                parts.append(_VOWELS[char])
            else:
                parts.append({"ं": "̃", "ँ": "̃", "ः": "h", "।": ".", "॥": "."}.get(char, char))
        parts.append(" ")
    return "".join(parts).strip()
