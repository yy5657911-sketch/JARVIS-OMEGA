"""Offline speech engines and half-duplex audio for the optional voice interface."""

from dataclasses import dataclass
from collections import deque
from enum import Enum
from pathlib import Path
from threading import Event
from time import monotonic
import re

from .comparison_setup import PIPER_BRITISH, model_name
from .phonemes import BritishPronunciation, EnglishPronunciation, british_sentences, hindi_pronunciation
from .speech_onnx import KokoroBritish, PiperOnnx, WhisperBase
from .voice_setup import KOKORO, PIPER_VOICES
from .voice_tone import VoiceTone, shape_voice
from .voice_profiles import PROFILES


VOICE_IDS = {"bm_george": 26, "bm_lewis": 27, "bm_daniel": 24}
VOICE_SAMPLE = "Good evening, Sir. All systems are operational. JARVIS OMEGA is at your service."
HINDI_SAMPLE = "नमस्ते। मैं आपकी क्या सहायता कर सकता हूँ?"
DEVICE_RATE = 16000


class VoiceError(RuntimeError):
    pass


class Language(Enum):
    AUTO = "Auto"
    ENGLISH = "English"
    HINDI = "Hindi"
    HINGLISH = "Hinglish"

    @property
    def recognition_hint(self):
        return {Language.ENGLISH: "en", Language.HINDI: "hi"}.get(self, "")

    @property
    def reply_instruction(self):
        return {
            Language.AUTO: "Follow the user's language and script.",
            Language.ENGLISH: "Answer in English.",
            Language.HINDI: "Answer in Hindi using Devanagari.",
            Language.HINGLISH: "Answer in natural Hinglish. Write Hindi words in Devanagari "
                               "and English words in Latin script for pronunciation.",
        }[self]


@dataclass(frozen=True)
class Clip:
    samples: object
    rate: int


def apply_tone(clip: Clip, tone: VoiceTone | None) -> Clip:
    if tone is None:
        return clip
    return Clip(shape_voice(clip.samples, clip.rate, tone), clip.rate)


def playback_resample(samples, source: int, target: int):
    """Band-limited conversion used only when the output rejects the native rate."""
    import numpy as np

    if source == target or not len(samples):
        return samples
    radius = 16
    taps = np.arange(1 - radius, radius + 1)
    cutoff = min(1.0, target / source) * 0.95
    output = np.empty(round(len(samples) * target / source), dtype="float32")
    for start in range(0, len(output), 8192):
        stop = min(start + 8192, len(output))
        positions = np.arange(start, stop) * source / target
        indices = positions.astype("int64")[:, None] + taps
        distance = positions[:, None] - indices
        window = (0.5 + 0.5 * np.cos(np.pi * distance / radius)) * (np.abs(distance) < radius)
        weights = cutoff * np.sinc(cutoff * distance) * window
        output[start:stop] = np.sum(samples[indices.clip(0, len(samples) - 1)] * weights, axis=1) / weights.sum(axis=1)
    return output


def shorten_tail_silence(samples, rate: int, keep_seconds: float = 0.22):
    """Reduce extended model tail padding without cutting any detected ending."""
    import numpy as np

    data = np.asarray(samples, dtype="float32")
    block = max(1, rate // 100)
    complete = len(data) // block
    if not complete:
        return data
    full = data[:complete * block].reshape(-1, block)
    audible = np.flatnonzero(np.max(np.abs(full), axis=1) >= 0.003)
    if not audible.size or np.any(np.abs(data[complete * block:]) >= 0.003):
        return data
    end = (audible[-1] + 1) * block + round(rate * keep_seconds)
    return data[:end]


def wake_phrase(text: str) -> bool:
    return " ".join(re.findall(r"[a-z]+", text.lower())) in {"hey jarvis", "hey jar vis"}


def wake_command(text: str) -> str | None:
    match = re.match(r"^\s*hey[,\s]+jar\s*vis\b[\s,.!?;:–—-]*(.*)", text, flags=re.IGNORECASE)
    return match[1].strip() if match else None


class SpeechGate:
    """20 ms frames, adaptive noise floor, three voiced frames and 480 ms to end."""
    def __init__(self):
        self.floor = .001
        self.consecutive = 0
        self.quiet = 0
        self.started = False

    def feed(self, energy: float) -> bool:
        voiced = energy >= max(.003, self.floor * 3)
        if not self.started:
            self.consecutive = self.consecutive + 1 if voiced else 0
            if not voiced:
                self.floor = .96 * self.floor + .04 * energy
            self.started = self.consecutive >= 3
        self.quiet = self.quiet + 1 if self.started and not voiced else 0
        return self.quiet >= 24


def speech_parts(text: str) -> list[tuple[str, str]]:
    """Group adjacent words by script so the speech engine can change languages."""
    groups = []
    language = "en"
    for word in re.findall(r"\S+", text):
        if re.search(r"[\u0900-\u097f]", word):
            language = "hi"
        elif re.search(r"[A-Za-z]", word):
            language = "en"
        if groups and groups[-1][0] == language:
            groups[-1][1].append(word)
        else:
            groups.append((language, [word]))
    return [(language, " ".join(words)) for language, words in groups]


class VoiceEngines:
    def __init__(self, models):
        self.models = models
        self.recognizer = None
        self.kokoro = None
        self.piper = {}
        self.english = None
        self.uk_words = None
        self.indic_english = None

    def files(self, *names):
        from .asset_integrity import verify_voice
        paths = [self.models / name for name in names]
        if not all(path.exists() for path in paths):
            raise VoiceError("Voice models are missing. Run the approved voice setup first.")
        return [str(verify_voice(path, name)) for path, name in zip(paths, names)]

    def transcribe(self, clip: Clip, language: Language = Language.AUTO) -> str:
        return self.recognizer_engine().transcribe(clip.samples, clip.rate, language.recognition_hint)

    def recognizer_engine(self):
        if self.recognizer is None:
            self.recognizer = WhisperBase(*self.files(
                "base-encoder.int8.onnx", "base-decoder.int8.onnx", "base-tokens.txt"))
        return self.recognizer

    def british_words(self):
        if self.uk_words is None:
            legacy, gold, silver = self.files(
                f"{KOKORO}/lexicon-us-en.txt", "gb_gold.json", "gb_silver.json")
            self.uk_words = BritishPronunciation(EnglishPronunciation(legacy), Path(gold), Path(silver))
        return self.uk_words

    def kokoro_engine(self):
        if self.kokoro is None:
            self.kokoro = KokoroBritish(*self.files(
                f"{KOKORO}/model.onnx", f"{KOKORO}/voices.bin", f"{KOKORO}/tokens.txt",
                f"{KOKORO}/lexicon-us-en.txt"))
        return self.kokoro

    def british(self, text: str, voice: str, natural: bool = False) -> Clip:
        engine = self.kokoro_engine()
        engine.british = self.british_words() if natural else None
        return Clip(*engine.generate(text, speaker=VOICE_IDS[voice], natural=natural))

    def profile_segment(self, text: str, voice: str, language: str) -> Clip:
        if language == "hi" and voice != "multilingual":
            return self.fallback(text, "hi")
        if voice == "indian":
            if self.indic_english is None:
                from .indic_english import IndicEnglish

                self.files(*("indic-tiny-english/" + n for n in
                             ("config.json", "text_encoder.onnx", "flow_decoder.onnx", "vocoder.onnx")))
                self.indic_english = IndicEnglish(self.models / "indic-tiny-english")
            return Clip(*self.indic_english.generate(text))
        return Clip(*self.kokoro_engine().generate(
            text, speaker={"neutral": 11, "american": 16}[voice], natural=True,
            british_accent=False,
        ))

    def multilingual_sentence(self, sentence: str) -> Clip:
        engine = self.kokoro_engine()
        simplify = str.maketrans({"ɦ": "h", "ʈ": "t", "ɖ": "d", "ɳ": "n",
                                  "ɽ": "ɹ", "ɾ": "ɹ", "ʋ": "v", "ʂ": "ʃ", "̪": "", "ʰ": "h"})
        phones = " ".join(
            hindi_pronunciation(segment).translate(simplify).replace("tʃ", "ʧ").replace("dʒ", "ʤ")
            if language == "hi" else engine.phonemizer.render(segment)
            for language, segment in speech_parts(sentence)
        )
        return Clip(*engine.generate(sentence, speaker=33, natural=True,
                                     british_accent=False, phonemes=phones))

    def profile_clips(self, text: str, voice: str):
        # Synthesise a sentence at a time while retaining native model timing.
        for paragraph in re.split(r"(?<=।)\s+", text):
            for sentence in british_sentences(paragraph):
                if voice == "multilingual":
                    clip = self.multilingual_sentence(sentence)
                    yield Clip(shorten_tail_silence(clip.samples, clip.rate), clip.rate)
                    continue
                for language, segment in speech_parts(sentence):
                    clip = self.profile_segment(segment, voice, language)
                    yield Clip(shorten_tail_silence(clip.samples, clip.rate), clip.rate)

    def natural_british(self, text: str, voice: str) -> Clip:
        import numpy as np

        if voice in VOICE_IDS:
            clips = [self.british(sentence, voice, natural=True) for sentence in british_sentences(text)]
            if not clips:
                raise VoiceError("There is no English text to read.")
            return Clip(np.concatenate([shorten_tail_silence(clip.samples, clip.rate) for clip in clips]),
                        clips[0].rate)
        words = self.british_words()
        if voice not in self.piper:
            name = model_name(voice)
            self.piper[voice] = PiperOnnx(*self.files(f"{name}.onnx", f"{name}.onnx.json"))
        piper = self.piper[voice]
        speaker = PIPER_BRITISH[voice][2]
        phones = str.maketrans({
            "A": "eɪ", "I": "aɪ", "O": "oʊ", "Q": "oʊ", "W": "aʊ", "Y": "ɔɪ",
            "ʧ": "tʃ", "ʤ": "dʒ", "ᵊ": "ə", "ᵻ": "ɪ", "—": ",",
        })
        clips = [shorten_tail_silence(
            piper.generate_phones(words.render(sentence).translate(phones), speaker, british=True)[0],
            piper.rate) for sentence in british_sentences(text)]
        if not clips:
            raise VoiceError("There is no English text to read.")
        return Clip(np.concatenate(clips), piper.rate)

    def fallback(self, text: str, language: str) -> Clip:
        if language not in self.piper:
            name = PIPER_VOICES[language][2]
            model, config = self.files(f"{name}.onnx", f"{name}.onnx.json")
            self.piper[language] = PiperOnnx(model, config)
        if language == "en" and self.english is None:
            self.english = EnglishPronunciation(self.files(f"{KOKORO}/lexicon-us-en.txt")[0])
        return Clip(*self.piper[language].generate(text, language, self.english))

    def english_clip(self, text: str, voice: str, notify) -> Clip:
        if voice in PIPER_BRITISH:
            return self.natural_british(text, voice)
        if voice == "bm_daniel":
            return self.natural_british(text, voice)
        try:
            return self.british(text, voice)
        except Exception:
            notify("Kokoro unavailable. Using Piper English.")
            return self.fallback(text, "en")

    def speak(self, text: str, voice: str, audio, stop: Event, notify, tone: VoiceTone | None = None):
        if len(text) > 700:
            text = text[:701].rsplit(maxsplit=1)[0]
        if voice in PROFILES:
            clips = self.profile_clips(text, voice)
            while not stop.is_set() and (clip := next(clips, None)) is not None:
                audio.play(apply_tone(clip, tone), stop)
            return
        sentences = (british_sentences(text) if voice in {*PIPER_BRITISH, "bm_daniel"}
                     else re.split(r"(?<=[.!?।])\s+", text))
        for language, segment in (part for sentence in sentences for part in speech_parts(sentence)):
            if stop.is_set():
                break
            clip = (self.fallback(segment, "hi") if language == "hi"
                    else self.english_clip(segment, voice, notify))
            if not stop.is_set():
                audio.play(apply_tone(clip, tone), stop)


class AudioIO:
    def capture(self, release: Event, cancel: Event, seconds: float = 20,
                endpoint=False, listen_seconds=4) -> Clip | None:
        import numpy as np
        import sounddevice as sd

        if release.is_set() or cancel.is_set():
            return None
        rate = DEVICE_RATE
        try:
            sd.check_input_settings(samplerate=rate, channels=1, dtype="float32")
        except sd.PortAudioError:
            rate = int(sd.query_devices(kind="input")["default_samplerate"])
        blocks = []
        pre_roll = deque(maxlen=10)
        stopped = Event()
        gate = SpeechGate()

        def on_input(data, frames, timing, status):
            if release.is_set() or cancel.is_set():
                raise sd.CallbackStop
            block = data[:, 0].copy()
            if not endpoint:
                blocks.append(block)
                return
            was_started = gate.started
            done = gate.feed(float(np.sqrt(np.mean(block ** 2))))
            if was_started:
                blocks.append(block)
            else:
                pre_roll.append(block)
                if gate.started:
                    blocks.extend(pre_roll)
            if done:
                stopped.set()
                raise sd.CallbackStop

        with sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                            callback=on_input, blocksize=max(1, rate // (50 if endpoint else 25))):
            deadline = monotonic() + seconds
            initial_deadline = monotonic() + listen_seconds
            while not release.is_set() and not cancel.is_set() and monotonic() < deadline:
                if stopped.wait(0.02) or (endpoint and not gate.started and monotonic() >= initial_deadline):
                    break
        if cancel.is_set() or not blocks:
            return None
        samples = np.concatenate(blocks)
        if len(samples) < rate // 4 or float(np.sqrt(np.mean(samples ** 2))) < 0.002:
            return None
        return Clip(samples, rate)

    def play(self, clip: Clip, stop: Event, settle=True) -> None:
        import numpy as np
        import sounddevice as sd

        if stop.is_set():
            return
        samples = np.asarray(clip.samples, dtype="float32")
        if not len(samples):
            raise VoiceError("The synthesizer returned an empty clip.")
        rate = clip.rate
        try:
            sd.check_output_settings(samplerate=rate, channels=1, dtype="float32")
        except sd.PortAudioError:
            rate = int(sd.query_devices(kind="output")["default_samplerate"])
            samples = playback_resample(samples, clip.rate, rate)
        try:
            sd.play(samples, rate)
            stream = sd.get_stream()
            while stream.active and not stop.wait(0.025):
                pass
        finally:
            sd.stop()
            # Delay reopening the microphone while the physical speaker output decays.
            if settle:
                Event().wait(0.20)
