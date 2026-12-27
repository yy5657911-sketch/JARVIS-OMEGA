"""Local model and device checks using only a synthetic test phrase."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import wave

from .core import Assistant
from .providers import create_provider
from .storage import History, configure_logging
from .voice import Clip, HINDI_SAMPLE, Language, VOICE_IDS, VOICE_SAMPLE, VoiceEngines, wake_phrase
from .voice_setup import voice_directory


def write_wave(path: Path, clip) -> None:
    import numpy as np

    if path.is_symlink() or path.resolve() != path.absolute() or (path.exists() and path.stat().st_nlink != 1):
        raise ValueError("Refusing to overwrite a linked voice sample.")
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream, wave.open(stream, "wb") as output:
            output.setparams((1, 2, clip.rate, 0, "NONE", "not compressed"))
            output.writeframes((np.clip(clip.samples, -1, 1) * 32767).astype("<i2").tobytes())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    import numpy as np
    import sounddevice as sd

    parser = ArgumentParser()
    parser.add_argument("--hindi-fixture", type=Path, help="Optional public 16-bit mono speech fixture.")
    args = parser.parse_args()
    configure_logging(None)
    root = voice_directory()
    engines = VoiceEngines(root / "models")
    for kind in ("input", "output"):
        device = sd.query_devices(kind=kind)
        check = sd.check_input_settings if kind == "input" else sd.check_output_settings
        check(channels=1, samplerate=device["default_samplerate"], dtype="float32")
        print(f"{kind} device available at {device['default_samplerate']:.0f} Hz", flush=True)
    samples = root / "samples"
    samples.mkdir(exist_ok=True)
    for voice in VOICE_IDS:
        started = perf_counter()
        clip = engines.british(VOICE_SAMPLE, voice)
        assert len(clip.samples) > clip.rate and np.isfinite(clip.samples).all()
        write_wave(samples / f"{voice}.wav", clip)
        print(f"{voice}: {len(clip.samples) / clip.rate:.2f} s of audio, "
              f"{perf_counter() - started:.2f} s to generate/save", flush=True)
    for language, sentence in (("en", "What is six times seven?"), ("hi", HINDI_SAMPLE)):
        started = perf_counter()
        clip = engines.fallback(sentence, language)
        assert len(clip.samples) and np.isfinite(clip.samples).all()
        print(f"Piper {language}: {perf_counter() - started:.2f} s to synthesize", flush=True)
        started = perf_counter()
        transcribed = engines.transcribe(clip, Language.ENGLISH if language == "en" else Language.HINDI)
        print(f"Whisper {language}: {perf_counter() - started:.2f} s; {transcribed!r}", flush=True)
        if language == "en":
            assert ("six" in transcribed.casefold() or "6" in transcribed), transcribed
            history = History()
            try:
                reply = Assistant(create_provider(), history).converse(transcribed)
            finally:
                history.close()
            assert "42" in reply.text, reply.text
            response = engines.british(reply.text, "bm_george")
            assert len(response.samples) > 0
            print(f"Offline speech-to-answer loop: {reply.text}", flush=True)
        elif not any("\u0900" <= character <= "\u097f" for character in transcribed):
            print("Diagnostic: the synthetic Hindi sample was misrecognised. "
                  "Use the natural Hindi fixture to verify speech recognition.", flush=True)
    if args.hindi_fixture:
        with wave.open(str(args.hindi_fixture), "rb") as source:
            assert source.getsampwidth() == 2 and source.getnchannels() == 1
            clip = Clip(np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
                        .astype("float32") / 32768, source.getframerate())
        started = perf_counter()
        text = engines.transcribe(clip, Language.HINDI)
        assert any("\u0900" <= character <= "\u097f" for character in text), text
        print(f"Natural Hindi fixture: {perf_counter()-started:.2f} s; {text!r}", flush=True)
    key = engines.british("Hey JARVIS.", "bm_lewis")
    wake_transcript = engines.transcribe(key, Language.ENGLISH)
    print(f"Wake-phrase check: {wake_transcript!r}; matched={wake_phrase(wake_transcript)}", flush=True)
    assert wake_phrase(wake_transcript), wake_transcript


if __name__ == "__main__":
    main()
