"""Explicit download step. The voice app itself performs no model downloads."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from .storage import local_state_directory
from .asset_integrity import VOICE_FILES, verify_voice


KOKORO = "kokoro-multi-lang-v1_0"
WHISPER = "https://huggingface.co/csukuangfj/sherpa-onnx-whisper-base/resolve/31dc0cc3b59ba4a0b52941f1d6dce9c0e30311b4"
PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve"
PIPER_VOICES = {
    "en": ("e70533d", "en/en_US/john/medium", "en_US-john-medium"),
    "hi": ("1af0d6b", "hi/hi_IN/pratham/medium", "hi_IN-pratham-medium"),
}


def voice_directory() -> Path:
    root = local_state_directory()
    voice = root / "voice"
    if voice.resolve() != voice:
        raise ValueError("Voice data path resolves outside its configured location.")
    return voice


def download(url: str, destination: Path) -> None:
    from .windows_native import Windows
    if not url.startswith(("https://github.com/", "https://huggingface.co/",
                           "https://raw.githubusercontent.com/")):
        raise ValueError("Unknown download host.")
    curl = Windows().windows / "System32" / "curl.exe"
    if not curl.is_file() or curl.resolve() != curl:
        raise ValueError("Windows curl was not found at its trusted path.")
    print(f"Downloading {destination.name}", flush=True)
    subprocess.run(
        [str(curl), "-q", "--fail", "--location", "--proto-redir", "=https", "--silent", "--show-error",
         "--proto", "=https", "--retry", "2", "--connect-timeout", "20",
         "--max-time", "900", "--output", str(destination), url],
        check=True,
    )


def setup() -> None:
    root = voice_directory()
    models = root / "models"
    if models.resolve() != models:
        raise ValueError("Voice models directory resolves outside its configured location.")
    models.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="downloads-", dir=root) as temporary:
        stage = Path(temporary)
        assets = {
            name: f"{WHISPER}/{name}"
            for name in ("base-encoder.int8.onnx", "base-decoder.int8.onnx", "base-tokens.txt")
        }
        for revision, directory, name in PIPER_VOICES.values():
            for suffix in (".onnx", ".onnx.json"):
                filename = name + suffix
                assets[filename] = f"{PIPER}/{revision}/{directory}/{filename}"
        pending = {name: url for name, url in assets.items() if not (models / name).is_file()}
        archive = f"{KOKORO}.tar.bz2"
        if not (models / KOKORO / "model.onnx").is_file():
            pending[archive] = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{archive}"
        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(lambda entry: download(entry[1], stage / entry[0]), pending.items()):
                pass
        if archive in pending:
            with tarfile.open(stage / archive) as bundle:
                # Extract just the four pinned files used by this runner. No archive
                # supplied paths, links, permissions or metadata reach the filesystem.
                from shutil import copyfileobj
                (stage / KOKORO).mkdir()
                required = {n for n in VOICE_FILES if n.startswith(KOKORO + "/")}
                for member in bundle:
                    if member.name not in required:
                        continue
                    if not member.isfile() or not 0 < member.size <= 500_000_000:
                        raise ValueError("Invalid model package.")
                    with bundle.extractfile(member) as src, (stage / member.name).open("xb") as dst:
                        copyfileobj(src, dst)
                    verify_voice(stage / member.name, member.name)
                    required.remove(member.name)
                if required:
                    raise ValueError("Incomplete model package.")
            (stage / KOKORO).rename(models / KOKORO)
        for name in assets.keys() & pending.keys():
            verify_voice(stage / name, name)
            (stage / name).replace(models / name)
    print(f"Voice model files ready at {models}", flush=True)


if __name__ == "__main__":
    setup()
