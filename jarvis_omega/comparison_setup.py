"""Fetch optional comparison data using the existing voice environment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from tempfile import TemporaryDirectory
from pathlib import Path

from .voice_setup import PIPER, download, voice_directory
from .asset_integrity import verify_voice


LEXICONS = "https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data"
INDIC_SOURCE = "https://huggingface.co/sulabhkatiyar/indic-tiny-tts-english/resolve/c2b1dd7607a2198483a7373a4d861e6663cc1c7c"
INDIC_GRAPHS = {
    "text_encoder.onnx": "e2e6f4cac08a0b4f8a39e4306df42066930b90fbce27a70453aaa68f91c74873",
    "flow_decoder.onnx": "5b6a911751f8dfd8e01feb05ae281c4bfde7cb6df2e90ae7870b3685dc582d05",
    "vocoder.onnx": "44d36238a761750447038895ab194e2378f6f4ba2c2d089a4766fa52810ef353",
}
PIPER_BRITISH = {
    "piper-northern": ("main", "northern_english_male", None),
    "piper-surrey": ("42301ec", "vctk", "p226"),
}


def model_name(voice: str) -> str:
    return f"en_GB-{PIPER_BRITISH[voice][1]}-medium"


def setup_indian() -> None:
    models = voice_directory() / "models" / "indic-tiny-english"
    if models.resolve() != models:
        raise ValueError("Indian English models path resolves elsewhere.")
    models.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=models, prefix="indic-download-") as temporary:
        for name, checksum in {"config.json": None, **INDIC_GRAPHS}.items():
            target = models / name
            candidate = target if target.is_file() else Path(temporary) / name
            if candidate != target:
                prefix = "onnx/" if checksum else ""
                download(f"{INDIC_SOURCE}/{prefix}{name}", candidate)
            verify_voice(candidate, "indic-tiny-english/" + name)
            if checksum:
                with candidate.open("rb") as asset:
                    if file_digest(asset, "sha256").hexdigest() != checksum:
                        raise ValueError(f"Hash mismatch for {name}.")
            if candidate != target:
                candidate.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--indian", action="store_true")
    if parser.parse_args().indian:
        setup_indian()
        return
    root = voice_directory()
    models = root / "models"
    if models.resolve() != models:
        raise ValueError("Comparison models path resolves elsewhere.")
    models.mkdir(parents=True, exist_ok=True)
    assets = {name: f"{LEXICONS}/{name}" for name in ("gb_gold.json", "gb_silver.json")}
    for voice, (revision, model, _) in PIPER_BRITISH.items():
        source = f"{PIPER}/{revision}/en/en_GB/{model}/medium"
        for suffix in (".onnx", ".onnx.json"):
            name = model_name(voice) + suffix
            assets[name] = f"{source}/{name}"
    pending = {name: url for name, url in assets.items() if not (models / name).is_file()}
    with TemporaryDirectory(dir=root, prefix="british-download-") as temporary:
        stage = Path(temporary)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda item: download(item[1], stage / item[0]), pending.items()))
        for name in pending:
            verify_voice(stage / name, name)
            (stage / name).replace(models / name)


if __name__ == "__main__":
    main()
