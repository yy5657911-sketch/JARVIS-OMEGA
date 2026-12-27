"""Local SHA-256 inventory of the working voice assets, 2026-12-12."""
from hashlib import file_digest
from pathlib import Path


VOICE_FILES = {
    "base-decoder.int8.onnx": "f0b4d0314d591215f96fbfd78636fa524f51c5949688535b0ebd7f2b5b1f19a3",
    "base-encoder.int8.onnx": "38d196d447cf451f98193eb013ef1e0d23d83e6967031607497eb9eecbb0a06c",
    "base-tokens.txt": "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126",
    "en_GB-northern_english_male-medium.onnx": "41199d55776c142c151e018cf77bea80ca5f01b7b834f81cd781df5b751bf2fb",
    "en_GB-northern_english_male-medium.onnx.json": "0159d481609238e47e31114496d004b86d7b49d1f95a81adfb6e5ff758d99013",
    "en_GB-vctk-medium.onnx": "fc3d92d266b1a6c03af2a38215e0eee430ca7fb360f641d7c3dcb17c7670c0f3",
    "en_GB-vctk-medium.onnx.json": "8cc5a7678bf893c35cb6fde5d0812fb7e2b63e1eef54db250afd525277471f2d",
    "en_IN-spicor.onnx": "e19debae94b70ecc9d22603820373c4dc9bfceb4de8675e1138d2072fca11494",
    "en_IN-spicor.onnx.json": "108c16883ad72e74f8c1894dd75b045fc955d4c3b338e4a501737cf6c85ce99e",
    "en_US-john-medium.onnx": "789c6c875726e627ddee93d51d8727859abe9c091c3d141591f4b83c2072e988",
    "en_US-john-medium.onnx.json": "af60f177b6b550f3d7a302720c0fb89e7f94a82b5dca464775ef63b1c69ba09a",
    "gb_gold.json": "29e62f4b60261c88f7f3c2c7811ca3825978948090b72d2b27d565b729282f71",
    "gb_silver.json": "48131e2d92ccc41655f4543e87e0f938e71463eb5a54be7f0693bb712ebb6bce",
    "hi_IN-pratham-medium.onnx": "169964b0871667f6793416d4b35e97357a68ba1ad01df8580c28048989ee7693",
    "hi_IN-pratham-medium.onnx.json": "b68edd2cd7950dd436314013b7cd12e9699e5a3f6fe5af5af94294cf6aa7b9fd",
    "indic-tiny-english/config.json": "73cfcb310c4074b35a8315050d366fbc169ecefb85be3bcfae9901b09298e1f9",
    "indic-tiny-english/flow_decoder.onnx": "5b6a911751f8dfd8e01feb05ae281c4bfde7cb6df2e90ae7870b3685dc582d05",
    "indic-tiny-english/text_encoder.onnx": "e2e6f4cac08a0b4f8a39e4306df42066930b90fbce27a70453aaa68f91c74873",
    "indic-tiny-english/vocoder.onnx": "44d36238a761750447038895ab194e2378f6f4ba2c2d089a4766fa52810ef353",
    "kokoro-multi-lang-v1_0/lexicon-us-en.txt": "7daaab53a181be9885b853a8582bf1838186317e5dadacbcef9c426d6fa0da14",
    "kokoro-multi-lang-v1_0/model.onnx": "b40f62b166ac8164b0627ef48a0b358eda0985e272fb03ef5252e7206305da11",
    "kokoro-multi-lang-v1_0/tokens.txt": "6ebb6bb288f20f3ae8d004d3c2ca27697da27c037d75e81a60e2a6a663f95425",
    "kokoro-multi-lang-v1_0/voices.bin": "1c5a5b983d3d50d8586d437a51f3faa2da7919ce76a013c081e65671a3447c29"
}


GESTURE_FILES = {
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "pose_landmarker_lite.task": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
}


def _verify(path, name, inventory):
    if name not in inventory or path.is_symlink() or path.resolve() != path.absolute():
        raise ValueError("Unexpected asset or redirected path.")
    if path.stat().st_nlink != 1:
        raise ValueError("Linked model asset.")
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != inventory[name]:
            raise ValueError(f"Asset integrity check failed for {name}.")
    return path


def verify_voice(path: Path, name: str):
    return _verify(path, name, VOICE_FILES)


def verify_gesture(path: Path):
    return _verify(path, path.name, GESTURE_FILES)
