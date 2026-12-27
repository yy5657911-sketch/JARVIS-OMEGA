"""CPU inference for the upstream Whisper Base and Kokoro ONNX exports."""

from base64 import b64decode
import json
from pathlib import Path
import re

from .phonemes import EnglishPronunciation, british_sentences, hindi_pronunciation


def session(path: str, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def resample(samples, source: int, target: int):
    import numpy as np

    data = np.asarray(samples, dtype="float32")
    if source == target:
        return data
    indices = np.arange(round(len(data) * target / source)) * source / target
    return np.interp(indices, np.arange(len(data)), data).astype("float32")


def mel_filters(count: int):
    import numpy as np

    # Whisper's Slaney mel scale is linear below 1 kHz and logarithmic above.
    step = np.log(6.4) / 27
    mels = np.linspace(0, 15 + np.log(8) / step, count + 2)
    edges = np.where(mels < 15, mels * (200 / 3), 1000 * np.exp(step * (mels - 15)))
    width = np.diff(edges)
    offsets = np.fft.rfftfreq(400, 1 / 16000)[None, :] - edges[:, None]
    filters = np.minimum(offsets[:-2] / width[:-1, None], -offsets[2:] / width[1:, None])
    return (filters.clip(min=0) * (2 / (edges[2:] - edges[:-2]))[:, None]).astype("float32")


def log_mel(samples, rate: int, filters, window_seconds=30):
    import numpy as np

    data = resample(samples, rate, 16000)[:480000]
    target = min(480000, max(window_seconds * 16000, ((len(data) + 16000 + 319) // 320) * 320))
    data = np.pad(data, (0, target - len(data)))
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(data, 200, mode="reflect"), 400)
    window = np.hanning(401)[:-1].astype("float32")
    power = np.abs(np.fft.rfft(frames[::160][:target // 160] * window)) ** 2
    log = np.log10((filters @ power.T).clip(min=1e-10))
    return ((np.maximum(log, log.max() - 8) + 4) / 4)[None, ...].astype("float32")


def prompt_tokens(text: str, vocabulary: dict[int, bytes], limit: int) -> list[int]:
    """Encode a short fixed decoder prompt using longest matching byte tokens."""
    by_bytes = {value: index for index, value in vocabulary.items() if index < limit}
    remaining = text.encode()
    result = []
    while remaining:
        size = min(len(remaining), 32)
        while size and remaining[:size] not in by_bytes:
            size -= 1
        if not size:
            raise ValueError("Whisper vocabulary could not encode the language prompt.")
        result.append(by_bytes[remaining[:size]])
        remaining = remaining[size:]
    return result


class WhisperBase:
    def __init__(self, encoder: str, decoder: str, tokens: str):
        self.encoder = session(encoder, 3)
        self.decoder = session(decoder, 3)
        meta = self.encoder.get_modelmeta().custom_metadata_map
        self.encoder_input = self.encoder.get_inputs()[0].name
        self.decoder_inputs = [item.name for item in self.decoder.get_inputs()]
        self.cache_shape = tuple(map(int, (meta["n_text_layer"], 1, meta["n_text_ctx"],
                                          meta["n_text_state"])))
        self.start, self.end, self.transcribe_token, self.no_timestamps = map(
            lambda key: int(meta[key]), ("sot", "eot", "transcribe", "no_timestamps"))
        self.languages = dict(zip(meta["all_language_codes"].split(","),
                                  map(int, meta["all_language_tokens"].split(",")), strict=True))
        self.filters = mel_filters(int(meta["n_mels"]))
        self.window_seconds = 16
        self.vocabulary = {}
        for line in Path(tokens).read_text(encoding="utf-8").splitlines():
            if line.strip():
                value, index = line.split()
                self.vocabulary[int(index)] = b64decode(value)
        self.hindi_prompt = [int(meta["sot_prev"]), *prompt_tokens(
            " नमस्ते। यह बातचीत हिंदी में है।", self.vocabulary, self.end)]

    def transcribe(self, samples, rate: int, language: str, full_window=False) -> str:
        import numpy as np

        window = 30 if full_window or language == "hi" else self.window_seconds
        cross_key, cross_value = self.encoder.run(
            None, {self.encoder_input: log_mel(samples, rate, self.filters, window)})
        cache = [np.zeros(self.cache_shape, dtype="float32") for _ in range(2)]

        def decode(ids, previous, offset):
            inputs = (np.array([ids], dtype="int64"), *previous, cross_key, cross_value,
                      np.array([offset], dtype="int64"))
            return self.decoder.run(None, dict(zip(self.decoder_inputs, inputs, strict=True)))[:3]

        if not language:
            predicted, *_ = decode([self.start], cache, 0)
            language = max(("en", "hi"), key=lambda item: predicted[0, -1, self.languages[item]])
            if language == "hi" and window < 30:
                return self.transcribe(samples, rate, language, full_window=True)
        prefix = [self.start, self.languages[language], self.transcribe_token, self.no_timestamps]
        if language == "hi":
            prefix = self.hindi_prompt + prefix
        logits, key, value = decode(prefix, cache, 0)
        output = []
        for offset in range(len(prefix), min(len(prefix) + 128, self.cache_shape[2])):
            scores = logits[0, -1, :self.end + 1]
            token = int(np.argmax(scores))
            if token == self.end:
                break
            value_bytes = self.vocabulary.get(token, b"")
            output.append(value_bytes)
            logits, key, value = decode([token], (key, value), offset)
        text = b"".join(output).decode("utf-8", errors="replace").strip()
        if window < 30 and (not text or re.search(r"(.{12,})\1\1", text)):
            return self.transcribe(samples, rate, language, full_window=True)
        return text


class KokoroBritish:
    def __init__(self, model: str, voices: str, tokens: str, lexicon: str, british=None):
        import numpy as np

        self.model = session(model, 2)
        meta = self.model.get_modelmeta().custom_metadata_map
        frames, _, width = map(int, meta["style_dim"].split(","))
        self.styles = np.memmap(voices, dtype="<f4", mode="r",
                                shape=(int(meta["n_speakers"]), frames, width))
        self.rate = int(meta["sample_rate"])
        self.tokens = {}
        for line in Path(tokens).read_text(encoding="utf-8").splitlines():
            if line.strip():
                symbol, _, index = line.rpartition(" ")
                self.tokens[symbol or " "] = int(index)
        self.phonemizer = EnglishPronunciation(lexicon)
        self.british = british
        self.input_names = [item.name for item in self.model.get_inputs()]

    def generate(self, text: str, speaker: int, natural: bool = False,
                 british_accent: bool = True, phonemes: str | None = None):
        import numpy as np
        clips = []
        british = self.british if natural and british_accent else None
        sentences = british_sentences(text) if natural else re.split(r"(?<=[.!?])\s+", text)
        inputs = [phonemes] if phonemes is not None else [
            british.render(sentence) if british else
            self.phonemizer.render(sentence, british=british_accent) for sentence in sentences
        ]
        for symbols in inputs:
            tokens = [self.tokens[symbol] for symbol in symbols if symbol in self.tokens]
            size = min(350, self.styles.shape[1] - 1)
            for offset in range(0, len(tokens), size):
                part = tokens[offset:offset + size]
                arguments = (np.array([[0, *part, 0]], dtype="int64"),
                             self.styles[speaker, len(part)][None, :],
                             np.array([1.0 if natural else 1.03], dtype="float32"))
                audio = self.model.run(None, dict(zip(self.input_names, arguments, strict=True)))[0]
                clips.append(audio.reshape(-1))
        if not clips:
            raise ValueError("Kokoro found no pronounceable phonemes.")
        return np.concatenate(clips), self.rate


class PiperOnnx:
    def __init__(self, model: str, config: str):
        self.model = session(model, 2)
        settings = json.loads(Path(config).read_text(encoding="utf-8"))
        self.id_map = settings["phoneme_id_map"]
        self.rate = settings["audio"]["sample_rate"]
        self.scales = [settings["inference"][name] for name in ("noise_scale", "length_scale", "noise_w")]
        self.speakers = settings.get("speaker_id_map", {})
        self.needs_speaker = any(item.name == "sid" for item in self.model.get_inputs())
        self.clusters = sorted(("".join(item) for item in settings.get("vowel_clusters", [])),
                               key=len, reverse=True)

    def generate(self, text: str, language: str, lexicon):
        import numpy as np

        phones = (hindi_pronunciation(text) if language == "hi"
                  else lexicon.render(text).translate(str.maketrans(
                      {"A": "eɪ", "I": "aɪ", "O": "oʊ", "Q": "aʊ", "W": "ɔɪ", "ᵻ": "ɪ"})))
        return self.generate_phones(phones)

    def generate_phones(self, phones: str, speaker: str | None = None, british: bool = False):
        import numpy as np

        ids = list(self.id_map["^"])
        start = len(ids)
        if british:
            ids.extend(self.id_map["_"])
            start = len(ids)
        index = 0
        while index < len(phones):
            phone = phones[index]
            if british:
                phone = next((item for item in self.clusters if phones.startswith(item, index)), phone)
            index += len(phone)
            if phone in self.id_map:
                ids.extend(self.id_map[phone] + self.id_map["_"])
        if len(ids) == start:
            raise ValueError("Piper found no pronounceable phonemes.")
        ids.extend(self.id_map["$"])
        inputs = {
            "input": np.array([ids], dtype="int64"),
            "input_lengths": np.array([len(ids)], dtype="int64"),
            "scales": np.array(self.scales if not british else
                               [self.scales[0], 1.05 * self.scales[1], self.scales[2]],
                               dtype="float32"),
        }
        if self.needs_speaker:
            inputs["sid"] = np.array([self.speakers[speaker] if speaker else 0], dtype="int64")
        audio = self.model.run(None, inputs)[0]
        return audio.reshape(-1), self.rate
