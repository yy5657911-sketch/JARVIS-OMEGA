"""CPU runner for the Indic Tiny TTS English ONNX release and its male speaker."""

import json
import re
from pathlib import Path

from .phonemes import number_words
from .speech_onnx import session


class IndicEnglish:
    def __init__(self, folder: Path):
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.rate = int(self.config["sample_rate"])
        self.symbols = {symbol[2:]: index for index, symbol in
                        enumerate(self.config["vocab"]["symbols"]) if symbol.startswith("c:")}
        self.encoder, self.decoder, self.vocoder = (
            session(str(folder / f"{name}.onnx"), 2)
            for name in ("text_encoder", "flow_decoder", "vocoder")
        )

    def generate(self, text):
        import numpy as np

        text = re.sub(r"[0-9]+", lambda match: number_words(match[0]), text)
        text = re.sub(r"\b(?:SIR|JARVIS|OMEGA)\b", lambda match: match[0].capitalize(), text)
        symbols = [self.symbols[character] for character in text if character in self.symbols]
        if not symbols:
            raise ValueError("The Indian English voice needs Latin-script text.")
        tokens = np.zeros((1, len(symbols) * 2 + 1), dtype="int64")
        tokens[0, 1::2] = symbols
        config = self.config
        synth = config["synthesis"]
        voice = config["voices"]["male"]
        ids = config["ids"]
        melody, durations, condition = self.encoder.run(None, {
            "tokens": tokens, "token_lengths": np.array([tokens.shape[1]], dtype="int64"),
            "language": np.array([ids["language"]], dtype="int64"),
            "speaker": np.array([ids["speakers"][voice]], dtype="int64"),
            "style": np.array([ids["styles"][synth["style"]]], dtype="int64"),
        })
        boundaries = np.cumsum(np.ceil(np.exp(durations.ravel())) * synth["length_scale"][voice])
        length = max(1, int(boundaries[-1]))
        frames = np.arange(length + length % 2)
        mask = (frames < length)[None, None, :].astype("float32")
        indices = np.searchsorted(boundaries, frames, side="right").clip(0, melody.shape[-1] - 1)
        expanded = melody[:, :, indices] * mask
        noise = np.random.default_rng(17).standard_normal(expanded.shape, dtype=np.float32)
        state = noise * np.float32(synth["temperature"])
        steps = int(synth["n_timesteps"])
        for index in range(steps):
            velocity, = self.decoder.run(None, {
                "x": state, "mask": mask, "mu": expanded, "cond": condition,
                "t": np.array([index / steps], dtype="float32"),
            })
            state += velocity / np.float32(steps)
        mean, deviation = map(np.float32, config["mel_stats"])
        real, imag = self.vocoder.run(None, {"mel": state[:, :, :length] * deviation + mean})
        head = config["vocoder"]["head"]
        size, hop = head["n_fft"], head["hop_length"]
        window = np.hanning(size + 1)[:-1]
        spectra = np.fft.irfft(real[0] + 1j * imag[0], n=size, axis=0).T
        total = size + hop * (len(spectra) - 1)
        wave, envelope = np.zeros(total), np.zeros(total)
        for index, frame in enumerate(spectra):
            frame_slice = slice(index * hop, index * hop + size)
            wave[frame_slice] += window * frame
            envelope[frame_slice] += window ** 2
        pad = size // 2
        audio = wave[pad:-pad] / envelope[pad:-pad]
        peak = float(np.max(np.abs(audio)))
        return (audio * min(1, 0.96 / max(peak, 1e-8))).astype("float32"), self.rate
