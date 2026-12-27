"""Offline voice shaping. NumPy is loaded only when audio is processed."""

from dataclasses import dataclass


@dataclass(frozen=True)
class VoiceTone:
    base: str
    pitch: float
    bass: float
    speed: float
    robot: float
    compression: float


PRESETS = {
    # Pitch in semitones, bass in dB, speed as a ratio, robot mix from 0 to 1.
    "Cinematic JARVIS": VoiceTone("bm_lewis", -1.5, 3.5, 0.96, 0.18, 0.28),
    "Dark JARVIS": VoiceTone("bm_lewis", -3.0, 6.0, 0.92, 0.34, 0.42),
    "Classic JARVIS": VoiceTone("bm_george", 0.0, 0.0, 0.98, 0.0, 0.12),
}
DEFAULT_PRESET = "Cinematic JARVIS"


def _resize(wave, length):
    import numpy as np

    if length == len(wave):
        return wave
    positions = np.linspace(0, len(wave) - 1, length)
    return np.interp(positions, np.arange(len(wave)), wave).astype("float32")


def _stretch(wave, target, rate):
    """Time-scale by crossfading aligned grains rather than changing pitch."""
    import numpy as np

    if len(wave) == target:
        return wave
    grain = max(8, round(rate * 0.032))
    overlap = grain // 2
    hop = grain - overlap
    radius = max(1, round(rate * 0.006))
    ratio = len(wave) / target
    if min(len(wave), target) < 2 * grain:
        return _resize(wave, target)

    padded = np.pad(wave, (0, grain + radius))
    output = np.empty(target + grain, dtype="float32")
    output[:grain] = padded[:grain]
    fade = np.linspace(0, 1, overlap, dtype="float32")
    for start in range(hop, target, hop):
        ideal = round(start * ratio)
        lo, hi = max(0, ideal - radius), min(len(wave), ideal + radius)
        tail = output[start:start + overlap]
        if np.dot(tail, tail) > 1e-7:
            # Search in steps of two samples to keep the correlation cost small.
            candidates = np.lib.stride_tricks.sliding_window_view(
                padded[lo:hi + overlap], overlap)[::2]
            energy = np.einsum("ij,ij->i", candidates, candidates)
            score = np.einsum("ij,j->i", candidates, tail) / np.sqrt(energy + 1e-8)
            offset = lo + 2 * int(np.argmax(score))
        else:
            offset = ideal
        part = padded[offset:offset + grain]
        output[start:start + overlap] = tail * (1 - fade) + part[:overlap] * fade
        output[start + overlap:start + grain] = part[overlap:]
    return output[:target]


def shape_voice(samples, rate: int, tone: VoiceTone):
    import numpy as np

    wave = np.asarray(samples, dtype="float32").reshape(-1)
    if not wave.size:
        return wave
    pitch = 2 ** (tone.pitch / 12)
    shifted_length = max(1, round(len(wave) / pitch))
    duration_length = max(1, round(len(wave) / tone.speed))
    wave = _stretch(_resize(wave, shifted_length), duration_length, rate)

    if tone.bass or tone.robot:
        pad = max(1, rate // 40)
        spectrum = np.fft.rfft(np.pad(wave, pad))
        frequency = np.fft.rfftfreq(len(wave) + 2 * pad, 1 / rate)
        if tone.bass:
            lift = 10 ** (tone.bass / 20) - 1
            shelf = 1 + lift / (1 + (frequency / 190) ** 4)
            wave = np.fft.irfft(spectrum * shelf, n=len(wave) + 2 * pad)[pad:-pad]
        if tone.robot:
            band = frequency / (frequency + 290) / (1 + (frequency / 2900) ** 4)
            resonance = np.fft.irfft(spectrum * band, n=len(wave) + 2 * pad)[pad:-pad]
            delay = min(len(wave), max(1, round(rate * 0.009)))
            reflection = np.pad(resonance, (delay, 0))[:len(wave)]
            phase = np.arange(len(wave)) * (2 * np.pi * 47 / rate)
            wave = wave + tone.robot * (0.46 * reflection + 0.18 * np.sin(phase) * resonance)

    if tone.compression:
        # Smooth a short-block RMS envelope so gain changes do not follow individual syllable cycles.
        block = max(1, rate // 100)
        blocks = np.pad(wave, (0, -len(wave) % block)).reshape(-1, block)
        levels = np.sqrt(np.mean(blocks ** 2, axis=1))
        envelope = 0.0
        gain = []
        for level in levels:
            weight = 0.5 if level > envelope else 0.12
            envelope += weight * (level - envelope)
            gain.append(max(1, envelope / 0.15) ** -tone.compression)
        wave = wave * np.interp(np.arange(len(wave)), np.arange(len(gain)) * block, gain)

    peak = float(np.max(np.abs(wave)))
    return (wave * min(1, 0.96 / max(peak, 1e-8))).astype("float32")
