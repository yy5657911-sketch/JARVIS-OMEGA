"""Listen to the same passage from three dry, local British voices."""

import argparse
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter
import tkinter as tk
from tkinter import ttk
import wave

from .voice import AudioIO, Clip, Language, VOICE_SAMPLE, VoiceEngines
from .voice_check import write_wave
from .voice_profiles import HINDI_TRIAL, HINGLISH_TRIAL, PROFILES, preferred_voice, remember_voice
from .voice_setup import voice_directory
from .speech_onnx import resample


VOICES = PROFILES
PASSAGE = (VOICE_SAMPLE + " I've checked the lights, locked the doors, and saved your notes. "
           "Would you like a brief update, or shall I leave you to it?")


def sample_folder() -> Path:
    samples = voice_directory() / "samples" / "accent-comparison"
    if samples.resolve() != samples:
        raise ValueError("The comparison sample folder resolves to another location.")
    return samples


def render_samples(voices=VOICES):
    import numpy as np

    directory = sample_folder()
    directory.mkdir(parents=True, exist_ok=True)
    engine = VoiceEngines(voice_directory() / "models")
    def make_clip(passage, key):
        clips = list(engine.profile_clips(passage, key))
        if not clips:
            raise ValueError(f"{key} returned no speech.")
        rate = clips[0].rate
        return Clip(np.concatenate([resample(clip.samples, clip.rate, rate) for clip in clips]), rate)

    for key in voices:
        started = perf_counter()
        clip = make_clip(PASSAGE, key)
        words = engine.transcribe(clip, Language.ENGLISH)
        if key == "multilingual":
            extras = []
            for label, passage, language in (
                ("Hindi", HINDI_TRIAL, Language.HINDI),
                ("Hinglish", HINGLISH_TRIAL, Language.HINGLISH),
            ):
                extra = make_clip(passage, key)
                print(f"{label} recognition: {engine.transcribe(extra, language)}", flush=True)
                extras.extend((np.zeros(round(clip.rate * 0.45), dtype="float32"),
                               resample(extra.samples, extra.rate, clip.rate)))
            clip = Clip(np.concatenate([clip.samples, *extras]), clip.rate)
        elapsed = perf_counter() - started
        signal = np.asarray(clip.samples)
        if not len(signal) or not np.isfinite(signal).all():
            raise ValueError(f"{key} returned no usable signal.")
        peak = float(np.max(np.abs(signal)))
        signal = signal * min(1, 0.96 / max(peak, 1e-8))
        clip = Clip(signal, clip.rate)
        write_wave(directory / f"{key}.wav", clip)
        print(f"{key} | {clip.rate} Hz | {len(signal)/clip.rate:.2f} s | "
              f"{elapsed:.2f} s render and check | peak {np.max(np.abs(signal)):.3f} | {words}", flush=True)


class VoiceComparison:
    def __init__(self, root):
        self.root = root
        self.stop = Event()
        self.busy = False
        self.results = Queue()
        self.choice = tk.StringVar(value=preferred_voice(voice_directory() / "preferred-voice.txt"))
        self.status = tk.StringVar(value="Choose a voice and play the same passage.")
        root.title("JARVIS OMEGA | Accent Comparison")
        root.geometry("780x460")
        root.minsize(640, 410)
        frame = ttk.Frame(root, padding=20)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Voice comparison", font=("Segoe UI", 17)).pack(anchor="w")
        ttk.Label(frame, text=PASSAGE, wraplength=610, justify="left").pack(anchor="w", pady=(8, 14))
        self.buttons = []
        for key, (name, details) in VOICES.items():
            row = ttk.Frame(frame)
            row.pack(fill="x", pady=5)
            ttk.Radiobutton(row, text=name, variable=self.choice, value=key, width=20).pack(side="left")
            ttk.Label(row, text=details).pack(side="left", fill="x", expand=True)
            button = ttk.Button(row, text="Play Sample", command=lambda voice=key: self.play(voice))
            button.pack(side="right")
            self.buttons.append(button)
        controls = ttk.Frame(frame)
        controls.pack(fill="x", pady=(12, 6))
        ttk.Button(controls, text="Stop", command=self.stop.set).pack(side="left")
        ttk.Button(controls, text="Use selected voice", command=self.use_voice).pack(side="right")
        ttk.Label(frame, textvariable=self.status, wraplength=610).pack(anchor="w")
        root.bind("<Escape>", lambda _: self.stop.set())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(40, self.poll)

    def play(self, key):
        if self.busy:
            return
        self.busy = True
        self.stop.clear()
        self.choice.set(key)
        for button in self.buttons:
            button.state(["disabled"])
        self.status.set(f"Playing {VOICES[key][0]}…")
        Thread(target=self.play_worker, args=(key,), daemon=True).start()

    def play_worker(self, key):
        try:
            import numpy as np

            path = sample_folder() / f"{key}.wav"
            if path.resolve() != path or path.stat().st_nlink != 1:
                raise ValueError("Invalid comparison sample path.")
            with wave.open(str(path), "rb") as source:
                samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
                clip = Clip(samples.astype("float32") / 32768, source.getframerate())
            AudioIO().play(clip, self.stop)
            self.results.put("Stopped." if self.stop.is_set() else "Sample finished.")
        except Exception as error:
            self.results.put(str(error))

    def poll(self):
        try:
            result = self.results.get_nowait()
        except Empty:
            pass
        else:
            self.busy = False
            self.status.set(result)
            for button in self.buttons:
                button.state(["!disabled"])
        self.root.after(40, self.poll)

    def use_voice(self):
        self.stop.set()
        try:
            choice = self.choice.get()
            remember_voice(voice_directory() / "preferred-voice.txt", choice)
            subprocess.Popen([sys.executable, "-E", "-s", "-B", "-m", "jarvis_omega.voice_app",
                              "--natural-voice", choice],
                             cwd=Path(__file__).resolve().parents[1])
            self.status.set(f"Saved {VOICES[choice][0]} and opened JARVIS with effects off.")
        except OSError as error:
            self.status.set(str(error))

    def close(self):
        self.stop.set()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.render:
        render_samples()
    else:
        root = tk.Tk()
        VoiceComparison(root)
        root.mainloop()


if __name__ == "__main__":
    main()
