"""Windows desktop push-to-talk and text interface for JARVIS OMEGA."""

from queue import Empty, Queue
import argparse
import re
from threading import Event, Thread
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

from .core import Assistant, DEFAULT_PERSONALITY
from .desktop import Desktop
from .guardian import Guardian, Origin, Denied, secret_like
from .gesture_control import GestureProcess, gesture_command
from .comparison_setup import PIPER_BRITISH
from .providers import Mode, ProviderError, create_provider
from .storage import History, configure_logging
from .voice import AudioIO, Language, VOICE_IDS, VOICE_SAMPLE, VoiceEngines, VoiceError, apply_tone, wake_command
from .voice_setup import voice_directory
from .voice_tone import DEFAULT_PRESET, PRESETS, VoiceTone
from .voice_profiles import PROFILES, preferred_voice
from .windows_native import single_instance


def safe_error(error):
    if isinstance(error, (Denied, VoiceError, ProviderError)) and not secret_like(str(error)):
        return str(error)
    return f"Local request stopped ({type(error).__name__}). Check the selected models or devices."


class VoiceApp:
    def __init__(self, root, models, natural_voice=None, gesture_preview_only=False):
        self.root = root
        self.events = Queue()
        self.jobs = Queue()
        self.audio = AudioIO()
        self.engines = VoiceEngines(models)
        self.provider = create_provider()
        self.guardian = Guardian()
        self.desktop = Desktop(guardian=self.guardian)
        self.gesture = GestureProcess(guardian=self.guardian)
        self.job_ticket = 0
        self.dialog_cancel = None
        self.privacy = tk.BooleanVar()
        self.closing = Event()
        self.job = None
        self.pending = None
        self.notice = None
        self.release = Event()
        self.cancel_capture = Event()
        self.stop_audio = Event()
        self.muted = tk.BooleanVar()
        self.wake = tk.BooleanVar()
        self.text_only = tk.BooleanVar()
        self.language = tk.StringVar(value=Language.AUTO.value)
        self.mode = tk.StringVar(value=Mode.FAST.value)
        self.preset = tk.StringVar(value=DEFAULT_PRESET)
        self.voice = tk.StringVar()
        self.pitch = tk.DoubleVar()
        self.bass = tk.DoubleVar()
        self.speed = tk.DoubleVar()
        self.robot = tk.DoubleVar()
        self.select_preset(DEFAULT_PRESET)
        comparison = [key for key in PIPER_BRITISH if (models / (
            f"en_GB-{PIPER_BRITISH[key][1]}-medium.onnx")).is_file()]
        if natural_voice:
            self.preset.set("Natural")
            self.voice.set(natural_voice)
            self.pitch.set(0)
            self.bass.set(0)
            self.speed.set(1)
            self.robot.set(0)
        self.status = tk.StringVar(value="Ready. Microphone is closed.")

        root.title("JARVIS OMEGA | Guardian")
        root.geometry("880x670")
        root.minsize(760, 590)
        frame = ttk.Frame(root, padding=12)
        frame.pack(fill="both", expand=True)
        settings = ttk.Frame(frame)
        settings.pack(fill="x")
        for label, value, options, width in (
            ("Language", self.language, [item.value for item in Language], 10),
            ("Mode", self.mode, [item.value for item in Mode], 7),
            ("Base voice", self.voice, [*PROFILES, *VOICE_IDS, *comparison], 16),
        ):
            ttk.Label(settings, text=label).pack(side="left", padx=(0, 5))
            ttk.Combobox(settings, textvariable=value, values=options, state="readonly",
                         width=width).pack(side="left", padx=(0, 12))
        presets = ttk.LabelFrame(frame, text="Voice presets", padding=(8, 4))
        presets.pack(fill="x", pady=(8, 0))
        for column, name in enumerate(PRESETS):
            presets.columnconfigure(column, weight=1, uniform="presets")
            item = ttk.Frame(presets)
            item.grid(row=0, column=column, sticky="ew", padx=4)
            ttk.Radiobutton(item, text=name, variable=self.preset, value=name,
                            command=lambda preset=name: self.select_preset(preset)).pack(anchor="w")
            ttk.Button(item, text="Play Sample", command=lambda preset=name: self.preview(preset)
                       ).pack(anchor="w", padx=18)
        adjustment = ttk.Frame(presets)
        adjustment.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        for column, (label, variable, low, high, step) in enumerate((
            ("Pitch (semitones)", self.pitch, -6, 3, 0.5),
            ("Bass (dB)", self.bass, -3, 9, 0.5),
            ("Speed (×)", self.speed, 0.8, 1.2, 0.01),
            ("Robotic effect (%)", self.robot, 0, 60, 1),
        )):
            adjustment.columnconfigure(column, weight=1, uniform="adjustment")
            tk.Scale(adjustment, label=label, variable=variable, from_=low, to=high,
                     resolution=step, orient="horizontal", highlightthickness=0
                     ).grid(row=0, column=column, sticky="ew", padx=4)

        self.transcript = scrolledtext.ScrolledText(frame, wrap="word", height=14, state="disabled",
                                                  font=("Nirmala UI", 11))
        self.transcript.pack(fill="both", expand=True, pady=10)
        self.show("JARVIS", "At your service, Sir.")
        entry_row = ttk.Frame(frame)
        entry_row.pack(fill="x")
        self.entry = ttk.Entry(entry_row, font=("Nirmala UI", 11))
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", lambda _: self.send())
        ttk.Button(entry_row, text="Send", command=self.send).pack(side="left", padx=(8, 0))

        controls = ttk.Frame(frame)
        controls.pack(fill="x", pady=(10, 6))
        hold = ttk.Button(controls, text="Hold to talk")
        hold.pack(side="left")
        hold.bind("<ButtonPress-1>", lambda _: self.record())
        hold.bind("<ButtonRelease-1>", lambda _: self.release.set())
        hold.bind("<FocusOut>", lambda _: self.release.set())
        ttk.Checkbutton(controls, text="Mute mic", variable=self.muted,
                        command=self.audio_settings).pack(side="left", padx=8)
        ttk.Button(controls, text="Stop voice", command=self.stop_audio.set).pack(side="left")
        ttk.Checkbutton(controls, text="Text only", variable=self.text_only,
                        command=self.audio_settings).pack(side="left", padx=8)
        ttk.Checkbutton(controls, text='“Hey JARVIS” + follow-ups', variable=self.wake,
                        command=self.audio_settings).pack(side="left")
        gesture_controls = ttk.Frame(frame)
        gesture_controls.pack(fill="x", pady=(0, 6))
        ttk.Label(gesture_controls, text="Live gestures disabled").pack(side="left")
        ttk.Checkbutton(gesture_controls, text="Privacy", variable=self.privacy,
                        command=self.change_privacy).pack(side="left", padx=10)
        self.unlock_button = ttk.Button(gesture_controls, text="Unlock", command=self.unlock, state="disabled")
        self.unlock_button.pack(side="right")
        ttk.Button(gesture_controls, text="Lockdown", command=self.lockdown).pack(side="right", padx=6)
        root.bind("<Control-Shift-L>", self.lockdown)
        ttk.Label(frame, textvariable=self.status, wraplength=680).pack(anchor="w")
        root.bind("<Escape>", lambda _: self.stop_audio.set())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.entry.focus_set()
        self.warm_voice = self.voice.get()
        self.status.set("Warming local models…")
        Thread(target=self.worker, daemon=True).start()
        root.after(35, self.poll)

    def show(self, sender, text):
        self.transcript.configure(state="normal")
        self.transcript.insert("end", f"{sender}: {text}\n\n")
        self.transcript.configure(state="disabled")
        self.transcript.see("end")

    def gesture_notice(self, command):
        if command == "stop":
            self.show("JARVIS", self.gesture.handle(command))
            return

        def launch(_):
            result = self.gesture.handle(command, self.confirm_desktop, origin=Origin.BUTTON,
                                         epoch=self.job_ticket)
            self.events.put(("reply", result))
        self.after_wake(lambda: self.submit("gesture", launch))

    def confirm_button(self, description):
        return messagebox.askyesno("Guardian approval", description, parent=self.root, default=messagebox.NO)

    def stop_private_io(self):
        self.stop_audio.set()
        self.cancel_capture.set()
        self.release.set()
        self.pending = self.notice = None
        self.muted.set(True)
        self.text_only.set(True)
        self.wake.set(False)
        if self.dialog_cancel:
            self.dialog_cancel()
        self.entry.delete(0, "end")
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.configure(state="disabled")

    def lockdown(self, *_):
        self.stop_private_io()
        try:
            self.guardian.lockdown()
        except Denied as error:
            self.show("Guardian", str(error))
        self.unlock_button.configure(state="normal")
        self.status.set(self.guardian.status())
        self.show("Guardian", "Lockdown active. Use Unlock locally to resume.")

    def unlock(self):
        if self.job:
            self.status.set("Locked. Waiting for the cancelled task to finish.")
            return
        if self.guardian.locked and self.confirm_button("Unlock this session? Sensors will remain off."):
            self.guardian.unlock(operator_confirmed=True)
            self.unlock_button.configure(state="disabled")
            self.status.set(self.guardian.status())

    def change_privacy(self):
        enabled = self.privacy.get()
        if self.guardian.locked or (not enabled and not self.confirm_button("Leave privacy mode?")):
            self.privacy.set(self.guardian.private)
            return
        self.stop_private_io()
        try:
            self.guardian.privacy(enabled, operator_confirmed=True)
            self.status.set(self.guardian.status())
        except Denied as error:
            self.status.set(str(error))

    def show_approval(self, value):
        description, answer, resolved, epoch = value
        if self.closing.is_set() or self.guardian.locked or epoch != self.guardian.epoch or resolved.is_set():
            resolved.set()
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Guardian approval")
        dialog.transient(self.root)
        ttk.Label(dialog, text=description, wraplength=470, padding=16).pack()

        def finish(approved=False):
            if not resolved.is_set():
                answer.append(approved is True and epoch == self.guardian.epoch)
                resolved.set()
            self.dialog_cancel = None
            dialog.destroy()

        self.dialog_cancel = finish
        dialog.protocol("WM_DELETE_WINDOW", finish)
        dialog.bind("<Escape>", lambda _: finish())
        dialog.bind("<Control-Shift-L>", self.lockdown)
        ttk.Button(dialog, text="Cancel", command=finish).pack(side="left", padx=10, pady=8)
        ttk.Button(dialog, text="Approve once", command=lambda: finish(True)).pack(side="right", padx=10)
        dialog.after(120000, finish)

    def worker(self):
        # SQLite stays on this thread. Conversation and audio remain in memory.
        history = History()
        try:
            try:
                self.provider.warm()
                self.engines.recognizer_engine()
                if self.warm_voice in PROFILES:
                    next(self.engines.profile_clips("Ready.", self.warm_voice))
                else:
                    self.engines.kokoro_engine()
                self.events.put(("status", "Ready. Microphone is closed."))
            except Exception:
                self.events.put(("status", "Models will load when needed. Check that Ollama is open."))
            while (job := self.jobs.get()) is not None:
                try:
                    ticket, task = job
                    self.guardian.check("chat", epoch=ticket)
                    task(history)
                except Exception as error:
                    self.events.put(("error", safe_error(error)))
                finally:
                    self.events.put(("done", ""))
        finally:
            history.close()

    def submit(self, kind, task):
        if self.guardian.locked:
            self.status.set(self.guardian.status())
            return False
        if self.job:
            self.status.set("Please wait for the current turn.")
            return False
        self.job = kind
        self.stop_audio.clear()
        self.job_ticket = self.guardian.epoch
        self.jobs.put((self.job_ticket, task))
        return True

    def options(self):
        return Language(self.language.get()), Mode(self.mode.get()), self.tone(), not self.text_only.get() and not self.guardian.private

    def select_preset(self, name):
        tone = PRESETS[name]
        self.preset.set(name)
        self.voice.set(tone.base)
        self.pitch.set(tone.pitch)
        self.bass.set(tone.bass)
        self.speed.set(tone.speed)
        self.robot.set(round(tone.robot * 100))

    def tone(self):
        preset = PRESETS.get(self.preset.get())
        if self.voice.get() in PROFILES:
            preset = None
        return VoiceTone(self.voice.get(), self.pitch.get(), self.bass.get(), self.speed.get(),
                         self.robot.get() / 100, preset.compression if preset else 0)

    def answer(self, history, text, settings, origin=Origin.SPOKEN):
        language, mode, tone, spoken = settings
        ticket = self.job_ticket
        self.guardian.check("chat", epoch=ticket)
        if text.lower().strip(" .!?") in {"emergency lockdown", "guardian lockdown", "/lockdown"}:
            self.events.put(("lock", None))
            return
        if secret_like(text):
            raise Denied("Guardian blocked possible credentials.")
        self.events.put(("user", text))
        command = gesture_command(text)
        route = self.gesture.handle if command else self.desktop.handle
        result = route(command or text, self.confirm_desktop, origin=origin, epoch=ticket)
        self.guardian.check("chat", epoch=ticket)
        if result is not None:
            self.events.put(("reply", result))
            if spoken and not self.stop_audio.is_set():
                self.guardian.check("playback", epoch=ticket)
                spoken_result = result.partition("Sir. ")[0] + "Sir." if result.startswith(
                    "Screenshot saved, Sir. ") else result
                self.engines.speak(spoken_result, tone.base, self.audio, self.stop_audio,
                                   lambda message: self.events.put(("status", message)), tone=tone)
                if not self.stop_audio.is_set():
                    self.events.put(("followup", ""))
            return
        self.events.put(("status", "Thinking. Microphone is closed."))
        personality = (
            DEFAULT_PERSONALITY + " " + language.reply_instruction
            + (" Keep spoken replies short and use plain sentences." if spoken else "")
        )
        sentences = Queue()
        displayed = []

        def enqueue(sentence):
            self.events.put(("sentence", ("JARVIS: " if not displayed else " ") + sentence))
            displayed.append(sentence)
            if spoken and not self.stop_audio.is_set():
                sentences.put(sentence)

        def speak():
            try:
                while (sentence := sentences.get()) is not None and not self.stop_audio.is_set():
                    self.guardian.check("playback", epoch=ticket)
                    self.events.put(("status", "Speaking. Microphone is closed."))
                    if tone.base in PROFILES:
                        for clip in self.engines.profile_clips(sentence, tone.base):
                            if self.stop_audio.is_set():
                                break
                            self.audio.play(apply_tone(clip, tone), self.stop_audio, settle=False)
                    else:
                        self.engines.speak(sentence, tone.base, self.audio, self.stop_audio,
                                           lambda msg: self.events.put(("status", msg)), tone=tone)
            except Exception as error:
                self.events.put(("error", safe_error(error)))
                self.stop_audio.set()
            finally:
                Event().wait(0.20)

        player = Thread(target=speak, daemon=True) if spoken else None
        if player:
            player.start()
        try:
            reply = Assistant(self.provider, history, personality, guardian=self.guardian).converse(
                text, mode, on_sentence=enqueue, epoch=ticket)
            if not displayed:
                enqueue(reply.text)
        finally:
            if displayed:
                self.events.put(("sentence", "\n\n"))
            if player:
                sentences.put(None)
                player.join()
        if spoken and not self.stop_audio.is_set():
            self.events.put(("followup", ""))

    def confirm_desktop(self, description):
        resolved = Event()
        answer = []
        self.events.put(("confirm", (description, answer, resolved, self.job_ticket)))
        if not resolved.wait(120):
            resolved.set()
            return False
        return not self.closing.is_set() and answer == [True]

    def after_wake(self, action):
        if self.job == "wake":
            self.pending = action
            self.cancel_capture.set()
            return True
        return action()

    def send(self):
        text = self.entry.get().strip()
        if not text:
            return
        if text.lower() in {"/lockdown", "guardian lockdown", "emergency lockdown"}:
            self.lockdown()
            return
        if text.lower() == "/guardian":
            self.entry.delete(0, "end")
            self.show("Guardian", self.guardian.status())
            return
        if text.lower() == "/unlock":
            self.entry.delete(0, "end")
            self.unlock()
            return
        if text.lower() in {"/privacy", "/privacy on", "/privacy off"}:
            self.entry.delete(0, "end")
            enabled = text.lower() != "/privacy off"
            if enabled != self.guardian.private:
                self.privacy.set(enabled)
                self.change_privacy()
            else:
                self.status.set(self.guardian.status())
            return
        settings = self.options()
        if self.after_wake(lambda: self.submit("conversation",
                                             lambda history: self.answer(history, text, settings, Origin.TYPED))):
            self.entry.delete(0, "end")

    def record(self, timed=False, followup=False):
        if self.guardian.locked or self.guardian.private or self.muted.get() or self.text_only.get():
            self.status.set("Microphone is muted.")
            return False
        settings = self.options()
        if not timed:
            self.release.clear()
        release = Event() if timed else self.release

        def task(history):
            self.events.put(("status", "Listening for a follow-up." if followup else
                             "Listening. Speak now." if timed else "Listening. Release to send."))
            self.guardian.check("microphone", epoch=self.job_ticket)
            clip = self.audio.capture(release, self.cancel_capture, seconds=14 if timed else 20,
                                      endpoint=timed, listen_seconds=4)
            if clip and not self.cancel_capture.is_set():
                self.events.put(("status", "Transcribing. Microphone is closed."))
                text = self.engines.transcribe(clip, settings[0])
                if text and not self.cancel_capture.is_set():
                    if secret_like(text):
                        raise Denied("Guardian blocked possible credentials.")
                    needs_review = (settings[0] in {Language.HINDI, Language.HINGLISH}
                                    or re.search(r"[\u0600-\u06ff\u0900-\u097f]", text))
                    if needs_review:
                        self.events.put(("review", text))
                    else:
                        self.answer(history, text, settings)
                    return
            if not self.cancel_capture.is_set():
                self.events.put(("status", "No clear speech detected. Try again or type a message."))

        def start():
            if self.job or self.muted.get() or self.text_only.get():
                return False
            self.cancel_capture.clear()
            return self.submit("record", task)

        return self.after_wake(start)

    def preview(self, name):
        if self.guardian.locked or self.guardian.private or self.text_only.get():
            self.status.set("Turn off Text only to hear a sample.")
            return
        if self.job not in {None, "wake"}:
            self.status.set("Stop the current voice or wait before playing another sample.")
            return
        if self.preset.get() != name:
            self.select_preset(name)
        tone = self.tone()

        def play(_):
            self.guardian.check("playback", epoch=self.job_ticket)
            self.events.put(("status", f"Playing {name}. Microphone is closed."))
            clip = self.engines.english_clip(
                VOICE_SAMPLE, tone.base, lambda message: self.events.put(("status", message)))
            if not self.stop_audio.is_set():
                self.audio.play(apply_tone(clip, tone), self.stop_audio)

        self.after_wake(lambda: self.submit("sample", play))

    def audio_settings(self):
        if self.guardian.locked or self.guardian.private:
            self.muted.set(True)
            self.text_only.set(True)
            self.wake.set(False)
        if self.muted.get() or self.text_only.get() or (self.job == "wake" and not self.wake.get()):
            self.cancel_capture.set()
        if self.text_only.get():
            self.stop_audio.set()
        if not self.job:
            self.start_wake()

    def start_wake(self):
        if self.guardian.locked or self.guardian.private:
            return
        if self.job or not self.wake.get() or self.muted.get() or self.text_only.get():
            return
        self.cancel_capture.clear()
        settings = self.options()

        def task(history):
            self.events.put(("status", 'Listening locally for “Hey JARVIS”.'))
            while not self.cancel_capture.is_set():
                self.guardian.check("microphone", epoch=self.job_ticket)
                clip = self.audio.capture(Event(), self.cancel_capture, seconds=10,
                                          endpoint=True, listen_seconds=3)
                if clip and not self.cancel_capture.is_set():
                    command = wake_command(self.engines.transcribe(clip, Language.ENGLISH))
                    if command is not None and not self.cancel_capture.is_set():
                        if command:
                            self.answer(history, command, settings)
                        else:
                            self.events.put(("wake", ""))
                        return
        self.submit("wake", task)

    def poll(self):
        try:
            while True:
                event, value = self.events.get_nowait()
                if event == "lock":
                    self.lockdown()
                    continue
                if event not in {"confirm", "done"} and (self.guardian.locked or self.job_ticket != self.guardian.epoch):
                    continue
                if event in {"user", "reply", "error"}:
                    self.show({"user": "You", "reply": "JARVIS", "error": "Voice status"}[event], value)
                    if event == "error" and self.job == "wake":
                        self.wake.set(False)
                elif event == "status":
                    self.status.set(value)
                elif event == "confirm":
                    self.show_approval(value)
                elif event == "sentence":
                    self.transcript.configure(state="normal")
                    self.transcript.insert("end", value)
                    self.transcript.configure(state="disabled")
                    self.transcript.see("end")
                elif event == "review":
                    if not self.entry.get():
                        self.entry.insert(0, value)
                        self.entry.focus_set()
                    else:
                        self.show("Transcript", value)
                    self.notice = "Review the transcript, then press Send."
                    self.wake.set(False)
                elif event == "wake" and not self.pending and not self.cancel_capture.is_set():
                    self.pending = lambda: self.record(timed=True)
                elif event == "followup" and self.wake.get() and not self.pending:
                    self.pending = lambda: self.record(timed=True, followup=True)
                elif event == "done":
                    self.job = None
                    self.status.set(self.guardian.status() if self.guardian.locked or self.guardian.private
                                    else self.notice or "Ready. Microphone is closed.")
                    self.notice = None
                    action, self.pending = self.pending, None
                    if action:
                        action()
                    if not self.job:
                        self.start_wake()
        except Empty:
            self.root.after(35, self.poll)

    def close(self):
        self.closing.set()
        self.stop_private_io()
        try:
            self.guardian.lockdown()
            self.gesture.stop(closing=True)
        finally:
            self.jobs.put(None)
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--natural-voice", choices=(*PROFILES, "bm_daniel", *PIPER_BRITISH))
    parser.add_argument("--open-gesture-preview", action="store_true")
    args = parser.parse_args()
    with single_instance("Assistant") as primary:
        if not primary:
            return
        configure_logging(None)
        directory = voice_directory()
        root = tk.Tk()
        app = VoiceApp(root, directory / "models",
                       natural_voice=args.natural_voice or preferred_voice(directory / "preferred-voice.txt"),
                       gesture_preview_only=args.open_gesture_preview)
        if args.open_gesture_preview:
            root.after_idle(lambda: app.gesture_notice("preview"))
        root.mainloop()


if __name__ == "__main__":
    main()
