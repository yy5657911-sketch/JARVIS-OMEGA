"""On-demand, local MediaPipe and OpenCV hand preview and pointer control."""

import argparse
from collections import deque
import ctypes as c
from ctypes import wintypes as w
from math import dist
from queue import Empty, Queue
from threading import Event, Thread
from time import perf_counter as monotonic
import tkinter as tk
from tkinter import ttk

from .camera_supervisor import LIVE_BACKENDS, supervise
from .camera_control_pipe import watch_control_pipe
from .gesture_benchmark import benchmark, camera_arguments, camera_options
from .gesture_camera import PROFILES
from .gesture_motion import CursorMotion
from .gesture_object import EDGES, GestureObject
from .hand_validation import FINGERS, MAX_HAND_AGE
from .gestures import Calibration, GestureController, choose_filter, classify
from .windows_native import Windows, api, single_instance
from .guardian import require_native


class MouseInput(c.Structure):
    _fields_ = [("x", w.LONG), ("y", w.LONG), ("data", w.DWORD), ("flags", w.DWORD),
                ("time", w.DWORD), ("extra", c.c_size_t)]


class Input(c.Structure):
    _fields_ = [("type", w.DWORD), ("mouse", MouseInput)]


class Mouse:
    def __init__(self, emergency, stop):
        self.user = c.windll.user32
        self.event = api(self.user, "mouse_event", None, w.DWORD, w.DWORD, w.DWORD,
                         w.DWORD, c.c_size_t)
        self.send = api(self.user, "SendInput", w.UINT, w.UINT, c.POINTER(Input), c.c_int)
        self.position = api(self.user, "SetPhysicalCursorPos", w.BOOL, c.c_int, c.c_int)
        metrics = api(self.user, "GetSystemMetrics", c.c_int, c.c_int)
        self.size = (metrics(0), metrics(1))
        display = api(self.user, "GetDC", w.HDC, w.HWND)(None)
        if display:
            try:
                caps = api(c.windll.gdi32, "GetDeviceCaps", c.c_int, w.HDC, c.c_int)
                size = caps(display, 118), caps(display, 117)
                if min(size) > 0:
                    self.size = size
            finally:
                api(self.user, "ReleaseDC", c.c_int, w.HWND, w.HDC)(None, display)
        self.audio = None
        self.cursor_times = deque(maxlen=64)
        self.last_pixel = None
        self.emergency, self.stop = emergency, stop
        self.motion = CursorMotion(self.move_now)

    def move(self, x, y):
        require_native("mouse")
        self.motion.submit((x, y))

    def move_now(self, x, y):
        require_native("mouse")
        if not self.emergency.is_set() and not self.stop.is_set():
            pixel = round(x * (self.size[0] - 1)), round(y * (self.size[1] - 1))
            if pixel != self.last_pixel and self.position(*pixel):
                self.last_pixel = pixel
                self.cursor_times.append(monotonic())

    def cursor_rate(self):
        now = monotonic()
        samples = [stamp for stamp in self.cursor_times.copy() if now - stamp <= .5]
        return (len(samples) - 1) / (samples[-1] - samples[0]) if len(samples) > 1 else 0.

    def cancel_motion(self):
        self.motion.cancel()
        self.last_pixel = None

    def left_down(self):
        require_native("mouse")
        self.event(0x0002, 0, 0, 0, 0)

    def left_up(self):
        require_native("mouse")
        self.event(0x0004, 0, 0, 0, 0)

    def click(self, kind):
        require_native("mouse")
        down, up = (0x0008, 0x0010) if kind == "right" else (0x0002, 0x0004)
        flags = (down, up) * (2 if kind == "double" else 1)
        batch = (Input * len(flags))(*(Input(0, MouseInput(flags=flag)) for flag in flags))
        sent = self.send(len(batch), batch, c.sizeof(Input))
        if sent != len(batch):
            if sent % 2:
                self.event(up, 0, 0, 0, 0)
            raise OSError("Windows blocked part of the gesture click. Mouse control is off.")

    def scroll(self, steps):
        require_native("scroll")
        self.event(0x0800, 0, 0, steps * 120, 0)

    def volume(self, delta):
        require_native("volume_delta")
        if self.audio is None:
            self.audio = Windows()
        self.audio.volume("volume_delta", delta)


def register_stop_key(register, key_id):
    for key in (10, 9, 8):
        if register(None, key_id, 0x4003, 0x6F + key):
            return f"Ctrl+Alt+F{key}"
    return None


def listen_hotkey(stop, emergency, ready, shortcuts):
    user, key_id = c.windll.user32, 1
    register = api(user, "RegisterHotKey", w.BOOL, w.HWND, c.c_int, w.UINT, w.UINT)
    shortcut = register_stop_key(register, key_id)
    shortcuts.put(shortcut)
    if not shortcut:
        return
    ready.set()
    try:
        peek = api(user, "PeekMessageW", w.BOOL, c.POINTER(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT)
        message = w.MSG()
        while not stop.is_set():
            if peek(c.byref(message), None, 0x0312, 0x0312, 1) and message.wParam == key_id:
                emergency.set()
                return
            stop.wait(0.012)
    finally:
        ready.clear()
        api(user, "UnregisterHotKey", w.BOOL, w.HWND, c.c_int)(None, key_id)



class Preview:
    def __init__(self, root, parent=False, camera_args=(), auto_camera=False, preview_only=False):
        self.root = root
        self.preview_only = preview_only = True  # No UI or command-line option can arm outputs.
        self.stop = Event()
        self.emergency = Event()
        self.hotkey = Event()
        self.shortcuts = Queue()
        self.shortcut_text = tk.StringVar(value="Registering emergency stop…")
        self.camera_dark = True
        self.mouse = Mouse(self.emergency, self.stop)
        self.controller = GestureController(self.mouse, cancel_motion=self.mouse.cancel_motion)
        self.frames, self.errors, self.statuses = Queue(maxsize=1), Queue(), Queue()
        self.camera_failed = False
        self.last_frame = 0.0
        self.previous_palm = None
        self.calibration = None
        self.last_camera_fps = 0
        self.deliveries = deque(maxlen=24)
        self.status = tk.StringVar(value="Starting webcam in preview-only mode…")
        self.performance = tk.StringVar(value="Camera FPS and latency pending")
        self.sensitivity = tk.DoubleVar(value=1.0)
        self.smoothing = tk.DoubleVar(value=0.65)
        self.precision = tk.BooleanVar(value=False)
        self.primary = tk.StringVar(value="Auto")
        self.hand_status = tk.StringVar(value="")
        self.safe_hand = False
        self.hand_side = None
        self.overlay_visible = False
        self.object_view = None
        self.filter_name = None
        self.camera_args, self.auto_camera = camera_args, auto_camera
        self.detector_confidence = tk.DoubleVar(value=.58)
        self.validation_sensitivity = tk.DoubleVar(value=.5)
        for option, variable in (("--confidence", self.detector_confidence),
                                 ("--sensitivity", self.validation_sensitivity)):
            if option in camera_args:
                variable.set(float(camera_args[camera_args.index(option) + 1]))
        self.debug_enabled = tk.BooleanVar(value=preview_only)
        self.debug_text = tk.StringVar(value="")
        self.camera_stop = None
        self.camera_thread = None
        self.mode_restart = False
        labels = ("Balanced", "High Performance", "Ultra Performance")
        self.modes = dict(zip(labels, PROFILES))
        profile = camera_args[camera_args.index("--profile") + 1] if "--profile" in camera_args else "balanced"
        self.mode = tk.StringVar(value=next(label for label in labels if self.modes[label] == profile))
        root.title("JARVIS OMEGA | Gesture Preview")
        root.resizable(False, False)
        panel = ttk.Frame(root, padding=12)
        panel.pack()
        self.camera = tk.Canvas(panel, width=480, height=360, background="#14242c", highlightthickness=0)
        self.camera.pack()
        self.image_id = self.camera.create_image(0, 0, anchor="nw")
        self.image = None
        ttk.Label(panel, textvariable=self.status, wraplength=480).pack(anchor="w", pady=(8, 0))
        ttk.Label(panel, textvariable=self.performance, wraplength=480).pack(anchor="w")
        ttk.Label(panel, textvariable=self.hand_status).pack(anchor="w")
        adjustments = ttk.Frame(panel)
        adjustments.pack(fill="x")
        tk.Scale(adjustments, label="Sensitivity", variable=self.sensitivity, from_=0.7, to=1.6,
                 resolution=0.05, orient="horizontal").pack(side="left", fill="x", expand=True)
        tk.Scale(adjustments, label="Smoothing", variable=self.smoothing, from_=0.15, to=0.90,
                 resolution=0.05, orient="horizontal").pack(side="left", fill="x", expand=True)
        ttk.Checkbutton(adjustments, text="Precision", variable=self.precision).pack(side="left")
        primary = ttk.Combobox(adjustments, textvariable=self.primary, values=("Auto", "Right", "Left"),
                               state="readonly", width=6)
        primary.pack(side="left")
        primary.bind("<<ComboboxSelected>>", self.change_primary)
        mode_row = ttk.Combobox(panel, textvariable=self.mode, values=labels, state="readonly", width=18)
        mode_row.pack(anchor="w")
        mode_row.bind("<<ComboboxSelected>>", self.change_mode)
        tuning = ttk.Frame(panel)
        tuning.pack(fill="x")
        for label, variable, minimum, maximum in (
                ("Detection confidence", self.detector_confidence, .40, .85),
                ("Validation sensitivity", self.validation_sensitivity, 0., 1.)):
            ttk.Label(tuning, text=label).pack(side="left", padx=(0, 3))
            ttk.Spinbox(tuning, from_=minimum, to=maximum, increment=.05, format="%.2f",
                        textvariable=variable, state="readonly", width=5).pack(side="left", padx=(0, 7))
        ttk.Button(tuning, text="Apply", command=lambda: self.change_mode(None)).pack(side="left")
        ttk.Checkbutton(tuning, text="Debug", variable=self.debug_enabled).pack(side="left")
        ttk.Label(panel, textvariable=self.debug_text, wraplength=480).pack(anchor="w")
        controls = ttk.Frame(panel)
        controls.pack(fill="x", pady=(5, 0))
        self.arm_button = ttk.Button(controls, text="Mouse locked",
                                     command=self.toggle, state="disabled")
        self.arm_button.pack(side="left")
        self.retry_button = ttk.Button(controls, text="Retry camera", command=self.start_camera, state="disabled")
        self.retry_button.pack(side="left", padx=8)
        self.calibrate_button = ttk.Button(controls, text="Calibrate", command=self.toggle_calibration,
                                           state="disabled")
        self.calibrate_button.pack(side="left")
        ttk.Button(controls, text="Stop camera", command=self.close).pack(side="right")
        ttk.Button(controls, text="3D preview", command=self.open_object).pack(side="right")
        ttk.Label(panel, textvariable=self.shortcut_text).pack(anchor="w")
        root.bind("<Escape>", lambda _: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)
        Thread(target=listen_hotkey, args=(self.stop, self.emergency, self.hotkey, self.shortcuts),
               daemon=True).start()
        root.after_idle(self.start_camera)
        if parent:
            Thread(target=watch_control_pipe, args=(self.stop, self.emergency), daemon=True).start()
        root.after(15, self.poll)

    def start_camera(self):
        if self.stop.is_set() or (self.camera_thread and self.camera_thread.is_alive()):
            if not self.stop.is_set() and (self.mode_restart or self.camera_failed):
                self.root.after(75, self.start_camera)
            return
        self.mode_restart = False
        self.camera_failed = False
        self.clear_hands()
        self.camera_dark = True
        self.last_frame = 0.0
        self.previous_palm = None
        self.calibration = None
        self.last_camera_fps = 0
        self.deliveries.clear()
        self.controller.arm(False)
        self.status.set("Starting webcam in preview-only mode…")
        self.retry_button.configure(state="disabled")
        self.arm_button.configure(text="Mouse locked", state="disabled")
        self.calibrate_button.configure(text="Calibrate", state="disabled")
        self.frames = Queue(maxsize=1)
        self.statuses, self.errors = Queue(), Queue()
        # This thread has no Tk access. It outlives the window briefly to reap
        # its own worker even if a camera driver call is still blocked.
        self.camera_stop = Event()
        args = list(self.camera_args)
        profile = self.modes[self.mode.get()]
        for option, value in (("--profile", profile), ("--confidence", f"{self.detector_confidence.get():.2f}"),
                              ("--sensitivity", f"{self.validation_sensitivity.get():.2f}")):
            if option in args:
                args[args.index(option) + 1] = value
            else:
                args.extend((option, value))
        auto = self.auto_camera
        self.camera_thread = Thread(target=self.run_camera, args=(tuple(args), auto, self.camera_stop))
        self.camera_thread.start()

    def run_camera(self, args, auto, stop):
        options = {"camera_args": args, "recover": True, "backends": LIVE_BACKENDS}
        if auto:
            self.statuses.put("Benchmarking camera backends in preview-only mode…")
            options["backends"], _ = benchmark(args, stop)
        if not stop.is_set():
            supervise(self.frames, self.statuses, self.errors, stop, **options)

    def change_mode(self, _):
        if self.mode_restart:
            return
        self.mode_restart = True
        self.change_primary(None)
        self.status.set("Restarting the camera for the selected tracking mode…")
        if self.camera_stop:
            self.camera_stop.set()
        self.start_camera()

    def change_primary(self, _):
        self.controller.arm(False)
        self.arm_button.configure(text="Mouse locked")

    def open_object(self):
        if self.object_view is not None:
            return
        self.change_primary(None)
        window = tk.Toplevel(self.root)
        window.title("Two-hand 3D preview")
        ttk.Label(window, text="Pinch with both hands. Move apart, turn, or move together.").pack(padx=8, pady=6)
        canvas = tk.Canvas(window, width=220, height=200, background="#14242c")
        canvas.pack()
        lines = [canvas.create_line(0, 0, 0, 0, fill="#8bd8db", width=2) for _ in EDGES]
        self.object_view = canvas, lines, GestureObject()
        self.draw_object({})
        def close_object():
            self.object_view = None
            window.destroy()
        window.protocol("WM_DELETE_WINDOW", close_object)
        window.bind("<Escape>", lambda _: self.close())

    def draw_object(self, hands):
        if self.object_view is None:
            return
        canvas, lines, shape = self.object_view
        shape.update(hands)
        vertices = shape.project()
        for line, (a, b) in zip(lines, EDGES):
            canvas.coords(line, *vertices[a], *vertices[b])

    def toggle(self):
        if self.preview_only:
            return
        if (not self.controller.armed and (not self.safe_hand or self.camera_failed or self.camera_dark
                or self.calibration or self.mode_restart or self.object_view is not None
                or not self.hotkey.is_set()
                or monotonic() - self.last_frame > MAX_HAND_AGE)):
            return
        self.controller.arm(not self.controller.armed)
        self.arm_button.configure(text="Return to preview" if self.controller.armed else "Arm mouse control")

    def toggle_calibration(self):
        self.controller.arm(False)
        self.arm_button.configure(text="Mouse locked")
        self.calibration = None if self.calibration else Calibration()
        self.calibrate_button.configure(text="Cancel calibration" if self.calibration else "Calibrate")

    def draw_hands(self, hands, verified=(), rejected=(), preview_sides=()):
        if self.overlay_visible:
            self.camera.delete("validated-hand")
        self.overlay_visible = bool(hands or rejected)
        for side, points in hands.items():
            pixels = [(x * 480, y * 360) for x, y in points]
            color = "#78c8ff" if side in verified else "#ffd276" if side in preview_sides else "#77e49b"
            for finger in FINGERS:
                self.camera.create_line(pixels[0], *pixels[finger:finger+4], fill=color, tags="validated-hand")
            for x, y in pixels:
                self.camera.create_oval(x-2, y-2, x+2, y+2, fill=color, outline="", tags="validated-hand")
            x, y = pixels[0]
            label = "control verified" if side in verified else "preview only" if side in preview_sides else "arm matched"
            self.camera.create_text(x, y+12, text=f"{side} {label}",
                                    fill=color, tags="validated-hand")
        for x, y, pending in rejected:
            x, y = x * 480, y * 360
            color = "#ffd276" if pending else "#ff7777"
            self.camera.create_line(x-5, y-5, x+5, y+5, fill=color, tags="validated-hand")
            self.camera.create_line(x+5, y-5, x-5, y+5, fill=color, tags="validated-hand")

    def clear_hands(self):
        self.safe_hand = False
        self.hand_side = None
        self.previous_palm = None
        self.hand_status.set("")
        self.debug_text.set("")
        self.draw_hands({})
        self.draw_object({})

    def poll(self):
        if self.emergency.is_set():
            self.close()
            return
        if not self.shortcuts.empty():
            shortcut = self.shortcuts.get_nowait()
            self.shortcut_text.set(f"Emergency stop: {shortcut}  ·  Esc in this window" if shortcut else
                                   "Global emergency stop unavailable. Mouse control is locked.")
        if self.controller.armed and not self.hotkey.is_set():
            self.controller.arm(False)
            self.arm_button.configure(text="Mouse locked", state="disabled")
        try:
            while True:
                message = self.statuses.get_nowait()
                if message.startswith("Recovering camera"):
                    self.change_primary(None)
                    self.clear_hands()
                    self.last_frame = 0.0
                    self.arm_button.configure(state="disabled")
                if not self.camera_failed:
                    self.status.set(message)
        except Empty:
            pass
        try:
            error = self.errors.get_nowait()
        except Empty:
            pass
        else:
            self.controller.arm(False)
            self.camera_failed = True
            self.clear_hands()
            self.camera.itemconfigure(self.image_id, image="")
            self.image = None
            self.arm_button.configure(state="disabled")
            self.calibrate_button.configure(state="disabled")
            self.retry_button.configure(state="normal")
            self.status.set(error)
            self.root.after(50, self.poll)
            return
        if self.camera_failed:
            self.root.after(50, self.poll)
            return
        self.controller.watchdog()
        timeout = .35 if self.last_camera_fps >= 8 else 1.6
        if self.controller.armed and monotonic() - self.last_frame > timeout:
            self.change_primary(None)
            self.arm_button.configure(state="disabled")
        try:
            frame = self.frames.get_nowait()
        except Empty:
            if monotonic() - self.last_frame > MAX_HAND_AGE and self.overlay_visible:
                self.clear_hands()
                self.controller.reset()
                self.arm_button.configure(state="disabled" if not self.controller.armed else "normal")
                self.status.set("Hand landmarks expired. Gesture input paused.")
        else:
            self.last_frame = frame.timestamp
            self.camera_dark = frame.dark
            if frame.dark:
                self.controller.arm(False)
                self.arm_button.configure(text="Mouse locked")
            self.last_camera_fps = frame.fps
            if self.filter_name is None and len(self.deliveries) >= 8 and frame.fps > 0 and not frame.dark:
                self.filter_name, self.controller.filter = choose_filter(frame.fps)
            self.deliveries.append(frame.timestamp)
            age = monotonic() - frame.timestamp
            camera_fps = frame.fps if not frame.dark else 0.
            self.performance.set(f"Fresh camera {camera_fps:.1f} FPS  ·  Tracking {frame.tracking_fps:.1f} FPS"
                                 f"  ·  Cursor {self.mouse.cursor_rate():.0f} updates/s  ·  Inference {frame.inference_ms:.1f} ms"
                                 f"  ·  Frame age {age*1000:.0f} ms  ·  Skipped {frame.dropped}"
                                 f"  ·  {self.filter_name or 'One Euro'}")
            fresh = 0 <= age <= MAX_HAND_AGE and not frame.dark and not self.mode_restart
            hands = ({side: [(x, y) for x, y, _ in landmarks] for side, landmarks in frame.visible or ()}
                     if fresh else {})
            verified = ({side: [(x, y) for x, y, _ in landmarks] for side, landmarks in frame.hands or ()}
                        if fresh else {})
            self.draw_object(hands)
            markers = (frame.rejected or ()) if fresh and self.debug_enabled.get() else ()
            self.draw_hands(hands, verified, markers, frame.preview_sides or ())
            debug = "; ".join(f"{side} {score:.2f} {reason}" for side, score, reason in frame.diagnostics or ())
            self.debug_text.set(
                f"Raw {frame.candidates} · Tracked {len(hands)} · Control verified {len(verified)}"
                f" · Red rejected / amber pending · Pose {frame.pose_ms:.0f} ms"
                + (f" · Hand pass {frame.strategy}" if frame.strategy else "")
                + (f" · {frame.pose_status}" if frame.pose_status != "ready" else "")
                + (f" · {debug}" if debug and fresh else "") if self.debug_enabled.get() else "")
            labels = [f"{side}: {shape.kind if shape else 'hand visible'}" for side, hand in hands.items()
                      for shape in [classify(hand)]]
            self.hand_status.set("  ·  ".join(labels))
            selected = self.primary.get()
            side = next(iter(hands), None) if selected == "Auto" else selected
            points = verified.get(side)
            self.safe_hand = points is not None and len(hands) == len(verified) == 1
            if self.hand_side != side:
                self.controller.reset()
                self.previous_palm = None
            self.hand_side = side
            palm = points[9] if points else None
            if palm and self.previous_palm and dist(palm, self.previous_palm) > 0.16:
                self.controller.reset()
            self.previous_palm = palm
            pose = classify(points, self.controller.kind) if self.safe_hand else None
            motion_only = frame.fps < 8
            self.controller.sensitivity = self.sensitivity.get()
            self.controller.smoothing = self.smoothing.get()
            self.controller.precision = self.precision.get()
            calibrated = False
            try:
                if self.calibration:
                    mapping = self.calibration.sample(classify(hands.get(side)), frame.timestamp)
                    if mapping:
                        self.controller.mapping = mapping
                        self.toggle_calibration()
                        calibrated = True
                        self.status.set("Calibrated. Mouse control remains off.")
                    else:
                        corner = "lower-right" if self.calibration.first else "upper-left"
                        self.status.set(f"Hold your pointing finger at the comfortable {corner} corner.")
                else:
                    self.controller.update(pose, motion_only=motion_only, timestamp=frame.timestamp)
            except (OSError, ValueError) as error:
                self.controller.arm(False)
                if self.calibration:
                    self.toggle_calibration()
                self.arm_button.configure(text="Mouse locked")
                self.status.set(str(error))
            else:
                mode = "CONTROL ARMED" if self.controller.armed else "PREVIEW ONLY"
                if hands:
                    hint = f"{len(hands)} tracked {'hand' if len(hands) == 1 else 'hands'}"
                    if pose:
                        hint += f" · {pose.kind}"
                    elif self.object_view is None:
                        hint += " · Pointer paused"
                elif not fresh and not frame.dark:
                    hint = "Hand landmarks expired. Gesture input paused."
                else:
                    hint = ("Hand candidate unconfirmed. See Debug for the reason."
                            if frame.candidates else "No hand detected")
                if self.preview_only:
                    hint += " · Mouse locked"
                if frame.dim and not frame.dark:
                    hint += " · Low-light compensation"
                if frame.dark:
                    hint = "Camera is delivering black frames. Mouse control is off."
                if not self.hotkey.is_set():
                    hint += " · emergency shortcut unavailable"
                if motion_only and not frame.dark and not self.preview_only:
                    hint += " · Low FPS: pointer only when armed"
                if not self.calibration and not calibrated:
                    self.status.set(f"{mode} · {hint}")
            try:
                if frame.image:
                    self.image = tk.PhotoImage(data=frame.image, format="PPM")
                    self.camera.itemconfigure(self.image_id, image=self.image)
            except tk.TclError:
                self.controller.arm(False)
                self.arm_button.configure(text="Mouse locked", state="disabled")
                self.status.set("The preview could not display a camera frame. Mouse control is off.")
                self.root.after(50, self.poll)
                return
            self.arm_button.configure(state="normal" if not self.preview_only and self.hotkey.is_set()
                                      and not self.calibration and not frame.dark
                                      and self.object_view is None and not self.mode_restart
                                      and (self.safe_hand or self.controller.armed)
                                      else "disabled")
            self.calibrate_button.configure(state="disabled" if frame.dark and not self.calibration else "normal")
        self.root.after(5, self.poll)

    def close(self):
        self.stop.set()
        if self.camera_stop:
            self.camera_stop.set()
        self.controller.arm(False)
        self.mouse.motion.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", action="store_true")
    parser.add_argument("--auto-camera", action="store_true")
    parser.add_argument("--preview-only", action="store_true")
    camera_options(parser)
    args = parser.parse_args()
    with single_instance("GesturePreview") as primary:
        if primary:
            root = tk.Tk()
            Preview(root, args.parent, camera_arguments(args), args.auto_camera, args.preview_only)
            root.mainloop()


if __name__ == "__main__":
    raise SystemExit("Live gesture tracking is disabled in this release. See DEPENDENCIES.md.")
