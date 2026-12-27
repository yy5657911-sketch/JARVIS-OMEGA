"""Standalone, preview-only dual-hand experiment for Windows."""

import argparse
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import permutations
import json
from math import dist
import os
from pathlib import Path
from statistics import median, pstdev
from threading import Condition, Event, Thread
from time import perf_counter

from jarvis_omega.hand_validation import geometry_problem
from jarvis_omega.native_camera import modes, open_reader, read_sample, set_mode


SIDES = ("Left", "Right")
MAX_AGE = .20


def rate(samples):
    span = samples[-1] - samples[0] if len(samples) > 1 else 0.
    return (len(samples) - 1) / span if span > 0 else 0.


def hand_shape(world):
    palm = max(.001, dist(world[0], world[9]))
    extensions = []
    for joint in (5, 9, 13, 17):
        chain = sum(dist(world[i], world[i+1]) for i in range(joint, joint+3))
        extensions.append(dist(world[joint], world[joint+3]) / max(.001, chain) > .80)
    count = sum(extensions)
    if count and dist(world[4], world[8]) < .29 * palm:
        return "Pinch"
    return ("Open palm" if count == 4 else "Fist" if count == 0 else
            "Point" if extensions[0] and count == 1 else "Hand")


class Latest:
    def __init__(self):
        self.condition = Condition()
        self.sequence = 0
        self.value = None

    def put(self, value):
        with self.condition:
            self.value = value
            self.sequence += 1
            self.condition.notify_all()

    def after(self, sequence, timeout=0.):
        with self.condition:
            if not self.condition.wait_for(lambda: self.sequence > sequence, timeout):
                return None
            return self.sequence, self.value


@dataclass
class Track:
    wrist: tuple
    stamp: float
    velocity: tuple = (0., 0.)
    count: int = 1
    missing: float | None = None

    def predict(self, stamp):
        elapsed = max(0., min(.15, stamp - self.stamp))
        return tuple(a + b * elapsed for a, b in zip(self.wrist, self.velocity))


class HandIdentity:
    """Pair the two current observations with recent wrists. Never output a prediction."""

    def __init__(self):
        self.tracks = {}
        self.reacquisitions = deque(maxlen=64)

    def observe(self, candidates, stamp):
        self.tracks = {side: track for side, track in self.tracks.items() if stamp - track.stamp <= .55}
        candidates = candidates[:2]

        def cost(side, candidate):
            label, confidence, image, _ = candidate
            previous = self.tracks.get(side)
            movement = dist(previous.predict(stamp), image[0][:2]) if previous else .15
            return movement + (0. if side == label else .06 * confidence)

        sides = min(permutations(SIDES, len(candidates)),
                    key=lambda order: sum(cost(side, hand) for side, hand in zip(order, candidates)))
        for side, track in self.tracks.items():
            if side not in sides and track.missing is None:
                track.missing = stamp

        visible = []
        for side, (_, _, image, world) in zip(sides, candidates):
            wrist = tuple(image[0][:2])
            previous = self.tracks.get(side)
            age = stamp - previous.stamp if previous else 0.
            track = Track(wrist, stamp)
            if previous and 0 < age <= .55 and dist(wrist, previous.predict(stamp)) <= .14:
                track.count = previous.count + 1
                track.velocity = tuple(max(-2., min(2., .4*v + .6*(b-a)/age))
                                       for a, b, v in zip(previous.wrist, wrist, previous.velocity))
                if previous.missing is not None and previous.count >= 2:
                    self.reacquisitions.append((stamp - previous.missing) * 1000)
            self.tracks[side] = track
            if track.count >= 2:
                visible.append((side, image, world))
        return visible


def read_camera(args, frames, stopped, status):
    import cv2
    import numpy as np

    history = deque(maxlen=64)
    last_payload = last_frame = None
    try:
        with ExitStack() as stack:
            reader = open_reader(stack, args.device)
            find = (entry for entry in modes(stack, reader) if entry[0] == args.mode_index)
            selected = next(find, None)
            if selected is None:
                raise ValueError(f"Camera has no native mode {args.mode_index}")
            _, width, height, numerator, denominator, encoding, media_type = selected
            set_mode(reader, media_type)
            status["camera"] = f"{width}×{height} {encoding} at {numerator/denominator:g} FPS requested"
            while not stopped.is_set():
                payload = read_sample(reader)
                stamp = perf_counter()
                if not payload or payload == last_payload:
                    continue
                last_payload = payload
                data = np.frombuffer(payload, dtype=np.uint8)
                if encoding == "MJPG":
                    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
                elif encoding == "NV12":
                    frame = cv2.cvtColor(data.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_NV12)
                elif encoding == "YUY2":
                    frame = cv2.cvtColor(data.reshape(height, width, 2), cv2.COLOR_YUV2BGR_YUY2)
                else:
                    raise ValueError(f"Unsupported native format {encoding}")
                if frame is None:
                    raise ValueError("Webcam returned undecodable data")
                if last_frame is not None and cv2.norm(last_frame, frame, cv2.NORM_INF) == 0:
                    continue
                last_frame = frame
                history.append(stamp)
                status["camera_times"] = tuple(history)
                status["last_capture"] = stamp
                frames.put((stamp, frame))
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        status["error"] = str(error)


def track_hands(args, frames, results, stopped, status):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    try:
        cv2.setNumThreads(1)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(args.model)),
            running_mode=vision.RunningMode.VIDEO if args.detector == "video" else vision.RunningMode.IMAGE,
            num_hands=2, min_hand_detection_confidence=.58, min_hand_presence_confidence=.58,
            min_tracking_confidence=.55)
        identity = HandIdentity()
        number, timestamp, dropped = 0, -1, 0
        with ExitStack() as stack:
            if args.detector == "zoo":
                from gesture_v2_zoo import ZooTracker
                detector = ZooTracker(args.zoo_dir, args.provider, args.provider_device)
            else:
                detector = stack.enter_context(vision.HandLandmarker.create_from_options(options))
            while not stopped.is_set():
                packet = frames.after(number, .08)
                if not packet:
                    continue
                sequence, (captured, frame) = packet
                dropped += sequence - number - 1
                number = sequence
                if perf_counter() - captured > MAX_AGE:
                    dropped += 1
                    continue
                height, width = frame.shape[:2]
                target = min(args.input_width, width)
                small = cv2.resize(frame, (target, round(height * target / width)), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(cv2.flip(small, 1), cv2.COLOR_BGR2RGB)
                timestamp = max(timestamp + 1, int(captured * 1000))
                start = perf_counter()
                if args.detector == "zoo":
                    observations = detector.detect(rgb)
                else:
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    output = (detector.detect_for_video(image, timestamp) if args.detector == "video"
                              else detector.detect(image))
                    observations = [(labels[0].category_name, labels[0].score,
                                     [(p.x, p.y, p.z) for p in hand], [(p.x, p.y, p.z) for p in world])
                                    for labels, hand, world in zip(output.handedness, output.hand_landmarks,
                                                                    output.hand_world_landmarks) if labels]
                raw = len(observations)
                candidates, reasons = [], []
                for side, score, image_points, world_points in observations:
                    reason = geometry_problem(image_points, world_points, visual=True)
                    if reason:
                        reasons.append(reason)
                    else:
                        candidates.append((side, score, image_points, world_points))
                completed = perf_counter()
                infer_ms = (completed - start) * 1000
                visible = identity.observe(candidates, captured)
                if completed - captured > MAX_AGE:
                    dropped += 1
                    continue
                results.put((captured, completed, infer_ms, rgb, raw, visible, dropped,
                             tuple(identity.reacquisitions), reasons))
    except (OSError, RuntimeError, ValueError, ImportError, cv2.error) as error:
        status["error"] = str(error)


def start(args):
    frames, results, stopped, status = Latest(), Latest(), Event(), {}
    workers = (Thread(target=read_camera, args=(args, frames, stopped, status), daemon=True),
               Thread(target=track_hands, args=(args, frames, results, stopped, status), daemon=True))
    for worker in workers:
        worker.start()
    return results, stopped, status, workers


def bench(args):
    import numpy as np

    results, stopped, status, workers = start(args)
    number, deadline = 0, perf_counter() + 8.
    inference, ages, finished, camera, luma = [], [], [], [], []
    raw_counts, valid_counts, reacquisition, skipped = [0]*3, [0]*3, (), 0
    try:
        while perf_counter() < deadline and "error" not in status:
            packet = results.after(number, .1)
            if not packet:
                continue
            number, (stamp, done, infer, rgb, raw, hands, skipped, reacquisition, _) = packet
            if not finished:
                deadline = perf_counter() + args.seconds
            inference.append(infer)
            ages.append((perf_counter() - stamp) * 1000)
            finished.append(done)
            camera.append(stamp)
            pixels = rgb[::12, ::12].astype(float)
            luma.append(float(np.mean(pixels @ np.array([.2126, .7152, .0722]))))
            raw_counts[min(raw, 2)] += 1
            valid_counts[len(hands)] += 1
    finally:
        stopped.set()
        for worker in workers:
            worker.join(.7)
    report = dict(camera=status.get("camera"), error=status.get("error"), samples=len(finished),
                  camera_fps=rate(status.get("camera_times", ())), tracking_fps=rate(finished),
                  frame_jitter_ms=1000*pstdev(b-a for a,b in zip(camera, camera[1:])) if len(camera) > 1 else None,
                  inference_ms=median(inference) if inference else None, age_ms=median(ages) if ages else None,
                  luma=median(luma) if luma else None, raw_counts=raw_counts, validated_counts=valid_counts,
                  skipped=skipped, reacquisition_events=len(reacquisition),
                  reacquisition_ms=median(reacquisition) if reacquisition else None)
    print(json.dumps(report), flush=True)


def preview(args):
    import cv2
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("JARVIS Gesture Engine V2 | Standalone Preview")
    panel = ttk.Frame(root, padding=12)
    panel.pack()
    canvas = tk.Canvas(panel, width=640, height=480, bg="#172129", highlightthickness=0)
    canvas.pack()
    image_id = canvas.create_image(0, 0, anchor="nw")
    picture, number, last_display = None, 0, None
    performance, state = tk.StringVar(value="Opening webcam…"), tk.StringVar(value="Preview only. Input actions unavailable.")
    ttk.Label(panel, textvariable=performance, wraplength=640).pack(anchor="w", pady=(7, 0))
    ttk.Label(panel, textvariable=state, wraplength=640).pack(anchor="w")
    stop_button = ttk.Button(panel, text="Stop camera")
    stop_button.pack(anchor="e", pady=(5, 0))
    results, stopped, status, _ = start(args)
    finished, inference, ages = deque(maxlen=48), deque(maxlen=48), deque(maxlen=48)

    def close():
        stopped.set()
        root.destroy()

    def refresh():
        nonlocal picture, number, last_display
        packet = results.after(number)
        if packet:
            number, (stamp, done, infer, rgb, raw, hands, skipped, reacquisition, reasons) = packet
            if perf_counter() - stamp <= MAX_AGE:
                last_display = stamp
                finished.append(done)
                inference.append(infer)
                ages.append((perf_counter()-stamp)*1000)
                height, width = rgb.shape[:2]
                scale = min(640 / width, 480 / height)
                display_size = round(width * scale), round(height * scale)
                pixels = cv2.resize(rgb, display_size, interpolation=cv2.INTER_LINEAR)
                display_width, display_height = display_size
                offset_y = (480 - display_height) // 2
                picture = tk.PhotoImage(data=f"P6\n{display_width} {display_height}\n255\n".encode() + pixels.tobytes(),
                                        format="PPM")
                canvas.coords(image_id, 0, offset_y)
                canvas.itemconfigure(image_id, image=picture)
                canvas.delete("landmarks")
                for side, points, world in hands:
                    color = "#65e3a0" if side == "Right" else "#7cc7ff"
                    coords = [(x*picture.width(), offset_y+y*picture.height()) for x,y,_ in points]
                    for start_index in (1, 5, 9, 13, 17):
                        canvas.create_line(coords[0], *coords[start_index:start_index+4], fill=color, tags="landmarks")
                    for x,y in coords:
                        canvas.create_oval(x-2,y-2,x+2,y+2, fill=color, outline="", tags="landmarks")
                    canvas.create_text(*coords[0], text=f"{side} · {hand_shape(world)}", fill=color, tags="landmarks")
                recovery = f"{median(reacquisition):.0f} ms ({len(reacquisition)})" if reacquisition else "waiting for a loss/recovery"
                performance.set(f"Camera {rate(status.get('camera_times', ())):.1f} FPS  ·  Tracking {rate(finished):.1f} FPS"
                                f"  ·  Inference {median(inference):.1f} ms  ·  Frame age {median(ages):.1f} ms"
                                f"  ·  Reacquisition {recovery}  ·  Skipped {skipped}")
                state.set(f"Preview only  ·  Raw {raw}  ·  Tracked {len(hands)}"
                          + (f"  ·  {'; '.join(reasons)}" if reasons else ""))
        if perf_counter() - status.get("last_capture", 0.) > MAX_AGE:
            canvas.delete("landmarks")
            if status.get("last_capture"):
                state.set("Waiting for a fresh camera frame. Input actions unavailable.")
        elif last_display is not None and perf_counter() - last_display > MAX_AGE:
            canvas.delete("landmarks")
            state.set("Waiting for a fresh tracking result. Input actions unavailable.")
        if status.get("error"):
            state.set(status["error"])
        root.after(8, refresh)

    root.bind("<Escape>", lambda _: close())
    root.protocol("WM_DELETE_WINDOW", close)
    stop_button.configure(command=close)
    root.after(8, refresh)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    local = Path(os.getenv("LOCALAPPDATA", ".")) / "JARVIS Omega Community" / "gesture" / "hand_landmarker.task"
    parser.add_argument("--model", type=Path, default=local)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--mode-index", type=int, default=5)
    parser.add_argument("--input-width", type=int, choices=(320, 384, 480, 640), default=384)
    parser.add_argument("--detector", choices=("video", "image", "zoo"), default="video")
    parser.add_argument("--zoo-dir", type=Path)
    parser.add_argument("--provider", choices=("CPUExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider"))
    parser.add_argument("--provider-device", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=7.)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.detector == "zoo" and args.zoo_dir is None:
        parser.error("--detector zoo requires the trusted reference --zoo-dir")
    if args.benchmark:
        bench(args)
    else:
        preview(args)


if __name__ == "__main__":
    raise SystemExit("Live gesture tracking is disabled in this release. See DEPENDENCIES.md.")
