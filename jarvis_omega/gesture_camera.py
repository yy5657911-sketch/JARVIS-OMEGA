"""Isolated OpenCV/MediaPipe worker. It has no mouse or UI access."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import struct
import sys
from threading import Condition, Event, Lock, Thread
from time import perf_counter

from .gesture_control import gesture_directory
from .camera_control_pipe import watch_control_pipe
from .native_camera import modes, open_reader, read_sample, set_mode
from .hand_validation import HandGate, MAX_HAND_AGE
from .arm_evidence import MODEL_NAME, PoseWorker, VisualContinuity, WristRecovery, match_arms, wrist_crop


output_lock = Lock()


def emit(kind, value, image=b""):
    header = json.dumps([kind, value], ensure_ascii=True).encode("ascii")
    output = sys.stdout.buffer
    with output_lock:
        output.write(struct.pack("<II", len(header), len(image)))
        output.write(header)
        output.write(image)
        output.flush()


class LatestCapture:
    def __init__(self):
        self.condition = Condition()
        self.latest = None
        self.sequence = 0
        self.error = None
        self.times = deque(maxlen=32)

    def push(self, timestamp, frame):
        with self.condition:
            self.sequence += 1
            self.times.append(timestamp)
            duration = timestamp - self.times[0]
            fps = (len(self.times) - 1) / duration if duration > 0 else 0
            self.latest = self.sequence, timestamp, frame, fps
            self.condition.notify()

    def take(self, old_sequence):
        with self.condition:
            self.condition.wait_for(lambda: self.sequence != old_sequence or self.error, timeout=.08)
            if self.error:
                raise OSError(self.error)
            return self.latest if self.sequence != old_sequence else None

    def fail(self, error):
        with self.condition:
            self.error = str(error)
            self.condition.notify()


def capture_worker(cv2, backend, latest, stop, device, width, height, rate):
    if backend == "NATIVE":
        try:
            capture_native(cv2, latest, stop, device, width, height, rate)
        except (OSError, RuntimeError, ValueError) as error:
            latest.fail(error)
        return
    camera = cv2.VideoCapture()
    try:
        emit("stage", f"opening webcam {device}")
        if not camera.open(device, getattr(cv2, f"CAP_{backend}")):
            raise OSError(f"could not open webcam {device}")
        if backend == "DSHOW" or (width, height, rate) != (640, 480, 30):
            emit("stage", f"requesting {width}×{height} at {rate} FPS")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            camera.set(cv2.CAP_PROP_FPS, rate)
        emit("stage", "waiting for webcam frames")
        previous = None
        while not stop.is_set():
            success, frame = camera.read()
            if not success:
                raise OSError("the webcam stopped returning frames")
            # Some backends repeat the same sensor image at the nominal mode rate.
            if previous is not None and cv2.norm(previous, frame, cv2.NORM_INF) == 0 and frame.max() > 12:
                continue
            previous = frame
            latest.push(perf_counter(), frame)
    except (OSError, RuntimeError) as error:
        latest.fail(error)
    finally:
        camera.release()


def capture_native(cv2, latest, stop, device, width, height, rate):
    import numpy as np

    emit("stage", "negotiating driver-native MJPG")
    with ExitStack() as stack:
        reader = open_reader(stack, device)
        for _, w, h, numerator, denominator, code, media_type in modes(stack, reader):
            if (w, h, code) == (width, height, "MJPG") and numerator == rate * denominator:
                set_mode(reader, media_type)
                break
        else:
            raise OSError("the webcam does not expose the requested native MJPG mode")
        emit("stage", f"waiting for native {width}×{height} MJPG frames")
        previous = None
        while not stop.is_set():
            payload = read_sample(reader)
            captured = perf_counter()
            if not payload:
                continue
            frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError("the webcam returned an invalid MJPG frame")
            if previous is not None and cv2.norm(previous, frame, cv2.NORM_INF) == 0 and frame.max() > 12:
                continue
            previous = frame
            latest.push(captured, frame)


PROFILES = {"balanced": (320, 240, 15), "high": (288, 216, 12), "ultra": (256, 192, 8)}


def process_camera(backend, stop, device=0, width=640, height=480, rate=30, hands=2, profile="balanced",
                   confidence=.58, sensitivity=.5, compare=False, tracking="adaptive"):
    emit("stage", "loading OpenCV")
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    latest = LatestCapture()
    capture = Thread(target=capture_worker,
                     args=(cv2, backend, latest, stop, device, width, height, rate), daemon=True)
    capture.start()
    try:
        emit("stage", "loading MediaPipe Hand Landmarker")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        model = gesture_directory() / "hand_landmarker.task"
        if not model.is_file():
            raise OSError("the local Hand Landmarker model is missing")
        from .asset_integrity import verify_gesture
        verify_gesture(model)

        def detector_options(dim, independent=False):
            return vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.IMAGE if independent else vision.RunningMode.VIDEO,
                num_hands=hands,
                min_hand_detection_confidence=min(.95, confidence + (.07 if dim else 0.)),
                min_hand_presence_confidence=min(.95, confidence + (.05 if dim else 0.)),
                min_tracking_confidence=min(.95, confidence + (.02 if dim else -.03)))

        gate = HandGate(sensitivity)
        unanchored = HandGate(sensitivity)
        continuity = VisualContinuity()
        baseline = HandGate(sensitivity) if compare else None
        pose_model = model.with_name(MODEL_NAME)
        if pose_model.is_file():
            verify_gesture(pose_model)
        pose = PoseWorker(pose_model, mp, vision, stop) if pose_model.is_file() else None
        recovery = WristRecovery(mp, vision, detector_options(False, True), stop) if pose and tracking == "adaptive" else None
        dim = False
        lift = np.array([round(255 * (value / 255)**.72) for value in range(256)], dtype=np.uint8)
        with ExitStack() as stack:
            detectors = {(False, False): stack.enter_context(
                vision.HandLandmarker.create_from_options(detector_options(False)))}
            sequence, timestamp, dropped, preview_at = 0, -1, 0, 0.0
            previous_count, last_probe, last_crop, crop_index = hands, -1., -1., 0
            previous_sides = set()
            tracking_times = deque(maxlen=32)
            process_width, process_height, preview_rate = PROFILES[profile]
            while not stop.is_set():
                frame_data = latest.take(sequence)
                if frame_data is None:
                    continue
                new_sequence, captured, frame, fps = frame_data
                dropped += new_sequence - sequence - 1
                sequence = new_sequence
                if perf_counter() - captured > MAX_HAND_AGE:
                    dropped += 1
                    gate.clear()
                    unanchored.clear()
                    continuity.anchors.clear()
                    if baseline:
                        baseline.clear()
                    continue
                mirrored = cv2.flip(frame, 1)
                small = cv2.resize(mirrored, (process_width, process_height), interpolation=cv2.INTER_AREA)
                dark = int(small.max()) <= 12
                inference_ms = 0.0
                candidates = []
                strategy = "video"
                mean = cv2.mean(small)
                brightness = .114 * mean[0] + .587 * mean[1] + .299 * mean[2]
                next_dim = brightness < (65 if dim else 50)
                if next_dim != dim:
                    gate.clear()
                    unanchored.clear()
                    if baseline:
                        baseline.clear()
                    dim = next_dim
                if not dark:
                    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                    if dim:
                        rgb = cv2.LUT(rgb, lift)
                    missing_hands = previous_count < hands
                    if pose:
                        pose.submit(captured, rgb, urgent=missing_hands)
                    submitted = False
                    if recovery and missing_hands and captured - last_crop >= .12:
                        pose_at, current_arms, _, _ = pose.latest
                        missing = [side for side in current_arms if side not in previous_sides]
                        if 0 <= captured - pose_at <= .24 and missing:
                            side = missing[crop_index % len(missing)]
                            crop_index += 1
                            image_height, image_width = rgb.shape[:2]
                            crop = wrist_crop(current_arms[side], image_width, image_height)
                            if crop is not None:
                                recovery.submit(captured, rgb, crop, side)
                                last_crop = captured
                                submitted = True
                    independent = tracking == "image" or (
                        tracking == "adaptive" and missing_hands
                        and captured - last_probe >= (.55 if submitted else .28))
                    key = dim, independent
                    if key not in detectors:
                        detectors[key] = stack.enter_context(
                            vision.HandLandmarker.create_from_options(detector_options(*key)))
                    if independent:
                        strategy = "image"
                        last_probe = captured
                        if process_width < 320:
                            rgb = cv2.cvtColor(cv2.resize(mirrored, (320, 240), interpolation=cv2.INTER_AREA),
                                               cv2.COLOR_BGR2RGB)
                            if dim:
                                rgb = cv2.LUT(rgb, lift)
                    timestamp = max(timestamp + 1, int(captured * 1000))
                    started = perf_counter()
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = (detectors[key].detect(image) if independent
                              else detectors[key].detect_for_video(image, timestamp))
                    candidates = [(labels[0].category_name, labels[0].score,
                                   [(p.x, p.y, p.z) for p in image],
                                   [(p.x, p.y, p.z) for p in world])
                                  for labels, image, world in zip(result.handedness, result.hand_landmarks,
                                                                  result.hand_world_landmarks) if labels]
                    if submitted:
                        recovery.ready.wait(.002)
                        observation = recovery.latest
                        pose_at, current_arms, _, _ = pose.latest
                        age = captured - pose_at
                        used = {side for _, side in match_arms(candidates, current_arms, age)[0]}
                        if observation and observation[0] == captured:
                            _, desired_side, found, _ = observation
                            if desired_side not in used:
                                for index, name in match_arms(found, current_arms, age)[0]:
                                    if name == desired_side:
                                        candidates.append(found[index])
                            strategy += " + wrist crop"
                        else:
                            strategy += " + wrist pending"
                    inference_ms = (perf_counter() - started) * 1000
                    tracking_times.append(perf_counter())
                fresh = perf_counter() - captured <= MAX_HAND_AGE
                if baseline:
                    baseline.accept(candidates if fresh else (), captured, dim)
                pose_time, arms, pose_ms, pose_status = pose.latest if pose else (-1., {}, 0., "pose model missing")
                matches, rejected = match_arms(candidates, arms, captured - pose_time) if fresh else ([], {})
                recovered = continuity.recover(candidates, matches, rejected, captured)
                for index, _ in recovered:
                    rejected.pop(index)
                pose_sides = {side for _, side in matches}
                preview_sides = {side for _, side in recovered}
                matched = [(side, *candidates[index][1:]) for index, side in matches + recovered]
                accepted = gate.accept(matched, captured, dim, pose_sides, preview_sides)
                visible_sides = {side for side, _ in gate.visible}
                previous_sides = visible_sides & pose_sides
                previous_count = len(previous_sides)
                # A close-up can hide both forearms. A deliberate articulation
                # challenge can earn a preview, but never supplies action input.
                free_candidates = [candidates[index] for index, reason in rejected.items()
                                   if reason == "no fresh wrist and forearm evidence"
                                   and candidates[index][0] not in visible_sides]
                preview_only = {side: points for side, points in unanchored.accept(free_candidates, captured, dim)}
                preview_sides.update(preview_only)
                for side, image in gate.visible:
                    if side in pose_sides:
                        continuity.remember(side, image, captured)
                diagnostics = gate.diagnostics[:]
                for index, reason in rejected.items():
                    raw_side, raw_score, _, _ = candidates[index]
                    if raw_side in preview_only and reason == "no fresh wrist and forearm evidence":
                        diagnostics.append([raw_side, round(raw_score, 3), "articulation verified; preview only"])
                    else:
                        detail = next((message for name, _, message in unanchored.diagnostics if name == raw_side), "")
                        diagnostics.append([raw_side, round(raw_score, 3),
                                            f"{reason}; {detail}" if detail else reason])
                for index, side in matches + recovered:
                    if side not in visible_sides:
                        rejected[index] = next((reason for name, _, reason in gate.diagnostics if name == side),
                                               "hand continuity unconfirmed")
                marks = [[round(candidates[index][2][0][0], 4), round(candidates[index][2][0][1], 4),
                          reason == "checking continuity"]
                         for index, reason in rejected.items() if candidates[index][2]
                         and not (candidates[index][0] in preview_only and reason == "no fresh wrist and forearm evidence")
                         and all(np.isfinite(v) for v in candidates[index][2][0][:2])]
                detected = [[side, [[round(value, 5) for value in point] for point in image]]
                            for side, image in accepted]
                visible = [[side, [[round(value, 5) for value in point] for point in image]]
                           for side, image in [*gate.visible, *preview_only.items()]]
                elapsed = tracking_times[-1] - tracking_times[0] if len(tracking_times) > 1 else 0
                tracking_fps = (len(tracking_times) - 1) / elapsed if elapsed and not dark else 0.
                metadata = [captured, None, fps, inference_ms, dropped, dark, detected, tracking_fps,
                            len(candidates), dim, visible, diagnostics, marks, pose_ms, pose_status,
                            len(baseline.visible) if baseline else None, sorted(preview_sides), strategy]
                if captured < preview_at:
                    emit("frame", metadata)
                    continue
                preview_at = captured + 1 / preview_rate
                rgb = cv2.cvtColor(cv2.resize(mirrored, (480, 360), interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB)
                emit("frame", metadata, b"P6\n480 360\n255\n" + rgb.tobytes())
    finally:
        stop.set()
        capture.join(.38)
        if "pose" in locals() and pose:
            pose.thread.join(.35)
        if "recovery" in locals() and recovery:
            recovery.thread.join(.35)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("NATIVE", "DSHOW", "MSMF"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, choices=(320, 640, 1280, 1920), default=640)
    parser.add_argument("--height", type=int, choices=(240, 480, 720, 1080), default=480)
    parser.add_argument("--rate", type=int, choices=(30, 60, 120, 240), default=30)
    parser.add_argument("--hands", type=int, choices=(1, 2), default=2)
    parser.add_argument("--profile", choices=PROFILES, default="balanced")
    parser.add_argument("--confidence", type=float, choices=tuple(i / 100 for i in range(40, 86)), default=.58)
    parser.add_argument("--sensitivity", type=float, choices=tuple(i / 100 for i in range(101)), default=.5)
    parser.add_argument("--compare-arm-evidence", action="store_true")
    parser.add_argument("--tracking", choices=("adaptive", "video", "image"), default="adaptive")
    args = parser.parse_args()
    stop = Event()

    Thread(target=watch_control_pipe, args=(stop, stop), daemon=True).start()
    try:
        process_camera(args.backend, stop, args.device, args.width, args.height, args.rate, args.hands, args.profile,
                       args.confidence, args.sensitivity, args.compare_arm_evidence, args.tracking)
    except BrokenPipeError:
        return
    except Exception as error:
        emit("error", str(error))


if __name__ == "__main__":
    raise SystemExit("Live gesture tracking is disabled in this release. See DEPENDENCIES.md.")
