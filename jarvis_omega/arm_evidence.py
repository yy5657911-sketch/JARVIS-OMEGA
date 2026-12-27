"""Associate hand candidates with independently estimated body landmarks."""

from dataclasses import dataclass
from math import dist, isfinite
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter


MODEL_NAME = "pose_landmarker_lite.task"
POSE_MAX_AGE = .24


@dataclass(frozen=True)
class Arm:
    wrist: tuple
    elbow: tuple | None
    velocity: tuple = (0., 0.)
    hand_center: tuple | None = None


class VisualContinuity:
    """Keep live landmark observations during brief loss of body-pose evidence."""

    def __init__(self):
        self.anchors = {}

    def remember(self, side, points, stamp):
        wrist = tuple(points[0][:2])
        span = max(dist(wrist, point[:2]) for point in points[1:])
        old = self.anchors.get(side)
        velocity = (0., 0.)
        if old and .012 <= stamp - old[0] <= .22 and dist(wrist, old[1]) <= .19:
            velocity = tuple(max(-1.4, min(1.4, (a - b) / (stamp - old[0])))
                             for a, b in zip(wrist, old[1]))
        self.anchors[side] = (stamp, wrist, span, velocity)

    def recover(self, candidates, matched, rejected, stamp):
        occupied = {side for _, side in matched}
        options = {}
        for index, reason in rejected.items():
            if reason not in {"no fresh wrist and forearm evidence", "wrist does not match a forearm"}:
                continue
            _, _, points, _ = candidates[index]
            if len(points) != 21:
                continue
            wrist = tuple(points[0][:2])
            span = max(dist(wrist, point[:2]) for point in points[1:])
            choices = []
            for side, (last, center, old_span, velocity) in self.anchors.items():
                elapsed = stamp - last
                if side in occupied or not 0 < elapsed <= .48 or old_span <= 0:
                    continue
                predicted = tuple(a + v * min(elapsed, .10) for a, v in zip(center, velocity))
                if (min(dist(wrist, center), dist(wrist, predicted)) <= .047 + .30 * elapsed
                        and .55 <= span / old_span <= 1.85):
                    choices.append(side)
            if len(choices) == 1:
                options.setdefault(choices[0], []).append(index)
        return [(indices[0], side) for side, indices in options.items() if len(indices) == 1]


def reliable(point, confidence):
    return (min(point.visibility or 0., point.presence or 0.) >= confidence
            and all(isfinite(value) for value in (point.x, point.y)))


def body_arms(landmarks, previous, interval):
    arms = {}
    for side, elbow_index, wrist_index, fingertips in (
            ("Left", 13, 15, (17, 19, 21)), ("Right", 14, 16, (18, 20, 22))):
        elbow, wrist = landmarks[elbow_index], landmarks[wrist_index]
        if not reliable(wrist, .48):
            continue
        w = (1 - wrist.x, wrist.y)
        e = (1 - elbow.x, elbow.y) if reliable(elbow, .48) else None
        if not all(0. <= value <= 1. for value in w):
            continue
        if e is not None and not .045 <= dist(w, e) <= .55:
            e = None
        fingers = [(1 - p.x, p.y) for index in fingertips if reliable((p := landmarks[index]), .65)]
        hand_center = None
        if len(fingers) >= 2:
            point = tuple(sum(axis) / len(fingers) for axis in zip(*fingers))
            if .022 <= dist(w, point) <= .27:
                hand_center = point
        if e is None and (hand_center is None or not reliable(wrist, .68)):
            continue
        old = previous.get(side)
        velocity = (0., 0.)
        if old and .035 <= interval <= .25 and dist(w, old.wrist) < .23:
            velocity = tuple(max(-1.3, min(1.3, (a-b)/interval)) for a, b in zip(w, old.wrist))
        arms[side] = Arm(w, e, velocity, hand_center)
    return arms


def match_arms(candidates, arms, age):
    """Return (candidate index, anatomical side) pairs and rejection reasons."""
    if not arms or not 0 <= age <= POSE_MAX_AGE:
        return [], dict.fromkeys(range(len(candidates)), "no fresh wrist and forearm evidence")
    options, rejected = {}, {}
    for index, (_, _, image, _) in enumerate(candidates):
        if len(image) != 21 or not all(isfinite(v) for p in (image[0], image[9]) for v in p[:2]):
            rejected[index] = "invalid wrist geometry"
            continue
        wrist, palm = tuple(image[0][:2]), tuple(image[9][:2])
        scale = dist(wrist, palm)
        tolerance = max(.027, min(.072, .43 * scale + .022))
        matches = []
        for side, arm in arms.items():
            predicted = tuple(a + v * min(age, .075) for a, v in zip(arm.wrist, arm.velocity))
            residual = dist(wrist, predicted)
            forearm_match = (arm.elbow is not None and residual <= tolerance
                             and dist(palm, arm.elbow) > .55 * dist(predicted, arm.elbow))
            cropped_match = False
            if arm.elbow is None and arm.hand_center is not None and residual <= min(tolerance, .042):
                hand_distance = dist(arm.wrist, arm.hand_center)
                agreement = sum((a-b) * (c-d) for a, b, c, d in zip(palm, wrist, arm.hand_center, arm.wrist))
                cropped_match = agreement >= .55 * scale * hand_distance and scale <= 2.1 * hand_distance
            if forearm_match or cropped_match:
                matches.append((residual, side))
        matches.sort()
        if not matches:
            rejected[index] = "wrist does not match a forearm"
        elif len(matches) > 1 and matches[1][0] - matches[0][0] < .018:
            rejected[index] = "ambiguous between both wrists"
        else:
            distance, side = matches[0]
            options.setdefault(side, []).append((distance, index))
    accepted = []
    for side, matches in options.items():
        matches.sort()
        if len(matches) > 1 and matches[1][0] - matches[0][0] < .014:
            rejected.update({index: "competing candidates at the same wrist" for _, index in matches})
            continue
        accepted.append((matches[0][1], side))
        rejected.update({index: "another candidate is closer to this wrist" for _, index in matches[1:]})
    return accepted, rejected


def wrist_crop(arm, width, height):
    wrist_x, wrist_y = arm.wrist
    if arm.hand_center is not None:
        center_x, center_y = arm.hand_center
        reach = dist(arm.wrist, arm.hand_center)
    elif arm.elbow is not None:
        center_x = wrist_x + .32 * (wrist_x - arm.elbow[0])
        center_y = wrist_y + .32 * (wrist_y - arm.elbow[1])
        reach = dist((center_x, center_y), arm.wrist)
    else:
        return None
    size = min(.44, max(.25, reach * 3.8))
    x0, x1 = max(0, round((center_x - size/2)*width)), min(width, round((center_x + size/2)*width))
    y0, y1 = max(0, round((center_y - size/2)*height)), min(height, round((center_y + size/2)*height))
    return (x0, y0, x1, y1) if x1-x0 >= 36 and y1-y0 >= 36 else None


class PoseWorker:
    def __init__(self, model, mp, vision, stop):
        self.model, self.mp, self.vision, self.stop = model, mp, vision, stop
        self.input = Queue(maxsize=1)
        self.latest = (-1., {}, 0., "starting")
        self.last_input = -1.
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, stamp, rgb, urgent=False):
        if stamp - self.last_input < (.05 if urgent else .083):
            return
        self.last_input = stamp
        try:
            self.input.put_nowait((stamp, rgb))
        except Full:
            try:
                self.input.get_nowait()
            except Empty:
                pass
            self.input.put_nowait((stamp, rgb))

    def run(self):
        import cv2

        vision = self.vision
        options = vision.PoseLandmarkerOptions(
            base_options=self.mp.tasks.BaseOptions(model_asset_path=str(self.model)),
            running_mode=vision.RunningMode.VIDEO, num_poses=1)
        try:
            with vision.PoseLandmarker.create_from_options(options) as detector:
                while not self.stop.is_set():
                    try:
                        stamp, rgb = self.input.get(timeout=.1)
                    except Empty:
                        continue
                    previous, arms, _, _ = self.latest
                    started = perf_counter()
                    image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.flip(rgb, 1))
                    result = detector.detect_for_video(image, int(stamp * 1000))
                    current = body_arms(result.pose_landmarks[0], arms, stamp - previous) if result.pose_landmarks else {}
                    self.latest = (stamp, current, (perf_counter()-started)*1000,
                                   "ready" if current else "wrists or forearms out of view")
        except (OSError, RuntimeError, ValueError):
            self.latest = (-1., {}, 0., "pose model unavailable")


class WristRecovery:
    """Search one missing wrist off the streaming detector's critical path."""

    def __init__(self, mp, vision, options, stop):
        self.input = Queue(maxsize=1)
        self.latest = None
        self.mp, self.vision, self.options, self.stop = mp, vision, options, stop
        self.ready = Event()
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, stamp, rgb, crop, side):
        self.ready.clear()
        try:
            self.input.put_nowait((stamp, rgb, crop, side))
        except Full:
            try:
                self.input.get_nowait()
            except Empty:
                pass
            self.input.put_nowait((stamp, rgb, crop, side))

    def run(self):
        import numpy as np

        try:
            with self.vision.HandLandmarker.create_from_options(self.options) as detector:
                while not self.stop.is_set():
                    try:
                        stamp, rgb, (x0, y0, x1, y1), side = self.input.get(timeout=.1)
                    except Empty:
                        continue
                    height, width = rgb.shape[:2]
                    image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                          data=np.ascontiguousarray(rgb[y0:y1, x0:x1]))
                    started = perf_counter()
                    result = detector.detect(image)
                    found = []
                    for labels, local, world in zip(result.handedness, result.hand_landmarks,
                                                    result.hand_world_landmarks):
                        if labels:
                            projected = [((x0 + p.x * (x1-x0))/width, (y0 + p.y * (y1-y0))/height,
                                          p.z * (x1-x0)/width) for p in local]
                            found.append((labels[0].category_name, labels[0].score, projected,
                                          [(p.x, p.y, p.z) for p in world]))
                    self.latest = (stamp, side, found, (perf_counter()-started)*1000)
                    self.ready.set()
        except (OSError, RuntimeError, ValueError):
            self.latest = None
