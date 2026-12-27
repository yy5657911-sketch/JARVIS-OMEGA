"""Gesture state machine. Inputs and clocks are injectable for offline tests."""

from dataclasses import dataclass
from math import dist, isfinite, tau
from math import sin
from random import Random
from statistics import median
from time import monotonic

from .gesture_motion import Kalman


@dataclass(frozen=True)
class Pose:
    kind: str
    x: float = 0.5
    y: float = 0.5


@dataclass(frozen=True)
class Mapping:
    left: float = .14
    top: float = .13
    right: float = .86
    bottom: float = .87

    @classmethod
    def calibrated(cls, first, second):
        left, top = first
        right, bottom = second
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1
                and right - left >= .22 and bottom - top >= .22):
            raise ValueError("Use two corners farther apart, with the second below and to the right.")
        return cls(left, top, right, bottom)

    def cursor(self, x, y, sensitivity):
        return tuple(max(0, min(1, ((value - low) / (high - low) - .5) * sensitivity + .5))
                     for value, low, high in ((x, self.left, self.right), (y, self.top, self.bottom)))


class Calibration:
    def __init__(self):
        self.first = None
        self.anchor = None
        self.since = 0
        self.samples = []

    def sample(self, pose, now):
        if pose is None or pose.kind != "point":
            self.anchor = None
            self.samples.clear()
            return None
        point = (pose.x, pose.y)
        if self.first is not None and dist(point, self.first) < .20:
            self.anchor = None
            self.samples.clear()
            return None
        if self.anchor is None or dist(point, self.anchor) > .035:
            self.anchor, self.since = point, now
            self.samples.clear()
        self.samples.append(point)
        if now - self.since < .65:
            return None
        point = tuple(median(axis) for axis in zip(*self.samples))
        self.samples.clear()
        self.anchor = None
        if self.first is None:
            self.first = point
            return None
        return Mapping.calibrated(self.first, point)


class OneEuro:
    def __init__(self):
        self.clear()

    def clear(self):
        self.time = None
        self.raw = self.filtered = None
        self.velocity = (0.0, 0.0)

    def update(self, point, now, smoothing):
        if self.time is None or now - self.time > .24:
            self.clear()
            self.time, self.raw, self.filtered = now, point, point
            return point
        dt = min(.1, max(.004, now - self.time))
        derivative_alpha = tau * dt / (1 + tau * dt)
        self.velocity = tuple(old + derivative_alpha * ((new - previous) / dt - old)
                              for old, new, previous in zip(self.velocity, point, self.raw))
        cutoff = 1.1 + (1 - smoothing) * 5 + 5 * dist((0, 0), self.velocity)
        alpha = tau * cutoff * dt / (1 + tau * cutoff * dt)
        self.filtered = tuple(old + alpha * (new - old) for old, new in zip(self.filtered, point))
        self.time, self.raw = now, point
        return self.filtered


def benchmark_filters(fps):
    """Compare both filters on the same noisy hold, sweep and reversal trace."""
    random = Random(14)
    dt = 1 / max(4., min(240., fps))
    samples = round(12 / dt)
    holds = 0
    filters = {name: factory() for name, factory in (("One Euro", OneEuro), ("Kalman", Kalman))}
    totals = {name: [0., 0., 0.] for name in filters}
    for index in range(samples):
        phase = (index * dt % 3) / 3
        hold = phase < .3
        holds += hold
        x = .5 if hold else .5 + .28 * sin(tau * (phase - .3) / .7)
        truth = x, .5
        noisy = tuple(value + random.gauss(0, .003) for value in truth)
        for name, filter_ in filters.items():
            point = filter_.update(noisy, index * dt, .65)
            totals[name][int(not hold)] += dist(point, truth) ** 2
            totals[name][2] += int(hold and dist(point, truth) > .01)
    return {name: ((hold / holds)**.5, (sweep / (samples - holds))**.5, outliers)
            for name, (hold, sweep, outliers) in totals.items()}


def choose_filter(fps):
    scores = benchmark_filters(fps)
    name = min(scores, key=lambda key: 2 * scores[key][0] + scores[key][1] + .0002 * scores[key][2])
    return name, Kalman() if name == "Kalman" else OneEuro()


def classify(points, previous=""):
    """Use palm-relative distances and hysteresis on an already mirrored frame."""
    if points is None or len(points) != 21 or not all(isfinite(x) and isfinite(y) for x, y in points):
        return None
    geometry = [(x * 4 / 3, y) for x, y in points]
    scale = dist(geometry[5], geometry[17])
    if scale < 0.045:
        return None
    extended = [dist(geometry[0], geometry[i]) > dist(geometry[0], geometry[i - 2]) * 1.13
                for i in (8, 12, 16, 20)]
    index, middle, ring, pinky = extended
    pinches = []
    for name, tip, allowed in (
        ("left", 8, not middle and not ring and not pinky),
        ("right", 12, index and not ring and not pinky),
        ("double", 16, index and middle and not pinky),
    ):
        ratio = dist(geometry[4], geometry[tip]) / scale
        if (allowed or name == previous) and ratio < (0.46 if name == previous else 0.27):
            pinches.append((ratio, name))
    if len(pinches) > 1:
        return None
    if pinches:
        return Pose(pinches[0][1], *points[8])
    if index and not any((middle, ring, pinky)):
        return Pose("point", *points[8])
    if index and middle and not ring and not pinky:
        return Pose("scroll", *points[9])
    if all(extended):
        return Pose("volume", *points[9])
    return Pose("neutral", *points[8])


class GestureController:
    def __init__(self, output, clock=monotonic, cancel_motion=lambda: None):
        self.output, self.clock = output, clock
        self.cancel_motion = cancel_motion
        self.armed = False
        self.sensitivity = 1.0
        self.smoothing = 0.65
        self.kind = ""
        self.dragging = False
        self.ready = False
        self.origin = None
        self.pinch_origin = None
        self.mapping = Mapping()
        self.filter = OneEuro()
        self.precision = False
        self.last_position = None
        self.release_started = None
        self.since = self.last_action = self.last_seen = 0.0

    def arm(self, enabled):
        self.reset()
        self.armed = enabled

    def reset(self):
        self.cancel_motion()
        try:
            if self.dragging:
                self.output.left_up()
        finally:
            self.dragging = False
            self.kind = ""
            self.ready = False
            self.origin = self.release_started = None
            self.pinch_origin = None
            self.filter.clear()
            self.last_position = None

    def watchdog(self):
        if self.armed and self.clock() - self.last_seen > 0.24:
            self.reset()

    def move(self, pose, timestamp=None):
        point = self.mapping.cursor(pose.x, pose.y, self.sensitivity)
        sample_time = self.clock() if timestamp is None else timestamp
        point = self.filter.update(point, sample_time, max(.85, self.smoothing) if self.precision else self.smoothing)
        previous = self.last_position
        if previous is not None:
            displacement = dist(point, previous)
            if displacement < (.0012 if self.precision else .00065):
                return
            if self.precision:
                gain = min(1., .35 + displacement * 14)
                point = tuple(a + gain * (b - a) for a, b in zip(previous, point))
        self.last_position = point
        self.output.move(*point)

    def update(self, pose, motion_only=False, timestamp=None):
        if not self.armed:
            return
        now = self.clock()
        if pose is None:
            self.reset()
            return
        self.last_seen = now
        if motion_only:
            if self.kind or self.dragging:
                self.reset()
            if pose.kind == "point":
                self.move(pose, timestamp)
            return
        current = pose.kind
        if current != "point" and not (current == "left" and self.dragging):
            self.cancel_motion()
        edge = now
        if self.kind in {"left", "right", "double"} and current != self.kind:
            if self.release_started is None:
                self.release_started = now
                return
            if now - self.release_started < .027:
                return
            edge = self.release_started
        self.release_started = None
        if current != self.kind:
            if self.dragging:
                self.output.left_up()
                self.dragging = False
            elif (self.ready and self.kind in {"left", "right", "double"}
                  and current in {"point", "neutral"} and 0.15 <= edge - self.since < 0.65
                  and self.pinch_origin is not None and dist(self.pinch_origin, (pose.x, pose.y)) <= .075
                  and now - self.last_action >= 0.38):
                self.output.click(self.kind)
                self.last_action = now
            self.kind, self.since, self.origin = current, now, pose.y
            self.pinch_origin = (pose.x, pose.y) if current in {"left", "right", "double"} else None
        age = now - self.since
        if current in {"point", "neutral"} and age >= 0.20:
            self.ready = True
        if not self.ready:
            return
        if current == "point":
            self.move(pose, timestamp)
        elif current == "left" and age >= 0.65:
            if not self.dragging:
                self.output.left_down()
                self.dragging = True
            self.move(pose, timestamp)
        elif current in {"scroll", "volume"}:
            delay = 0.25 if current == "scroll" else 0.65
            threshold = 0.033 if current == "scroll" else 0.075
            delta = self.origin - pose.y
            cadence = 0.11 if current == "scroll" else 0.18
            if age >= delay and abs(delta) >= threshold and now - self.last_action >= cadence:
                steps = int(delta / threshold)
                self.origin -= steps * threshold
                self.last_action = now
                if current == "scroll":
                    self.output.scroll(max(-2, min(2, steps)))
                else:
                    self.output.volume(5 if steps > 0 else -5)
