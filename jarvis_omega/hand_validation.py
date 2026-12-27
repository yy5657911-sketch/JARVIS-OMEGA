"""Conservative hand acceptance shared by preview and gesture control."""

from dataclasses import dataclass
from math import dist, isfinite


FINGERS = (1, 5, 9, 13, 17)
MAX_HAND_AGE = .18


def geometry_problem(image_points, world_points, sensitivity=.5, visual=False):
    if len(image_points) != 21 or len(world_points) != 21:
        return "incomplete landmarks"
    if not all(len(p) == 3 and all(isfinite(v) for v in p) for p in (*image_points, *world_points)):
        return "non-finite landmarks"
    if any(not (-.12 <= x <= 1.12 and -.12 <= y <= 1.12) for x, y, _ in image_points):
        return "hand outside the image"
    pixels = [(x * 4 / 3, y) for x, y, _ in image_points]
    if max(dist(pixels[0], pixels[i]) for i in (5, 9, 13, 17)) < .039 - .018 * sensitivity:
        return "palm too small in image"
    palm = dist(world_points[0], world_points[9])
    if not .018 <= palm <= .165:
        return "implausible palm length"
    width = dist(world_points[5], world_points[17])
    if not ((.16 if visual else .23) <= width / palm <= (2.45 if visual else 2.05)):
        return "implausible palm width"
    bad_knuckles = sum(not .065 <= dist(world_points[a], world_points[b]) / width <= .78
                       for a, b in ((5, 9), (9, 13), (13, 17)))
    if bad_knuckles >= 2:
        return "inconsistent knuckle spacing"
    questionable = degenerate = 0
    for root in FINGERS:
        segments = [dist(world_points[a], world_points[b]) / palm
                    for a, b in ((0, root), (root, root + 1), (root + 1, root + 2), (root + 2, root + 3))]
        degenerate += any(not .018 <= segment <= 1.7 for segment in segments[1:])
        questionable += (not .13 <= segments[0] <= 1.9 or
                         not .20 <= sum(segments[1:]) <= 2.35 or
                         (root != 1 and not .13 <= segments[-1] / max(.00001, segments[1]) <= 1.75))
    if degenerate > int(visual):
        return "degenerate finger joint"
    return "inconsistent finger proportions" if questionable > int(2.5 * sensitivity) + int(visual) else None


def plausible_hand(image_points, world_points):
    return geometry_problem(image_points, world_points) is None


@dataclass
class Track:
    stamp: float
    wrist: tuple
    span: float
    palm: tuple
    lengths: tuple
    opened: tuple | None = None
    count: int = 0
    stage: int = 0
    stable: int = 1


def finger_shape(image, world):
    image_palm = max(.001, dist(image[0][:2], image[9][:2]))
    projected, extension = [], []
    for root in FINGERS[1:]:
        tip = root + 3
        projected.append(dist(image[root][:2], image[tip][:2]) / image_palm)
        chain = sum(dist(world[i], world[i + 1]) for i in range(root, tip))
        extension.append(dist(world[root], world[tip]) / max(.00001, chain))
    return tuple(projected), extension


class HandGate:
    def __init__(self, sensitivity=.5):
        self.sensitivity = sensitivity
        self.tracks = {}
        self.recent = {}
        self.visible = []
        self.diagnostics = []

    def clear(self):
        self.tracks.clear()
        self.recent.clear()

    def accept(self, candidates, timestamp, dim=False, pose_sides=frozenset(), preview_sides=frozenset()):
        previous, self.tracks = self.tracks, {}
        self.recent = {side: track for side, track in self.recent.items()
                       if 0 <= timestamp - track.stamp <= .55}
        self.visible, self.diagnostics = [], []
        valid = []
        for side, confidence, image, world in candidates:
            if side not in ("Left", "Right") or not isfinite(confidence):
                self.diagnostics.append([side, 0., "invalid handedness"])
                continue
            confidence = round(confidence, 3)
            if problem := geometry_problem(image, world, self.sensitivity, visual=True):
                self.recent.pop(side, None)
                self.diagnostics.append([side, confidence, problem])
                continue
            wrist = tuple(image[0][:2])
            span = max(dist(wrist, point[:2]) for point in image[1:])
            old = previous.get(side)
            dt = timestamp - old.stamp if old else 0.
            visible_continuity = (old is not None and 0 < dt <= MAX_HAND_AGE
                                  and dist(wrist, old.wrist) <= .055 + 2.5 * dt
                                  and .48 <= span / old.span <= 2.10)
            continuous = visible_continuity
            palm = tuple(tuple(image[index][:2]) for index in (0, 5, 9, 13, 17))
            lengths, extension = finger_shape(image, world)
            if continuous:
                shift = tuple(b - a for a, b in zip(old.wrist, wrist))
                continuous = (max(dist(a, (b[0] - shift[0], b[1] - shift[1]))
                                  for a, b in zip(old.palm, palm)) <= .042 + dt
                              and max(abs(a - b) for a, b in zip(old.lengths, lengths)) <= .42 + 6 * dt)
            threshold = (.61 if dim else .57) + (.08 if not visible_continuity else 0) - .12 * self.sensitivity
            if side in pose_sides or side in preview_sides:
                threshold = min(threshold, .42 if dim else .39)
            if confidence < threshold:
                self.recent.pop(side, None)
                self.diagnostics.append([side, confidence, f"uncertain handedness (<{threshold:.2f})"])
                continue
            track = Track(timestamp, wrist, span, palm, lengths)
            if visible_continuity:
                track.stable = old.stable + 1
            if continuous:
                track.opened, track.count, track.stage = old.opened, old.count, old.stage
            else:
                recent = self.recent.get(side)
                if (recent and side not in preview_sides and .0 < timestamp - recent.stamp <= .55
                        and dist(wrist, recent.wrist) < .080 and .68 <= span / recent.span <= 1.48):
                    track.stage = 3
            extended = sum(value >= .88 for value in extension) >= 3
            curled = track.opened is not None and sum(
                value <= .78 and before - current >= .14
                for value, before, current in zip(extension, track.opened, lengths)
            ) >= 2
            milestone = (extended, curled, extended)
            if track.stage < 3 and side not in preview_sides:
                track.count = track.count + 1 if milestone[track.stage] else 0
                if track.count >= 2:
                    if track.stage == 0:
                        track.opened = lengths
                    track.stage += 1
                    track.count = 0
            control_geometry = side not in preview_sides and geometry_problem(image, world, .5) is None
            valid.append((side, confidence, image, track, control_geometry))
        # A duplicated label makes identity ambiguous for the entire frame.
        if len({side for side, _, _, _, _ in valid}) != len(valid):
            self.recent.clear()
            self.diagnostics.extend([side, confidence, "duplicate handedness"]
                                    for side, confidence, _, _, _ in valid)
            return []
        confirmed = []
        for side, confidence, image, track, control_geometry in valid:
            self.tracks[side] = track
            if track.stable < 2:
                self.diagnostics.append([side, confidence, "checking continuity"])
                continue
            self.visible.append([side, image])
            if track.stage == 3 and confidence >= (.78 if dim else .73) and control_geometry:
                confirmed.append([side, image])
                self.recent[side] = track
                self.diagnostics.append([side, confidence, "tracked; control verified"])
            elif side in preview_sides:
                self.diagnostics.append([side, confidence, "tracking through brief pose loss; actions paused"])
            else:
                steps = ("show open palm", "bend fingers", "reopen palm", "hold hand steady")
                reason = steps[track.stage] if control_geometry else "reposition hand"
                self.diagnostics.append([side, confidence, f"tracked; for control {reason}"])
        return confirmed
