"""Preview-only two-hand manipulation of a projected 3D cube."""

from math import atan2, cos, dist, sin


VERTICES = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b) in (1, 2, 4)]


class GestureObject:
    def __init__(self):
        self.anchor = None
        self.scale, self.roll, self.yaw, self.pitch = 1., 0., .35, .28

    def update(self, hands):
        points = []
        for side in ("Left", "Right"):
            hand = hands.get(side)
            if not hand or len(hand) != 21 or dist(hand[4], hand[8]) > .34 * dist(hand[5], hand[17]):
                self.anchor = None
                return
            points.append(hand[8])
        left, right = points
        separation = dist(left, right)
        if separation < .1:
            self.anchor = None
            return
        angle = atan2(right[1] - left[1], right[0] - left[0])
        x, y = ((a + b) / 2 for a, b in zip(left, right))
        if self.anchor is None:
            self.anchor = separation, angle, x, y, self.scale, self.roll, self.yaw, self.pitch
        start_gap, start_angle, start_x, start_y, scale, roll, yaw, pitch = self.anchor
        self.scale = max(.45, min(2.2, scale * separation / start_gap))
        difference = angle - start_angle
        self.roll = roll + atan2(sin(difference), cos(difference))
        self.yaw = yaw + (x - start_x) * 6
        self.pitch = pitch + (y - start_y) * 6

    def project(self):
        answer = []
        for x, y, z in VERTICES:
            x, z = x * cos(self.yaw) + z * sin(self.yaw), z * cos(self.yaw) - x * sin(self.yaw)
            y, z = y * cos(self.pitch) - z * sin(self.pitch), y * sin(self.pitch) + z * cos(self.pitch)
            x, y = x * cos(self.roll) - y * sin(self.roll), x * sin(self.roll) + y * cos(self.roll)
            perspective = 30 * self.scale / (1 + z / 6)
            answer.append((110 + x * perspective, 100 + y * perspective))
        return answer
