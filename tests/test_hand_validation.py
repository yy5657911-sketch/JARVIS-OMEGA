import unittest

from jarvis_omega.hand_validation import HandGate, plausible_hand


def hand(side="Right", score=.97, offset=0., curled=False):
    world = [(0., 0., 0.)]
    for x, base, step in ((-.035, .026, .012), (-.026, .058, .016),
                          (0., .065, .019), (.025, .057, .016), (.048, .045, .013)):
        world.extend((x, base + index * step, 0.) for index in range(4))
    if curled:
        for root, step in ((5, .016), (9, .019)):
            x, y, _ = world[root]
            world[root+2] = (x, y+step, step)
            world[root+3] = (x, y, step)
    image = [(.45 + offset + x * 3, .7 - y * 3, 0.) for x, y, _ in world]
    return side, score, image, world


class HandValidationTests(unittest.TestCase):
    @staticmethod
    def enroll(gate, sides=("Right",), start=0., dim=False):
        for index, curled in enumerate((False, False, True, True, False, False)):
            accepted = gate.accept([hand(side, offset=.25 * i, curled=curled) for i, side in enumerate(sides)],
                                   start + .08 * index, dim)
        return accepted

    def test_anatomy_checks_all_joints_and_rejects_nonfinite_values(self):
        _, _, image, world = hand()
        self.assertTrue(plausible_hand(image, world))
        for index in range(21):
            damaged = world.copy()
            damaged[index] = (float("nan"), 0., 0.)
            self.assertFalse(plausible_hand(image, damaged))
        world[20] = (.8, .9, .6)
        self.assertFalse(plausible_hand(image, world))

    def test_confirmation_and_immediate_loss_with_two_hands(self):
        gate = HandGate()
        both = [hand("Right"), hand("Left", offset=.3)]
        self.assertEqual({side for side, _ in self.enroll(gate, ("Right", "Left"))}, {"Left", "Right"})
        self.assertEqual([side for side, _ in gate.accept(both[:1], .44)], ["Right"])
        self.assertEqual(gate.accept([], .48), [])
        self.assertEqual(gate.accept(both, .52), [])

    def test_low_light_ambiguity_and_stale_tracks_require_reacquisition(self):
        gate = HandGate()
        self.assertEqual(gate.accept([hand(score=.88)], 0., dim=True), [])
        self.assertEqual(len(self.enroll(gate, start=.02, dim=True)), 1)
        self.assertEqual(gate.accept([hand(), hand(offset=.1)], .46), [])
        self.assertEqual(len(self.enroll(gate, start=.5)), 1)
        self.assertEqual(gate.accept([hand()], 1.2), [])

    def test_plausible_static_or_rigidly_moving_false_hand_never_unlocks(self):
        gate = HandGate()
        for index in range(45):
            self.assertEqual(gate.accept([hand(offset=.025 * ((index % 10) / 10))], index / 30), [])

    def test_one_hand_can_enroll_without_granting_the_other_hand_access(self):
        gate = HandGate()
        for index, curled in enumerate((False, False, True, True, False, False)):
            verified = gate.accept([hand(curled=curled), hand("Left", offset=.3)], index * .08)
        self.assertEqual([side for side, _ in verified], ["Right"])

    def test_rotated_and_curled_hands_track_without_unlocking_control(self):
        gate = HandGate()
        left = hand("Left", curled=True, offset=.25)
        side, score, image, world = hand()
        rotated = [(x, y * .65 - z * .76, y * .76 + z * .65) for x, y, z in world]
        pair = [(side, score, image, rotated), left]
        gate.accept(pair, 0.)
        self.assertEqual(gate.accept(pair, .04), [])
        self.assertEqual({name for name, _ in gate.visible}, {"Left", "Right"})
        self.assertTrue(all("tracked" in item[2] for item in gate.diagnostics))

    def test_temporary_loss_cancels_immediately_and_reacquires_after_two_frames(self):
        gate = HandGate()
        self.assertTrue(self.enroll(gate))
        self.assertEqual(gate.accept([], .46), [])
        self.assertEqual(gate.visible, [])
        self.assertEqual(gate.accept([hand()], .51), [])
        self.assertTrue(gate.accept([hand()], .55))

    def test_raw_geometry_rejection_has_a_debug_reason(self):
        gate = HandGate()
        side, score, image, world = hand()
        self.assertEqual(gate.accept([(side, score, image, world[:-1])], 0.), [])
        self.assertEqual(gate.diagnostics, [["Right", .97, "incomplete landmarks"]])

    def test_pose_loss_preserves_visible_hand_but_never_preserves_control(self):
        gate = HandGate()
        self.assertTrue(self.enroll(gate))
        self.assertEqual(gate.accept([hand(curled=True)], .44, preview_sides={"Right"}), [])
        self.assertEqual([side for side, _ in gate.visible], ["Right"])

    def test_collapsed_and_clothing_like_shapes_do_not_confirm(self):
        gate = HandGate()
        side, score, image, world = hand()
        flattened = [(x, 0, 0) for x, _, _ in world]
        for timestamp in (0., .05, .1, .15):
            self.assertEqual(gate.accept([(side, score, image, flattened)], timestamp), [])
