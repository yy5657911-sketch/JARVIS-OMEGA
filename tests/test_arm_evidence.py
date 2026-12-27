import unittest

from jarvis_omega.arm_evidence import Arm, VisualContinuity, match_arms, wrist_crop


def candidate(wrist, side="Right"):
    x, y = wrist
    image = [(x, y, 0.)] * 21
    image[9] = (x, y-.08, 0.)
    return side, .97, image, image


class ArmEvidenceTests(unittest.TestCase):
    def test_real_wrist_beats_torso_detection_and_uses_pose_side(self):
        matched, rejected = match_arms(
            [candidate((.52, .66)), candidate((.3, .43), "Left")],
            {"Right": Arm((.3, .43), (.25, .63))}, .05)
        self.assertEqual(matched, [(1, "Right")])
        self.assertIn(0, rejected)

    def test_both_arms_are_associated_independently(self):
        matched, rejected = match_arms(
            [candidate((.28, .39)), candidate((.73, .38))],
            {"Right": Arm((.28, .38), (.21, .62)), "Left": Arm((.74, .38), (.79, .61))}, .08)
        self.assertEqual(set(matched), {(0, "Right"), (1, "Left")})
        self.assertEqual(rejected, {})

    def test_stale_or_competing_candidates_cannot_verify(self):
        arms = {"Right": Arm((.3, .43), (.25, .63))}
        self.assertFalse(match_arms([candidate((.3, .43))], arms, .3)[0])
        matched, rejected = match_arms([candidate((.296, .43)), candidate((.304, .43))], arms, .05)
        self.assertEqual(matched, [])
        self.assertEqual(set(rejected), {0, 1})

    def test_cropped_elbow_requires_matching_pose_hand_direction(self):
        arms = {"Right": Arm((.30, .43), None, hand_center=(.30, .34))}
        wrong = candidate((.30, .43))
        wrong[2][9] = (.30, .52, 0.)
        self.assertEqual(match_arms([candidate((.30, .43))], arms, .02)[0], [(0, "Right")])
        self.assertEqual(match_arms([wrong], arms, .02)[0], [])

    def test_preview_continuity_only_recovers_a_recent_unique_wrist(self):
        history = VisualContinuity()
        first, nearby, shirt = (candidate((.30, .43)), candidate((.34, .43)), candidate((.58, .64)))
        history.remember("Right", first[2], 1.)
        reasons = {0: "wrist does not match a forearm", 1: "wrist does not match a forearm"}
        self.assertEqual(history.recover([nearby, shirt], [], reasons, 1.12), [(0, "Right")])
        self.assertEqual(history.recover([nearby, shirt], [], reasons, 1.51), [])
        self.assertEqual(history.recover([nearby, nearby], [], reasons, 1.12), [])

    def test_wrist_search_crops_outward_and_clips_to_image(self):
        x0, y0, x1, y1 = wrist_crop(Arm((.10, .22), (.30, .50)), 320, 240)
        self.assertEqual(x0, 0)
        self.assertLess((y0 + y1) / 2, .22 * 240)
        self.assertLessEqual(x1, 320)
        self.assertLessEqual(y1, 240)
