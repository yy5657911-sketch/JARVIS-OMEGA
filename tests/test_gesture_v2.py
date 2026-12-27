import unittest
from unittest.mock import Mock

from gesture_engine_v2 import HandIdentity, Latest
from gesture_v2_zoo import ZooTracker


def candidate(side, x, direction=1, score=.95):
    points = [(x + direction*i/1000, .5, 0.) for i in range(21)]
    return side, score, points, points


class GestureV2Tests(unittest.TestCase):
    def test_capture_queue_never_replays_backlog(self):
        slot = Latest()
        slot.put("old")
        slot.put("new")
        self.assertEqual(slot.after(0), (2, "new"))
        self.assertIsNone(slot.after(2))

    def test_two_hands_keep_all_landmarks_and_resist_swapped_model_labels(self):
        identity = HandIdentity()
        self.assertEqual(identity.observe([candidate("Left", .26), candidate("Right", .74)], 1), [])
        observed = identity.observe([candidate("Right", .27), candidate("Left", .73)], 1.06)
        self.assertEqual([(side, len(points), points[0][0]) for side, points, _ in observed],
                         [("Left", 21, .27), ("Right", 21, .73)])

    def test_reacquisition_timer_uses_camera_observation_times(self):
        identity = HandIdentity()
        identity.observe([candidate("Left", .3)], 1)
        identity.observe([candidate("Left", .31)], 1.05)
        self.assertEqual(identity.observe([], 1.1), [])
        self.assertEqual(len(identity.observe([candidate("Left", .32)], 1.2)), 1)
        self.assertAlmostEqual(identity.reacquisitions[0], 100)

    def test_unobserved_hands_are_never_drawn_and_stale_tracks_expire(self):
        identity = HandIdentity()
        identity.observe([candidate("Right", .6)], 1)
        self.assertEqual(len(identity.observe([candidate("Right", .6)], 1.06)), 1)
        self.assertEqual(identity.observe([], 1.13), [])
        self.assertEqual(identity.observe([candidate("Right", .6)], 2.), [])
        self.assertFalse(identity.reacquisitions)

    def test_two_same_label_candidates_keep_both_separate_wrists(self):
        identity = HandIdentity()
        identity.observe([candidate("Left", .3), candidate("Left", .7)], 1.)
        result = identity.observe([candidate("Left", .71), candidate("Left", .29)], 1.07)
        self.assertEqual({side: p[0][0] for side, p, _ in result}, {"Left": .29, "Right": .71})

    def test_reversed_order_during_contact_does_not_drop_both_skeletons(self):
        identity = HandIdentity()
        for t in (1., 1.067):
            identity.observe([candidate("Left", .46), candidate("Right", .54)], t)
        result = identity.observe([candidate("Right", .51), candidate("Left", .49)], 1.133)
        self.assertEqual(len(result), 2)

    def test_one_fast_jump_restarts_confirmation_on_next_frame(self):
        identity = HandIdentity()
        for t in (1., 1.067):
            identity.observe([candidate("Left", .2), candidate("Right", .82)], t)
        changed = [candidate("Left", .42), candidate("Right", .82)]
        self.assertEqual([s for s, *_ in identity.observe(changed, 1.133)], ["Right"])
        self.assertEqual(len(identity.observe(changed, 1.20)), 2)

    def test_no_extra_landmark_or_crop_pass(self):
        import numpy as np
        tracker = ZooTracker.__new__(ZooTracker)
        tracker.palm = Mock()
        tracker.hand = Mock()
        tracker.palm.infer.return_value = [np.array([0, 0, 10, 10])] * 4
        tracker.hand.infer.return_value = None
        self.assertEqual(tracker.detect(np.zeros((20, 20, 3), dtype=np.uint8)), [])
        self.assertEqual(tracker.hand.infer.call_count, 2)
        self.assertEqual(tracker.palm.infer.call_count, 1)
