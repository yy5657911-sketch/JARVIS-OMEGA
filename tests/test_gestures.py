import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from jarvis_omega.gesture_control import GestureProcess, gesture_command
from jarvis_omega.gestures import Calibration, GestureController, Mapping, Pose, classify
from jarvis_omega.gesture_camera import LatestCapture
from jarvis_omega.gesture_app import Mouse
from jarvis_omega.gesture_motion import settling_time


class CursorTimingTests(unittest.TestCase):
    def test_fast_motion_settles_earlier_than_small_adjustments(self):
        self.assertLess(settling_time(.06, .066), settling_time(.002, .066))
        self.assertGreaterEqual(settling_time(.15, .03), .007)


class GestureTests(unittest.TestCase):
    def setUp(self):
        self.time = 20.0
        self.mouse = Mock()
        self.control = GestureController(self.mouse, lambda: self.time)

    def pose(self, kind, advance=0, x=.5, y=.5):
        self.time += advance
        self.control.update(Pose(kind, x, y) if kind else None)

    def ready(self):
        self.control.arm(True)
        self.pose("neutral")
        self.pose("neutral", .21)

    def test_preview_never_emits_input(self):
        for kind in ("point", "left", "right", "double", "scroll", "volume"):
            self.pose(kind, .8)
            self.pose(kind, .8, x=.7, y=.2)
        self.mouse.assert_not_called()
        self.assertEqual(self.mouse.mock_calls, [])

    def test_clicks_need_neutral_arm_dwell_and_release(self):
        self.control.arm(True)
        self.pose("left")
        self.pose("left", .75)
        self.pose("point", .05)
        self.pose("point", .04)
        self.mouse.left_down.assert_not_called()
        self.mouse.click.assert_not_called()
        self.pose("point", .21)
        self.pose("left", .05)
        self.pose("point", .05)
        self.pose("point", .04)
        self.mouse.click.assert_not_called()
        for index, kind in enumerate(("left", "right", "double"), 1):
            self.pose(kind, .40)
            self.pose("point", .20)
            self.assertEqual(self.mouse.click.call_count, index - 1)
            self.pose("point", .04)
            self.mouse.click.assert_called_with(kind)
            self.assertEqual(self.mouse.click.call_count, index)

    def test_drag_releases_on_loss_late_frame_or_disarm(self):
        for end in ("loss", "watchdog", "disarm", "release"):
            self.mouse.reset_mock()
            self.ready()
            self.pose("left", .05)
            self.pose("left", .66)
            self.pose("left", .04, x=.55)
            self.mouse.left_down.assert_called_once()
            if end == "loss":
                self.pose(None)
            elif end == "watchdog":
                self.time += .25
                self.control.watchdog()
            elif end == "disarm":
                self.control.arm(False)
            else:
                self.pose("point", .04)
                self.pose("point", .04)
            self.mouse.left_up.assert_called_once()
            self.mouse.click.assert_not_called()

    def test_lost_pinch_is_never_a_click(self):
        self.ready()
        self.pose("left", .05)
        self.pose(None, .2)
        self.pose("point", .05)
        self.mouse.click.assert_not_called()

    def test_cursor_smoothing_and_sensitivity(self):
        self.ready()
        self.control.smoothing = .75
        self.control.sensitivity = 1.4
        self.pose("point", .05, x=.5)
        self.pose("point", .04, x=.7)
        x, y = self.mouse.move.call_args.args
        self.assertGreater(x, .5)
        self.assertLess(x, .9)
        self.assertEqual(y, .5)

    def test_scroll_and_volume_are_distinct_and_require_dwell(self):
        self.ready()
        self.pose("scroll", .10, y=.6)
        self.pose("scroll", .15, y=.4)
        self.mouse.scroll.assert_not_called()
        self.pose("scroll", .12, y=.4)
        self.mouse.scroll.assert_called_once_with(2)
        self.pose("volume", .30, y=.4)
        self.pose("volume", .4, y=.7)
        self.mouse.volume.assert_not_called()
        self.pose("volume", .26, y=.7)
        self.mouse.volume.assert_called_once_with(-5)

    def test_classifier_separates_finger_and_pinch_geometry(self):
        points = [(0.50, 0.65)] * 21
        points[0], points[5], points[17] = (.50, .8), (.42, .61), (.62, .61)
        points[4], points[6], points[8] = (.35, .6), (.41, .47), (.41, .30)
        self.assertEqual(classify(points).kind, "point")
        points[4] = (.415, .30)
        self.assertEqual(classify(points).kind, "left")
        points[4] = (.475, .30)
        self.assertEqual(classify(points).kind, "point")
        self.assertEqual(classify(points, "left").kind, "left")
        points[4] = (float("nan"), .30)
        self.assertIsNone(classify(points))

    def test_calibrated_corners_map_across_entire_screen(self):
        calibration = Calibration()
        self.assertIsNone(calibration.sample(Pose("point", .25, .2), 0))
        self.assertIsNone(calibration.sample(Pose("point", .25, .2), .7))
        self.assertIsNone(calibration.sample(Pose("point", .25, .2), 1.5))
        self.assertIsNone(calibration.sample(Pose("point", .8, .75), 2))
        mapping = calibration.sample(Pose("point", .8, .75), 2.7)
        self.assertEqual(mapping.cursor(.25, .2, 1), (0, 0))
        self.assertEqual(mapping.cursor(.8, .75, 1), (1, 1))
        with self.assertRaises(ValueError):
            Mapping.calibrated((.4, .4), (.41, .42))

    def test_latest_capture_skips_older_frames(self):
        capture = LatestCapture()
        capture.push(2, "old")
        capture.push(2.04, "new")
        sequence, timestamp, frame, fps = capture.take(0)
        self.assertEqual((sequence, timestamp, frame), (2, 2.04, "new"))
        self.assertAlmostEqual(fps, 25)

    def test_low_fps_path_moves_but_never_clicks(self):
        self.control.arm(True)
        self.control.update(Pose("point", .5, .5), motion_only=True)
        self.control.update(Pose("left", .5, .5), motion_only=True)
        self.mouse.move.assert_called_once()
        self.mouse.click.assert_not_called()
        self.mouse.left_down.assert_not_called()

    @patch("jarvis_omega.gesture_app.require_native")
    def test_double_click_is_batched_and_partial_send_releases_button(self, simulated_policy):
        mouse = Mouse.__new__(Mouse)
        mouse.send = Mock(return_value=4)
        mouse.event = Mock()
        mouse.click("double")
        self.assertEqual([item.mouse.flags for item in mouse.send.call_args.args[1]], [2, 4, 2, 4])
        mouse.send.return_value = 1
        with self.assertRaises(OSError):
            mouse.click("right")
        mouse.event.assert_called_once_with(0x0010, 0, 0, 0, 0)


class GestureCommandTests(unittest.TestCase):
    def test_exact_local_voice_commands(self):
        self.assertEqual(gesture_command("Hey, Jarvis. enable gesture control."), "preview")
        self.assertEqual(gesture_command("Jarvis, enable gesture control."), "preview")
        self.assertEqual(gesture_command("Disable gesture control!"), "stop")
        self.assertIsNone(gesture_command("How do I enable gesture control?"))

    @unittest.skipUnless(sys.platform == "win32", "Windows child flags")
    def test_release_blocks_both_previews_before_confirmation(self):
        manager = GestureProcess()
        confirm = Mock(return_value=True)
        with patch.object(manager, "_launch") as launch:
            for text in ("start gesture preview", "/v2"):
                result = manager.handle(gesture_command(text), confirm)
                self.assertIn("disabled", result)
            confirm.assert_not_called()
            launch.assert_not_called()

    @patch("jarvis_omega.gesture_control.LIVE_GESTURES_ENABLED", True)
    def test_start_only_previews_and_stop_closes_parent_pipe(self):
        child = Mock()
        child.poll.return_value = None
        child.stdin.closed = False
        manager = GestureProcess()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            interpreter = root / "venv" / "Scripts" / "python.exe"
            interpreter.parent.mkdir(parents=True)
            interpreter.touch()
            (root / "hand_landmarker.task").touch()
            with patch("jarvis_omega.gesture_control.gesture_directory", return_value=root), patch(
                    "jarvis_omega.gesture_control.subprocess.Popen", return_value=child) as launch:
                manager.handle("preview", lambda _: False)
                launch.assert_not_called()
                self.assertIn("preview only", manager.handle("preview", lambda _: True))
                self.assertEqual(launch.call_args.args[0][1:],
                                 ["-E", "-s", "-B", "-m", "jarvis_omega.gesture_app", "--parent",
                                  "--auto-camera", "--preview-only"])
                manager.handle("preview", lambda _: True)
                launch.assert_called_once()
                manager.stop(closing=True)
                child.stdin.close.assert_called_once()
                self.assertIn("closing", manager.handle("preview", lambda _: True))
