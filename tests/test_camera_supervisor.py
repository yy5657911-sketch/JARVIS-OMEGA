from io import BytesIO
import json
from queue import Queue
import struct
import subprocess
import sys
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch

from jarvis_omega.camera_supervisor import (
    FRAME_BYTES, CameraFrame, CameraState, dispose, ingest, read_packet, supervise, worker_problem,
)
from jarvis_omega.gesture_app import register_stop_key
from jarvis_omega.gesture_object import GestureObject


def packet(kind, value, payload=b""):
    header = json.dumps([kind, value]).encode()
    return struct.pack("<II", len(header), len(payload)) + header + payload


class CameraSupervisorTests(unittest.TestCase):
    def test_two_hand_object_zooms_and_reanchors_after_tracking_loss(self):
        def pinched(x):
            points = [(x, .5)] * 21
            points[5], points[17] = (x - .04, .55), (x + .04, .55)
            return points

        shape = GestureObject()
        shape.update({"Left": pinched(.35), "Right": pinched(.65)})
        shape.update({"Left": pinched(.25), "Right": pinched(.75)})
        self.assertGreater(shape.scale, 1.5)
        self.assertEqual(len(shape.project()), 8)
        shape.update({})
        previous = shape.scale
        shape.update({"Left": pinched(.25), "Right": pinched(.75)})
        self.assertEqual(shape.scale, previous)

    def test_two_hands_and_tracker_rate_survive_camera_transport(self):
        hands = [[side, [[.1, .2, -.03]] * 21] for side in ("Left", "Right")]
        _, frame = read_packet(BytesIO(packet("frame", [1, None, 29, 14, 0, False, hands, 28])))
        self.assertEqual(sum(len(points) for _, points in frame.hands), 42)
        self.assertEqual(frame.tracking_fps, 28)

    def test_reports_black_frames_through_the_worker_protocol(self):
        stream = BytesIO(packet("frame", [10, None, 7.5, 0, 0, True]))
        state, frames = CameraState(), Queue()
        ingest(stream, state, frames, Queue(), "DirectShow", clock=lambda: 10)
        self.assertTrue(frames.get_nowait().dark)
        self.assertEqual(state.dark_since, 10)

    def test_stop_key_uses_first_available_global_shortcut(self):
        register = Mock(side_effect=[False, True])
        self.assertEqual(register_stop_key(register, 1), "Ctrl+Alt+F9")
        self.assertEqual([call.args[-1] for call in register.call_args_list], [0x79, 0x78])
        self.assertIsNone(register_stop_key(Mock(return_value=False), 1))

    def test_protocol_rejects_oversized_and_truncated_frames(self):
        for content in (b"a", struct.pack("<II", 9000, 0), packet("frame", [1, None], b"x")):
            with self.subTest(content=content), self.assertRaises(ValueError):
                read_packet(BytesIO(content))

    def test_keeps_only_latest_frame_and_reports_stage(self):
        image = bytes(FRAME_BYTES)
        stream = BytesIO(packet("stage", "opening webcam 0") +
                         packet("frame", [10, None, 30, 10, 0], image) +
                         packet("frame", [11, None, 30, 10, 1]))
        state, frames, statuses = CameraState(), Queue(maxsize=1), Queue()
        ingest(stream, state, frames, statuses, "DirectShow", clock=lambda: 11)
        self.assertEqual(frames.get_nowait(), CameraFrame(11, None, b"", 30, 10, 1))
        self.assertEqual(state.last_frame, 11)
        self.assertTrue(state.eof)
        self.assertIn("opening webcam 0", statuses.get_nowait())

    def test_startup_and_frame_timeouts_are_distinct(self):
        state = CameraState(stage="opening webcam 0")
        self.assertIsNone(worker_problem(state, 7.9, 20))
        self.assertEqual(worker_problem(state, 8, 20), "timed out while opening webcam 0")
        state.last_frame = 19
        self.assertIsNone(worker_problem(state, 9, 20))
        self.assertEqual(worker_problem(state, 9, 21), "live frames stopped arriving")

    def test_cleanup_only_kills_a_stuck_worker(self):
        process = Mock()
        dispose(process)
        process.stdin.close.assert_called_once()
        process.kill.assert_not_called()
        stuck = Mock()
        stuck.wait.side_effect = [subprocess.TimeoutExpired("camera", .45), 0]
        dispose(stuck)
        stuck.stdin.close.assert_called_once()
        stuck.kill.assert_called_once()

    def test_failed_backend_is_cleaned_before_fallback(self):
        first, second = Mock(), Mock()
        first.stdout = BytesIO(packet("error", "permission denied"))
        second.stdout = BytesIO(packet("error", "could not open webcam"))
        timeline = []
        first.wait.side_effect = lambda **_: timeline.append("cleaned first")
        second.wait.side_effect = lambda **_: timeline.append("cleaned second")

        def launch(arguments, **_):
            backend = arguments[-1]
            timeline.append(backend)
            return first if backend == "DSHOW" else second

        errors = Queue()
        with patch("jarvis_omega.camera_supervisor.subprocess.Popen", side_effect=launch):
            supervise(Queue(maxsize=1), Queue(), errors, Event())
        self.assertEqual(timeline, ["DSHOW", "cleaned first", "MSMF", "cleaned second"])
        problem = errors.get_nowait()
        self.assertIn("DirectShow: permission denied", problem)
        self.assertIn("Media Foundation: could not open webcam", problem)

    @unittest.skipUnless(sys.platform == "win32", "Windows named pipe")
    def test_control_pipe_allows_startup_then_stops_on_eof(self):
        script = (
            "from threading import Event, Thread\n"
            "from jarvis_omega.camera_control_pipe import watch_control_pipe\n"
            "stop = Event()\n"
            "Thread(target=watch_control_pipe, args=(stop, stop), daemon=True).start()\n"
            "assert not stop.wait(.08)\n"
            "print('ready', flush=True)\n"
            "assert stop.wait(3)\n"
        )
        child = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
        output = Queue()
        try:
            Thread(target=lambda: output.put(child.stdout.readline()), daemon=True).start()
            self.assertEqual(output.get(timeout=4).strip(), b"ready")
            child.stdin.close()
            self.assertEqual(child.wait(timeout=3), 0)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=2)
            child.stdin.close()
            child.stdout.close()
