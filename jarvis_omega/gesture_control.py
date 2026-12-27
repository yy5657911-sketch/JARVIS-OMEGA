"""Live previews are disabled for this release. Retain Guardian checks for offline testing."""

import re
import subprocess
from pathlib import Path
from threading import Lock, Thread

from .guardian import Guardian, Origin
from .content_policy import command_text
from .verified_v2 import check_path, RUNTIME, verify

from .storage import local_state_directory


LIVE_GESTURES_ENABLED = False


def gesture_directory():
    path = local_state_directory() / "gesture"
    if path.resolve() != path:
        raise ValueError("The local gesture directory is redirected.")
    return path


def gesture_command(text):
    if not command_text(text):
        return None
    text = re.sub(r"^\s*(?:(?:hey[,\s]+)?jarvis[,.\s]+|please\s+)+", "", text, flags=re.I)
    text = text.lower().strip().rstrip(".!?").strip()
    if text in {"open v2 preview", "start v2 preview", "open gesture v2", "/v2"}:
        return "v2"
    if text in {"enable gesture control", "start gesture control", "start gesture preview",
                "open gesture preview", "turn on gesture control"}:
        return "preview"
    if text in {"disable gesture control", "stop gesture control", "stop gesture preview",
                "turn off gesture control"}:
        return "stop"
    return None


class GestureProcess:
    def __init__(self, preview_only=True, *, guardian=None):
        self.guardian = guardian or Guardian()
        self.guardian.on_stop(self.stop)
        self.lock = Lock()
        self.process = None
        self.closed = False
        self.preview_only = True

    def handle(self, command, confirm=None, *, origin=Origin.TYPED, epoch=None):
        try:
            if command in {"preview", "v2"}:
                return self.start(command, confirm, origin=origin, epoch=epoch)
            if command == "stop":
                return self.stop()
            raise ValueError("Unknown gesture command.")
        except (OSError, ValueError) as error:
            return f"Sir, {error}"

    def start(self, command="preview", confirm=None, *, origin=Origin.TYPED, epoch=None):
        if command not in {"preview", "v2"}:
            raise ValueError("Unknown camera mode.")
        if not LIVE_GESTURES_ENABLED:
            return "Live gesture tracking is disabled in this release. See DEPENDENCIES.md."
        v2 = command == "v2"
        label = "verified Gesture Engine V2" if v2 else "legacy gesture"
        return self.guardian.run("v2" if v2 else "camera", lambda: self._launch(v2),
                                 origin=origin, confirm=confirm, epoch=epoch,
                                 description=f"Open the {label} webcam preview? No recording or input actions.")

    def _launch(self, v2):
        from .guardian import require_native
        require_native("v2" if v2 else "camera")
        with self.lock:
            if self.closed:
                return "Sir, JARVIS is closing."
            if self.process and self.process.poll() is None:
                return "Sir, the gesture window is already open."
            root = gesture_directory()
            interpreter = root / "venv" / "Scripts" / "python.exe"
            if not interpreter.is_file() or (not v2 and not (root / "hand_landmarker.task").is_file()):
                raise OSError("the local gesture environment is not ready.")
            check_path(interpreter)
            if v2:
                verify(root.parent / RUNTIME)
                args = [str(interpreter), "-I", "-B", str(Path(__file__).with_name("verified_v2.py").resolve()),
                        "--managed"]
            else:
                args = [str(interpreter), "-E", "-s", "-B", "-m", "jarvis_omega.gesture_app",
                        "--parent", "--auto-camera", "--preview-only"]
            self.process = subprocess.Popen(
                args, cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW)
            if v2:
                self.process.stdin.write(b"V")
                self.process.stdin.flush()
            return "Starting camera preview only, Sir. Mouse and volume actions are locked."

    @staticmethod
    def _ensure_exit(process):
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            if process.poll() is None:
                process.terminate()

    def stop(self, closing=False):
        with self.lock:
            if closing:
                self.closed = True
            process = self.process
            if not process or process.poll() is not None or process.stdin.closed:
                return "Sir, gesture control is already off."
            # EOF requests cooperative preview shutdown and camera release.
            try:
                process.stdin.close()
            finally:
                Thread(target=self._ensure_exit, args=(process,), daemon=True).start()
            return "Stopping gesture control and the camera, Sir."
