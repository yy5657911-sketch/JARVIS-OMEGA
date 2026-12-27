"""Bounded camera workers, with backend fallback and in-memory frame transport."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from queue import Empty, Full
import struct
import subprocess
import sys
from threading import Thread
from time import monotonic


FRAME_BYTES = len(b"P6\n480 360\n255\n") + 480 * 360 * 3
BACKENDS = (("DSHOW", "DirectShow"), ("MSMF", "Media Foundation"))
LIVE_BACKENDS = (("NATIVE", "Native Media Foundation MJPG"), *BACKENDS)


@dataclass(frozen=True)
class CameraFrame:
    timestamp: float
    points: list | None
    image: bytes
    fps: float = 0.0
    inference_ms: float = 0.0
    dropped: int = 0
    dark: bool = False
    hands: list | None = None
    tracking_fps: float = 0.
    candidates: int = 0
    dim: bool = False
    visible: list | None = None
    diagnostics: list | None = None
    rejected: list | None = None
    pose_ms: float = 0.
    pose_status: str = ""
    hand_only_count: int | None = None
    preview_sides: list | None = None
    strategy: str = ""


def read_packet(stream):
    prefix = stream.read(8)
    if not prefix:
        return None
    if len(prefix) != 8:
        raise ValueError("incomplete camera packet")
    header_size, payload_size = struct.unpack("<II", prefix)
    if not 0 < header_size <= 4096 or payload_size not in (0, FRAME_BYTES):
        raise ValueError("invalid camera packet size")
    header, payload = stream.read(header_size), stream.read(payload_size)
    if len(header) != header_size or len(payload) != payload_size:
        raise ValueError("incomplete camera frame")
    kind, data = json.loads(header)
    if kind == "frame":
        timestamp, landmarks, fps, inference_ms, dropped, *health = data
        return kind, CameraFrame(timestamp, landmarks, payload, fps, inference_ms, dropped, *health)
    if kind in {"stage", "error"} and not payload_size and isinstance(data, str):
        return kind, data
    raise ValueError("invalid camera packet")


@dataclass
class CameraState:
    stage: str = "starting the worker"
    last_frame: float | None = None
    error: str | None = None
    eof: bool = False
    dark_since: float | None = None


def ingest(stream, state, frames, statuses, label, clock=monotonic):
    try:
        with stream:
            while (packet := read_packet(stream)) is not None:
                kind, data = packet
                if kind == "frame":
                    state.last_frame = clock()
                    if not data.dark:
                        state.dark_since = None
                    elif state.dark_since is None:
                        state.dark_since = state.last_frame
                    try:
                        frames.put_nowait(data)
                    except Full:
                        try:
                            frames.get_nowait()
                        except Empty:
                            pass
                        frames.put_nowait(data)
                elif kind == "stage":
                    state.stage = data
                    statuses.put(f"{label}: {data}…")
                else:
                    state.error = data
                    return
    except (OSError, ValueError, TypeError) as error:
        state.error = str(error)
    finally:
        state.eof = True


def worker_problem(state, elapsed, now, startup=8.0, stall=2.0):
    if state.error:
        return state.error
    if state.eof:
        return f"the worker exited while {state.stage}"
    if state.last_frame is None and elapsed >= startup:
        return f"timed out while {state.stage}"
    if state.last_frame is not None and now - state.last_frame >= stall:
        return "live frames stopped arriving"
    return None


def dispose(process):
    try:
        process.stdin.close()  # Cooperative shutdown requests camera.release().
    except OSError:
        pass
    try:
        process.wait(timeout=0.45)
    except subprocess.TimeoutExpired:
        process.kill()  # A wedged driver call cannot be cancelled from Python.
        process.wait(timeout=2)


def supervise(frames, statuses, errors, stop, backends=BACKENDS, camera_args=(), recover=False):
    failures = []
    for index, (backend, label) in enumerate(backends * (2 if recover else 1)):
        if stop.is_set():
            return
        state = CameraState()
        statuses.put(f"{label}: starting preview…")
        process = None
        try:
            environment = os.environ.copy()
            if backend == "MSMF":
                environment["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
            process = subprocess.Popen(
                [sys.executable, "-E", "-s", "-B", "-m", "jarvis_omega.gesture_camera", "--backend", backend, *camera_args],
                cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=environment,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            Thread(target=ingest, args=(process.stdout, state, frames, statuses, label), daemon=True).start()
            started = monotonic()
            while not stop.wait(0.04):
                now = monotonic()
                problem = worker_problem(state, now - started, now)
                if state.dark_since is not None and now - state.dark_since >= 1.5:
                    problem = "the webcam returned black frames"
                if problem:
                    failures.append(f"{label}: {problem}.")
                    break
        except (OSError, ValueError) as error:
            failures.append(f"{label}: {error}.")
        finally:
            if process is not None:
                try:
                    dispose(process)
                except (OSError, subprocess.TimeoutExpired) as error:
                    failures.append(f"{label} cleanup: {error}.")
                    break
        if recover and not stop.is_set():
            statuses.put("Recovering camera. Mouse control is off.")
            if index == len(backends) - 1 and stop.wait(.3):
                return
    if failures and not stop.is_set():
        errors.put(" ".join(failures) + " Try again after closing other camera apps or checking Windows camera privacy settings.")
