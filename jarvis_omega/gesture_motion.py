"""Adaptive cursor filtering and bounded, independently scheduled motion."""

import ctypes
import sys
from ctypes import wintypes
from math import dist
from threading import Event, Lock, Thread
from time import perf_counter as monotonic


def settling_time(displacement, interval):
    velocity = displacement / max(.004, interval)
    if displacement >= .012:
        return max(.007, min(.018, .020 - .012 * velocity))
    return max(.010, min(.030, .031 - .020 * velocity))


class Kalman:
    """Two constant-velocity Kalman filters with adaptive measurement noise."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.time = None
        self.axes = []

    def update(self, point, now, smoothing):
        if self.time is None or now - self.time > .24:
            self.time = now
            self.axes = [(value, 0., .0001, 0., .1) for value in point]
            return point
        dt = max(.004, now - self.time)
        self.time = now
        axes = []
        for sample, (position, velocity, pp, pv, vv) in zip(point, self.axes):
            residual = sample - (position + velocity * dt)
            noise = (.0015 + .003 * smoothing) ** 2
            process = .05 + min(8., abs(residual) * 120)
            pp += 2 * dt * pv + dt * dt * vv + process * dt**4 / 4
            pv += dt * vv + process * dt**3 / 2
            vv += process * dt**2
            kp, kv = pp / (pp + noise), pv / (pp + noise)
            estimate = position + dt * velocity + kp * residual
            estimate = min(max(position, sample), max(min(position, sample), estimate))
            axes.append((estimate, velocity + kv * residual, (1 - kp) * pp, (1 - kp) * pv, vv - kv * pv))
        self.axes = axes
        return tuple(axis[0] for axis in axes)


class CursorMotion:
    """Interpolate toward observed positions on a separate Windows cursor thread."""

    def __init__(self, move, hz=144):
        self.move, self.period = move, 1 / hz
        self.lock, self.changed, self.stop = Lock(), Event(), Event()
        self.segment = self.position = self.observation = None
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def cancel(self):
        with self.lock:
            self.segment = self.position = self.observation = None
            self.changed.clear()

    def close(self):
        self.cancel()
        self.stop.set()
        self.changed.set()

    def submit(self, point):
        now = monotonic()
        with self.lock:
            previous = self.observation
            start = self.position or point
            duration = .007
            if previous:
                old, then = previous
                dt = max(.004, now - then)
                displacement = dist(old, point)
                # Finish quickly on fast moves, allowing more settling when nearly still.
                duration = settling_time(displacement, dt)
                # Project along the observed velocity only while it advances toward
                # the target. The interpolation itself never passes the observation.
                if displacement > .003:
                    velocity = tuple((b - a) / dt for a, b in zip(old, point))
                    projected = tuple(a + v * min(dt, .012) for a, v in zip(start, velocity))
                    start = tuple(min(max(a, b), max(min(a, b), c))
                                  for a, b, c in zip(start, point, projected))
            self.observation = point, now
            self.segment = start, point, now, duration
            self.changed.set()

    def run(self):
        timer = CursorTimer()
        deadline = None
        try:
            while not self.stop.is_set():
                self.changed.wait()
                with self.lock:
                    if self.segment and not self.stop.is_set():
                        start, target, since, duration = self.segment
                        weight = min(1., (monotonic() - since) / duration)
                        point = tuple(a + (b - a) * weight for a, b in zip(start, target))
                        if point != self.position:
                            self.move(*point)
                            self.position = point
                        if weight == 1:
                            self.segment = None
                            self.changed.clear()
                    active = self.segment is not None
                if active:
                    now = monotonic()
                    deadline = max(now, deadline + self.period) if deadline is not None else now + self.period
                    timer.wait(deadline - now, self.stop)
                else:
                    deadline = None
        finally:
            timer.close()


class CursorTimer:
    """Per-thread high-resolution wait without changing Windows timer settings."""

    def __init__(self):
        self.handle = None
        if sys.platform != "win32":
            return
        kernel = ctypes.WinDLL("kernel32")
        create = kernel.CreateWaitableTimerExW
        create.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD)
        create.restype = wintypes.HANDLE
        self.handle = create(None, None, 2, 0x00100002)
        self.set_timer = kernel.SetWaitableTimer
        self.set_timer.argtypes = (wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong),
                                  wintypes.LONG, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL)
        self.wait_handle = kernel.WaitForSingleObject
        self.wait_handle.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        self.close_handle = kernel.CloseHandle
        self.close_handle.argtypes = (wintypes.HANDLE,)

    def wait(self, period, stop):
        due = ctypes.c_longlong(-round(period * 10_000_000))
        if self.handle and self.set_timer(self.handle, ctypes.byref(due), 0, None, None, False):
            self.wait_handle(self.handle, 30)
        else:
            stop.wait(period)

    def close(self):
        if self.handle:
            self.close_handle(self.handle)
