"""Measure fresh webcam frames without recording or enabling mouse input."""

import argparse
from dataclasses import dataclass
from queue import Empty, Queue
from statistics import median, pstdev
from threading import Event, Thread
from time import perf_counter as monotonic

from .camera_supervisor import LIVE_BACKENDS as BACKENDS, supervise
from .gestures import benchmark_filters, choose_filter


@dataclass(frozen=True)
class Result:
    samples: int
    fps: float
    latency_ms: float
    tracking_ms: float
    jitter_ms: float
    dropped: int
    dark: int
    tracking_fps: float
    single_frames: int
    dual_frames: int
    candidate_frames: int
    low_light_frames: int
    camera_fps: float
    visible_single_frames: int
    visible_dual_frames: int
    reasons: dict
    hand_only_counts: dict
    pose_statuses: dict
    pose_ms: float
    strategies: dict


def measure(backend, camera_args, duration=4, cancelled=None):
    frames, statuses, errors = Queue(maxsize=1), Queue(), Queue()
    stop = Event()
    worker = Thread(target=supervise, args=(frames, statuses, errors, stop, (backend,), camera_args))
    worker.start()
    times, ages, tracking, tracking_rates, camera_rates = [], [], [], [], []
    single = dual = candidates = low_light = visible_single = visible_dual = 0
    reasons, hand_only, pose_statuses, strategies = {}, {}, {}, {}
    pose_times = []
    dark = dropped = 0
    deadline = monotonic() + 12
    try:
        while monotonic() < deadline:
            if cancelled is not None and cancelled.is_set():
                break
            try:
                frame = frames.get(timeout=.15)
            except Empty:
                if not worker.is_alive():
                    break
                continue
            if not times:
                deadline = monotonic() + duration
            times.append(frame.timestamp)
            ages.append((monotonic() - frame.timestamp) * 1000)
            tracking.append(frame.inference_ms)
            tracking_rates.append(frame.tracking_fps)
            if not frame.dark and frame.fps > 0:
                camera_rates.append(frame.fps)
            single += len(frame.hands or ()) == 1
            dual += len(frame.hands or ()) == 2
            visible_single += len(frame.visible or ()) == 1
            visible_dual += len(frame.visible or ()) == 2
            for _, _, reason in frame.diagnostics or ():
                reasons[reason] = reasons.get(reason, 0) + 1
            if frame.hand_only_count is not None:
                hand_only[frame.hand_only_count] = hand_only.get(frame.hand_only_count, 0) + 1
            if frame.pose_status:
                pose_statuses[frame.pose_status] = pose_statuses.get(frame.pose_status, 0) + 1
            if frame.strategy:
                strategies[frame.strategy] = strategies.get(frame.strategy, 0) + 1
            if frame.pose_ms > 0:
                pose_times.append(frame.pose_ms)
            candidates += frame.candidates > 0
            low_light += frame.dim
            dark += frame.dark
            dropped = frame.dropped
    finally:
        stop.set()
        worker.join()
    if len(times) < 2:
        return None
    intervals = [(b - a) * 1000 for a, b in zip(times, times[1:])]
    return Result(len(times), (len(times) - 1) / (times[-1] - times[0]), median(ages),
                  median(tracking), pstdev(intervals), dropped, dark, median(tracking_rates), single, dual,
                  candidates, low_light, median(camera_rates) if camera_rates else 0.,
                  visible_single, visible_dual, reasons, hand_only, pose_statuses,
                  median(pose_times) if pose_times else 0., strategies)


def benchmark(camera_args, cancelled=None):
    results = [(b, measure(b, camera_args, cancelled=cancelled)) for b in BACKENDS
               if cancelled is None or not cancelled.is_set()]
    usable = [(b, r) for b, r in results if r and r.samples >= 4 and not r.dark]
    if not usable:
        return BACKENDS, results
    selected, _ = max(usable, key=lambda entry: entry[1].fps / (
        1 + (entry[1].jitter_ms + entry[1].latency_ms) / 100 + entry[1].dropped / 50))
    return (selected, *(b for b in BACKENDS if b != selected)), results


def camera_options(parser):
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--resolution", choices=("320x240", "640x480", "1280x720", "1920x1080"), default="640x480")
    parser.add_argument("--rate", type=int, choices=(30, 60, 120, 240), default=30)
    parser.add_argument("--hands", type=int, choices=(1, 2), default=2)
    parser.add_argument("--profile", choices=("balanced", "high", "ultra"), default="balanced")
    parser.add_argument("--confidence", type=float, default=.58)
    parser.add_argument("--sensitivity", type=float, default=.5)


def camera_arguments(args):
    width, height = args.resolution.split("x")
    return ("--device", str(args.device), "--width", width, "--height", height, "--rate", str(args.rate),
            "--hands", str(args.hands), "--profile", args.profile, "--confidence", str(args.confidence),
            "--sensitivity", str(args.sensitivity))


def main():
    parser = argparse.ArgumentParser()
    camera_options(parser)
    options = parser.parse_args()
    ranked, results = benchmark(camera_arguments(options))
    for (_, label), result in results:
        print(label, result, flush=True)
    print("Preferred backend", ranked[0][1])
    for backend, result in results:
        if backend == ranked[0] and result:
            print("Filter RMS hold, RMS sweep, outliers", benchmark_filters(result.fps))
            print("Selected filter", choose_filter(result.fps)[0])


if __name__ == "__main__":
    raise SystemExit("Live gesture tracking is disabled in this release. See DEPENDENCIES.md.")
