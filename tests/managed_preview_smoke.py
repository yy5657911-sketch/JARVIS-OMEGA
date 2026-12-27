"""Windows-only GUI smoke check. The real V2 camera and tracker are never started."""
import importlib.util
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

BRIDGE = Path(__file__).resolve().parents[1] / "jarvis_omega" / "verified_v2.py"


def preview_fixture():
    import tkinter as tk
    spec = importlib.util.spec_from_file_location("bridge", BRIDGE)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    root = Path(os.environ["LOCALAPPDATA"]) / "JARVIS Omega Community" / bridge.RUNTIME
    bridge.verify(root)
    sys.path.insert(0, str(root))
    import gesture_engine_v2 as engine

    assert Path(engine.__file__).resolve() == root / "gesture_engine_v2.py"
    real_window = tk.Tk
    stopped = Event()

    def window():
        ui = real_window()
        ui.withdraw()
        ui.after(5000, ui.destroy)
        return ui

    def fixture(options):
        assert options.detector == "zoo" and options.input_width == 320
        assert options.provider == "DmlExecutionProvider" and options.provider_device == 0
        assert options.mode_index == 5 and options.zoo_dir == root / "zoo"
        tk._default_root.after(100, lambda: print("READY", flush=True))
        return SimpleNamespace(after=lambda _: None), stopped, {}, ()

    with patch.object(tk, "Tk", window), patch.object(engine, "start", fixture):
        bridge.run(root)
    assert stopped.is_set(), "Managed preview failed to stop on parent disconnect"


def check():
    child = subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--fixture"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    received = Queue()

    def read():
        for line in child.stdout:
            received.put(line.strip())
        received.put(None)

    try:
        Thread(target=read, daemon=True).start()
        child.stdin.write(b"V")
        child.stdin.flush()
        assert received.get(timeout=25) == b"READY", "Preview failed to initialize"
        child.stdin.close()
        assert child.wait(timeout=4) == 0
        print("Managed V2 hidden preview stopped on pipe close. No camera, microphone or output actions.")
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=3)
        child.stdin.close()
        child.stdout.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--fixture"]:
        preview_fixture()
    else:
        check()
