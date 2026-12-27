"""Managed, preview-only V2 bridge. Run the child with Python -I -B."""
from hashlib import file_digest, sha256
import os
from pathlib import Path, PurePosixPath
import stat
import sys
from zipfile import ZipFile

ARCHIVE = "verified_user_preferred_20261212_172123.zip"
ARCHIVE_SHA = "35e754c48071eae11b64b56deeeb1ff191d5dc46e00fd46b0872574bf4d8297e"
MANIFEST_SHA = "b90a1802bf26440cc83ce09102c6cfe1818e6fc84f1c57b309a2a7b0637d8738"
RUNTIME = "V2_verified_6adbc50"


def check_path(path):
    if not path.is_absolute() or path.drive.startswith("\\\\") or ".." in path.parts:
        raise ValueError("A local absolute runtime path is required.")
    for part in (path, *path.parents):
        if part.is_symlink() or (getattr(part.lstat(), "st_file_attributes", 0)
                                 & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError("Redirected V2 path.")
    return path


def selected(data):
    if sha256(data).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unrecognized V2 file list.")
    files = {}
    for line in data.decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if (name in {"gesture_engine_v2.py", "gesture_v2_zoo.py"} or
                name.startswith(("directml/onnxruntime/", "zoo/", "jarvis_omega/"))):
            if PurePosixPath(name).is_absolute() or ".." in name or ":" in name or "\\" in name:
                raise ValueError("Unexpected runtime filename.")
            files[name] = digest
    return files


def verify(root):
    check_path(root)
    manifest = check_path(root / "FILES.sha256")
    expected = selected(manifest.read_bytes())
    seen = set()
    for path in root.rglob("*"):
        check_path(path)
        if path.is_dir() or path == manifest:
            continue
        name = path.relative_to(root).as_posix()
        if name not in expected or path.stat().st_nlink != 1:
            raise ValueError("Unexpected runtime file or link.")
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected[name]:
                raise ValueError("V2 file failed the integrity check.")
        seen.add(name)
    if seen != expected.keys():
        raise ValueError("Incomplete V2 runtime.")
    return len(seen)


def stage(base):
    """Explicit, one-time local copy. Never run this implicitly at startup."""
    archive = check_path(base / "V2_backups" / ARCHIVE)
    root = base / RUNTIME
    if root.exists():
        return verify(root)
    with archive.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("V2 archive hash mismatch.")
        f.seek(0)
        with ZipFile(f) as z:
            data = z.read("FILES.sha256")
            files = selected(data)
            root.mkdir()
            check_path(root)
            for name, digest in files.items():
                blob = z.read(name)
                if sha256(blob).hexdigest() != digest:
                    raise ValueError("Corrupt V2 asset.")
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                check_path(path.parent)
                with path.open("xb") as out:
                    out.write(blob)
            with (root / "FILES.sha256").open("xb") as out:
                out.write(data)
    return verify(root)


def parent_present():
    """Poll the inherited pipe without locking stdin during OpenCV imports."""
    import ctypes as c
    from ctypes import wintypes as w
    import msvcrt
    peek = c.windll.kernel32.PeekNamedPipe
    peek.argtypes = (w.HANDLE, c.c_void_p, w.DWORD, c.POINTER(w.DWORD),
                     c.POINTER(w.DWORD), c.POINTER(w.DWORD))
    peek.restype = w.BOOL
    available = w.DWORD()
    try:
        handle = msvcrt.get_osfhandle(0)
        return bool(peek(handle, None, 0, None, c.byref(available), None)) and not available.value
    except OSError:
        return False


def run(root, *, check=False):
    count = verify(root)
    sys.path[:0] = [str(root), str(root / "directml")]
    import gesture_engine_v2 as engine
    from gesture_v2_zoo import ZooTracker
    if check:
        import numpy as np
        model = ZooTracker(root / "zoo", "DmlExecutionProvider", 0)
        result = model.detect(np.zeros((240, 320, 3), dtype=np.uint8))
        print(count, "verified V2 files. Blank input detections", len(result))
        return
    if sys.stdin is None or sys.stdin.isatty() or os.read(0, 1) != b"V":
        raise SystemExit("A managed camera request is required.")
    import tkinter as tk
    from types import SimpleNamespace
    original = engine.start

    def managed_start(options):
        window = tk._default_root
        if window is None or not parent_present():
            raise SystemExit(0)
        results, stopped, status, workers = original(options)

        def check_parent():
            if not parent_present():
                stopped.set()
                window.destroy()
            else:
                window.after(30, check_parent)

        window.after(30, check_parent)
        return results, stopped, status, workers

    engine.start = managed_start
    engine.preview(SimpleNamespace(device=0, mode_index=5, input_width=320, detector="zoo",
                                   zoo_dir=root / "zoo", provider="DmlExecutionProvider",
                                   provider_device=0, model="unused"))


if __name__ == "__main__":
    if not sys.flags.isolated or not sys.dont_write_bytecode or sys.argv[1:] not in (["--check"], ["--managed"]):
        raise SystemExit("Use the Guardian launcher.")
    if sys.argv[1] == "--managed":
        raise SystemExit("Live gesture tracking is disabled in this release. See DEPENDENCIES.md.")
    run(Path(os.environ["LOCALAPPDATA"]) / "JARVIS Omega Community" / RUNTIME, check=sys.argv[1] == "--check")
