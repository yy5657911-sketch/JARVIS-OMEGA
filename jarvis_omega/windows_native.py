"""Fixed Windows executables and native desktop APIs. No command shell."""

import ctypes as c
from ctypes import wintypes as w
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
import platform
import struct
import subprocess
from uuid import UUID, uuid4

from .storage import UnsafeStorage, local_state_directory
from .guardian import require_native


def api(dll, name, result, *arguments):
    call = getattr(dll, name)
    call.restype, call.argtypes = result, arguments
    return call


@contextmanager
def single_instance(name):
    if os.name != "nt":
        yield True
        return
    kernel = c.WinDLL("kernel32", use_last_error=True)
    c.set_last_error(0)
    handle = api(kernel, "CreateMutexW", w.HANDLE, c.c_void_p, w.BOOL, w.LPCWSTR)(
        None, False, "Local\\JARVIS.Omega." + name)
    error = c.get_last_error()
    if not handle:
        raise c.WinError(error)
    try:
        yield error != 183
    finally:
        api(kernel, "CloseHandle", w.BOOL, w.HANDLE)(handle)


class PowerStatus(c.Structure):
    _fields_ = [("ac", c.c_ubyte), ("flag", c.c_ubyte), ("level", c.c_ubyte),
                ("saving", c.c_ubyte), ("remaining", w.DWORD), ("full", w.DWORD)]


class MemoryStatus(c.Structure):
    _fields_ = [("length", w.DWORD), ("load", w.DWORD)] + [
        (name, c.c_ulonglong) for name in (
            "total", "available", "page_total", "page_available", "virtual_total",
            "virtual_available", "virtual_extended")]


def guid(value):
    return (c.c_ubyte * 16).from_buffer_copy(UUID(value).bytes_le)


def check_hresult(result):
    if result < 0:
        raise OSError(f"Windows audio API returned 0x{result & 0xffffffff:08X}.")


def method(pointer, slot, result, *arguments):
    table = c.cast(pointer, c.POINTER(c.POINTER(c.c_void_p)))[0]
    return c.WINFUNCTYPE(result, c.c_void_p, *arguments)(table[slot])


@contextmanager
def endpoint_volume():
    ole = c.windll.ole32
    result = api(ole, "CoInitializeEx", c.c_long, c.c_void_p, w.DWORD)(None, 2)
    if result != -2147417850:  # An existing COM apartment is also usable.
        check_hresult(result)
    enumerator, device, endpoint = [c.c_void_p() for _ in range(3)]
    try:
        check_hresult(api(ole, "CoCreateInstance", c.c_long, c.c_void_p, c.c_void_p,
                          w.DWORD, c.c_void_p, c.POINTER(c.c_void_p))(
            guid("BCDE0395-E52F-467C-8E3D-C4579291692E"), None, 1,
            guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), c.byref(enumerator)))
        check_hresult(method(enumerator, 4, c.c_long, c.c_int, c.c_int, c.POINTER(c.c_void_p))(
            enumerator, 0, 1, c.byref(device)))
        check_hresult(method(device, 3, c.c_long, c.c_void_p, w.DWORD, c.c_void_p,
                             c.POINTER(c.c_void_p))(device,
            guid("5CDF2C82-841E-4546-9722-0CF74078229A"), 1, None, c.byref(endpoint)))
        yield endpoint
    finally:
        for pointer in (endpoint, device, enumerator):
            if pointer:
                method(pointer, 2, w.ULONG)(pointer)
        if result >= 0:
            ole.CoUninitialize()


KNOWN_FOLDERS = {
    "desktop": "B4BFCC3A-DB2C-424C-B029-7FE99A87C641",
    "documents": "FDD39AD0-238F-46AF-ADB4-6C85480369C7",
    "downloads": "374DE290-123F-4565-9164-39C4925E467B",
    "pictures": "33E28130-4E1E-4676-835A-98395C3BC3BB",
}


def bmp(width, height, pixels):
    size = len(pixels)
    return (struct.pack("<2sIHHI", b"BM", 54 + size, 0, 0, 54)
            + struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, size, 0, 0, 0, 0)
            + pixels)


class Windows:
    def __init__(self):
        if os.name != "nt":
            raise OSError("Windows commands require Windows.")
        self.user = c.windll.user32
        self.kernel = c.windll.kernel32
        folder = c.create_unicode_buffer(32768)
        if not api(self.kernel, "GetSystemWindowsDirectoryW", w.UINT, w.LPWSTR, w.UINT)(folder, len(folder)):
            raise OSError("The Windows directory could not be found.")
        self.windows = Path(folder.value)

    def executable(self, key):
        builtins = {"calculator": "calc.exe", "notepad": "notepad.exe", "paint": "mspaint.exe"}
        installed = {
            "chrome": "Google/Chrome/Application/chrome.exe",
            "edge": "Microsoft/Edge/Application/msedge.exe",
            "firefox": "Mozilla Firefox/firefox.exe",
            "visual studio code": "Microsoft VS Code/Code.exe",
        }
        if key == "file explorer":
            options = [self.windows / "explorer.exe"]
        elif key in builtins:
            options = [self.windows / "System32" / builtins[key]]
        elif key in installed:
            options = [Path(root) / installed[key] for root in
                       (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")) if root]
            local = os.environ.get("LOCALAPPDATA")
            if local:
                options.append(Path(local) / installed[key])
                if key == "visual studio code":
                    options.append(Path(local) / "Programs" / installed[key])
        else:
            raise ValueError("That application is outside the allowlist.")
        for path in options:
            if path.is_absolute() and path.is_file() and path.resolve() == path:
                return path
        raise OSError("the allowlisted application executable was not found.")

    def open_app(self, key):
        require_native("open")
        path = self.executable(key)
        subprocess.Popen([str(path)], cwd=path.parent)

    def open_folder(self, name):
        require_native("folder")
        if name == "home":
            path = Path.home()
        elif name == "project":
            path = Path(__file__).resolve().parents[1]
        elif name == "screenshots":
            path = self.screenshot_folder()
        else:
            result = c.c_void_p()
            get_folder = api(c.windll.shell32, "SHGetKnownFolderPath", c.c_long, c.c_void_p,
                             w.DWORD, w.HANDLE, c.POINTER(c.c_void_p))
            status = get_folder(guid(KNOWN_FOLDERS[name]), 0, None, c.byref(result))
            try:
                if status < 0 or not result:
                    raise OSError("the Windows folder is unavailable.")
                path = Path(c.wstring_at(result))
            finally:
                if result:
                    api(c.windll.ole32, "CoTaskMemFree", None, c.c_void_p)(result)
        if not path.is_dir():
            raise OSError("that folder does not exist.")
        os.startfile(str(path))

    def open_site(self, url):
        require_native("site")
        os.startfile(url)

    def app_windows(self, key):
        permitted = self.executable(key)
        package = {"calculator": ("microsoft.windowscalculator_", "calculatorapp.exe"),
                   "notepad": ("microsoft.windowsnotepad_", "notepad.exe"),
                   "paint": ("microsoft.paint_", "mspaint.exe")}.get(key)
        package_root = Path(os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles")
                            or (self.windows.parent / "Program Files")) / "WindowsApps"
        callback_type = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        found = set()

        @callback_type
        def inspect(hwnd, _):
            if not api(self.user, "IsWindowVisible", w.BOOL, w.HWND)(hwnd):
                return True
            if key == "file explorer":
                name = c.create_unicode_buffer(64)
                api(self.user, "GetClassNameW", c.c_int, w.HWND, w.LPWSTR, c.c_int)(hwnd, name, len(name))
                if name.value != "CabinetWClass":
                    return True
            pid = w.DWORD()
            api(self.user, "GetWindowThreadProcessId", w.DWORD, w.HWND, c.POINTER(w.DWORD))(hwnd, c.byref(pid))
            handle = api(self.kernel, "OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)(0x1000, False, pid)
            if not handle:
                return True
            try:
                image, length = c.create_unicode_buffer(32768), w.DWORD(32768)
                if api(self.kernel, "QueryFullProcessImageNameW", w.BOOL, w.HANDLE, w.DWORD,
                       w.LPWSTR, c.POINTER(w.DWORD))(handle, 0, image, c.byref(length)):
                    path = Path(image.value)
                    packaged = (package and path.name.lower() == package[1]
                                and path.is_relative_to(package_root)
                                and any(part.lower().startswith(package[0]) for part in path.parts)
                                )
                    if path == permitted or packaged:
                        found.add((hwnd, pid.value, str(path)))
            finally:
                api(self.kernel, "CloseHandle", w.BOOL, w.HANDLE)(handle)
            return True

        api(self.user, "EnumWindows", w.BOOL, callback_type, w.LPARAM)(inspect, 0)
        return found

    def close_app(self, key, snapshot):
        require_native("close")
        current = self.app_windows(key) & snapshot
        post = api(self.user, "PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
        closed = sum(bool(post(hwnd, 0x10, 0, 0)) for hwnd, _, _ in current)
        if not closed:
            return "Sir, the confirmed windows are no longer available to close."
        return f"Sir, I sent a close request to {closed} window(s). Check for any save prompts."

    def volume(self, action, value):
        require_native(action)
        with endpoint_volume() as endpoint:
            scalar, muted = c.c_float(), w.BOOL()
            read = method(endpoint, 9, c.c_long, c.POINTER(c.c_float))
            check_hresult(read(endpoint, c.byref(scalar)))
            if action in {"volume_set", "volume_delta"}:
                level = value if action == "volume_set" else round(scalar.value * 100) + value
                check_hresult(method(endpoint, 7, c.c_long, c.c_float, c.c_void_p)(
                    endpoint, min(100, max(0, level)) / 100, None))
                check_hresult(read(endpoint, c.byref(scalar)))
            if action in {"mute", "unmute"}:
                check_hresult(method(endpoint, 14, c.c_long, w.BOOL, c.c_void_p)(
                    endpoint, action == "mute", None))
            check_hresult(method(endpoint, 15, c.c_long, c.POINTER(w.BOOL))(endpoint, c.byref(muted)))
            return round(scalar.value * 100), bool(muted.value)

    def status(self, battery_only=False):
        status = PowerStatus()
        valid = api(self.kernel, "GetSystemPowerStatus", w.BOOL, c.POINTER(PowerStatus))(c.byref(status))
        if not valid or status.flag == 255:
            power = "battery status is unavailable"
        elif status.flag & 128:
            power = "Windows reports no battery"
        elif status.level == 255:
            power = "battery percentage is unavailable"
        else:
            power = f"battery is at {status.level} percent"
            if status.ac == 1:
                power += " and plugged in"
        if battery_only:
            return f"Sir, {power}."
        memory = MemoryStatus()
        memory.length = c.sizeof(memory)
        if not api(self.kernel, "GlobalMemoryStatusEx", w.BOOL, c.POINTER(MemoryStatus))(c.byref(memory)):
            raise OSError("Windows did not provide memory status.")
        return (f"Sir, Windows build {platform.version()}, memory is {memory.load} percent in use, "
                f"and {power}.")

    def power(self, action):
        require_native(action)
        flag = {"shutdown": "/s", "restart": "/r"}[action]
        result = subprocess.run([str(self.windows / "System32" / "shutdown.exe"), flag, "/t", "0"],
                                creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True)
        if result.returncode:
            raise OSError("Windows did not accept the power request.")
        return f"Windows accepted the {action} request, Sir."

    def screenshot_folder(self):
        try:
            folder = local_state_directory() / "Screenshots"
        except UnsafeStorage as error:
            raise OSError(str(error)) from error
        if folder.resolve() != folder or folder.is_symlink():
            raise OSError("the screenshot folder is redirected.")
        return folder

    def screenshot(self):
        require_native("screenshot")
        folder = self.screenshot_folder()
        folder.mkdir(exist_ok=True, parents=True)
        self.screenshot_folder()
        data = self.capture_primary()
        path = folder / f"Screenshot-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.bmp"
        with path.open("xb") as output:
            output.write(data)
        return path

    def capture_primary(self):
        require_native("screenshot")
        display = api(self.user, "GetDC", w.HDC, w.HWND)(None)
        if not display:
            raise OSError("the Windows display is unavailable.")
        try:
            caps = api(c.windll.gdi32, "GetDeviceCaps", c.c_int, w.HDC, c.c_int)
            return self.capture_dc(display, caps(display, 118), caps(display, 117))
        finally:
            api(self.user, "ReleaseDC", c.c_int, w.HWND, w.HDC)(None, display)

    @staticmethod
    def capture_dc(source, width, height):
        if not 0 < width * height <= 50_000_000:
            raise OSError("the display dimensions are unavailable.")
        gdi = c.windll.gdi32
        dc, bitmap = None, None
        try:
            dc = api(gdi, "CreateCompatibleDC", w.HDC, w.HDC)(source)
            bitmap = api(gdi, "CreateCompatibleBitmap", w.HBITMAP, w.HDC, c.c_int, c.c_int)(source, width, height)
            select = api(gdi, "SelectObject", w.HANDLE, w.HDC, w.HANDLE)
            if not dc or not bitmap:
                raise OSError("Windows could not allocate a screenshot.")
            previous = select(dc, bitmap)
            if not previous:
                raise OSError("Windows could not select the capture bitmap.")
            try:
                if not api(gdi, "BitBlt", w.BOOL, w.HDC, c.c_int, c.c_int, c.c_int, c.c_int,
                           w.HDC, c.c_int, c.c_int, w.DWORD)(dc, 0, 0, width, height, source, 0, 0, 0x40CC0020):
                    raise OSError("Windows did not permit display capture.")
            finally:
                select(dc, previous)
            header = c.create_string_buffer(bmp(width, height, b"")[14:])
            pixels = c.create_string_buffer(width * height * 4)
            rows = api(gdi, "GetDIBits", c.c_int, w.HDC, w.HBITMAP, w.UINT, w.UINT,
                       c.c_void_p, c.c_void_p, w.UINT)(dc, bitmap, 0, height, pixels, header, 0)
            if rows != height:
                raise OSError("Windows returned an incomplete screenshot.")
            return bmp(width, height, pixels.raw)
        finally:
            if bitmap:
                api(gdi, "DeleteObject", w.BOOL, w.HANDLE)(bitmap)
            if dc:
                api(gdi, "DeleteDC", w.BOOL, w.HDC)(dc)
