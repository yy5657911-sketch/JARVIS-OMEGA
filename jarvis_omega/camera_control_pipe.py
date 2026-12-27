"""Poll an inherited Windows control pipe without blocking Python stdin."""

import ctypes as c
from ctypes import wintypes as w
import sys


def watch_control_pipe(stop, cancel):
    import msvcrt

    if sys.stdin is None:
        cancel.set()
        return
    handle = msvcrt.get_osfhandle(sys.stdin.fileno())
    peek = c.windll.kernel32.PeekNamedPipe
    peek.argtypes = (w.HANDLE, c.c_void_p, w.DWORD, c.POINTER(w.DWORD),
                     c.POINTER(w.DWORD), c.POINTER(w.DWORD))
    peek.restype = w.BOOL
    available = w.DWORD()
    while not stop.is_set():
        if not peek(handle, None, 0, None, c.byref(available), None) or available.value:
            cancel.set()
            return
        stop.wait(.02)
