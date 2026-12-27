"""Windows CurrentUser DPAPI. No machine-wide flag, interactive prompt or portable key."""
import ctypes as c
from ctypes import wintypes as w
import hashlib
import hmac
import os
import secrets
from contextlib import contextmanager


class ProtectionError(ValueError):
    def __init__(self):
        super().__init__("Protected data unavailable or failed integrity checks. No plaintext fallback.")


class Blob(c.Structure):
    _fields_ = [("size", w.DWORD), ("data", c.c_void_p)]


def wipe(data):
    if data:
        c.memset((c.c_ubyte * len(data)).from_buffer(data), 0, len(data))


def _dpapi(data, purpose, *, decrypt):
    if os.name != "nt" or not 0 < len(data) <= 64 * 1024**2:
        raise ProtectionError()
    # Use the OS loader's System32-only search. DPAPI manages the user master key.
    crypt = c.WinDLL("crypt32.dll", winmode=0x800)
    free = c.WinDLL("kernel32.dll", winmode=0x800).LocalFree
    free.argtypes, free.restype = [c.c_void_p], c.c_void_p
    call = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    pointer = c.POINTER(Blob)
    call.argtypes = [pointer, c.c_void_p, pointer, c.c_void_p, c.c_void_p, w.DWORD, pointer]
    call.restype = w.BOOL
    raw = bytearray(data)
    context = c.create_string_buffer(b"JARVIS Omega/Guardian/2/" + purpose)
    entropy = Blob(len(context) - 1, c.addressof(context))
    source = Blob(len(raw), c.addressof((c.c_ubyte * len(raw)).from_buffer(raw)))
    result = Blob()
    try:
        # CRYPTPROTECT_UI_FORBIDDEN only. Never CRYPTPROTECT_LOCAL_MACHINE.
        if not call(c.byref(source), None, c.byref(entropy), None, None, 1, c.byref(result)):
            raise ProtectionError()
        if not result.data or not 0 < result.size <= 64 * 1024**2:
            raise ProtectionError()
        out = bytearray(result.size)
        c.memmove((c.c_ubyte * len(out)).from_buffer(out), result.data, result.size)
        return out
    finally:
        wipe(raw)
        if result.data:
            c.memset(result.data, 0, result.size)
            free(result.data)


@contextmanager
def revealed(wrapped, purpose):
    raw = _dpapi(wrapped, purpose, decrypt=True)
    try:
        yield raw
    finally:
        wipe(raw)


def wrap(data, purpose):
    return bytes(_dpapi(data, purpose, decrypt=False))


class Protector:
    """DPAPI encryption plus an independent integrity check on purpose, slot and ciphertext."""
    def __init__(self, purpose, wrapped_key):
        self.purpose = purpose
        self.wrapped_key = wrapped_key
        # Detect wrong profile or a damaged key before accepting any writes.
        with revealed(wrapped_key, b"integrity/" + purpose) as key:
            if len(key) != 32:
                raise ProtectionError()

    @classmethod
    def create(cls, purpose):
        key = bytearray(secrets.token_bytes(32))
        try:
            return cls(purpose, wrap(key, b"integrity/" + purpose))
        finally:
            wipe(key)

    def _mac(self, context, ciphertext):
        with revealed(self.wrapped_key, b"integrity/" + self.purpose) as key:
            mac = hmac.new(key, digestmod=hashlib.sha256)
            mac.update(len(context).to_bytes(4, "big"))
            mac.update(context)
            mac.update(ciphertext)
            return mac.digest()

    def seal(self, slot, data):
        context = self.purpose + b"/" + slot
        cipher = wrap(data, context)
        return self._mac(context, cipher) + cipher

    @contextmanager
    def open(self, slot, value):
        if type(value) is not bytes or len(value) <= 32:
            raise ProtectionError()
        context = self.purpose + b"/" + slot
        tag, cipher = value[:32], value[32:]
        if not hmac.compare_digest(tag, self._mac(context, cipher)):
            raise ProtectionError()
        with revealed(cipher, context) as clear:
            yield clear
