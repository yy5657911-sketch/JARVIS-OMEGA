"""List and sample driver-native Media Foundation camera modes. No images are saved."""

import argparse
from contextlib import ExitStack
import ctypes as c
import hashlib
import subprocess
import sys
from time import perf_counter
from uuid import UUID


Pointer = c.c_void_p
DWORD = c.c_uint32
GUID = c.c_ubyte * 16
VIDEO = 0xFFFFFFFC  # MF_SOURCE_READER_FIRST_VIDEO_STREAM


def guid(value):
    return GUID.from_buffer_copy(UUID(value).bytes_le)


def method(pointer, index, returns, *types):
    table = c.cast(pointer, c.POINTER(c.POINTER(Pointer))).contents
    return c.WINFUNCTYPE(returns, Pointer, *types)(table[index])


def check(result):
    if result < 0:
        raise OSError(f"Media Foundation error 0x{result & 0xffffffff:08X}")
    return result


def call(pointer, index, types, *args):
    return check(method(pointer, index, c.c_long, *types)(pointer, *args))


def released(stack, pointer):
    stack.callback(method(pointer, 2, c.c_ulong), pointer)
    return pointer


def open_reader(stack, device):
    ole, mf, platform, reader_dll = map(c.WinDLL, ("ole32", "mf", "mfplat", "mfreadwrite"))
    check(ole.CoInitializeEx(None, 0))
    stack.callback(ole.CoUninitialize)
    check(platform.MFStartup(0x00020070, 0))
    stack.callback(platform.MFShutdown)
    attributes = Pointer()
    check(platform.MFCreateAttributes(c.byref(attributes), 1))
    released(stack, attributes)
    source_type = guid("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")
    camera_type = guid("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")
    call(attributes, 24, (Pointer, Pointer), source_type, camera_type)
    devices = c.POINTER(Pointer)()
    count = DWORD()
    check(mf.MFEnumDeviceSources(attributes, c.byref(devices), c.byref(count)))
    stack.callback(ole.CoTaskMemFree, devices)
    activations = [released(stack, Pointer(devices[i])) for i in range(count.value)]
    if not 0 <= device < len(activations):
        raise ValueError("Requested webcam index was not found.")
    source, reader = Pointer(), Pointer()
    source_iid = guid("279a808d-aec7-40c8-9c6b-a6b492c78a66")
    call(activations[device], 33, (Pointer, Pointer), source_iid, c.byref(source))
    released(stack, source)
    stack.callback(method(source, 12, c.c_long), source)  # IMFMediaSource::Shutdown
    check(reader_dll.MFCreateSourceReaderFromMediaSource(source, None, c.byref(reader)))
    return released(stack, reader)


def modes(stack, reader):
    for index in range(512):
        media_type = Pointer()
        result = method(reader, 5, c.c_long, DWORD, DWORD, Pointer)(
            reader, VIDEO, index, c.byref(media_type))
        if result & 0xffffffff == 0xC00D36B9:  # MF_E_NO_MORE_TYPES
            return
        check(result)
        released(stack, media_type)
        size, rate, subtype = c.c_uint64(), c.c_uint64(), GUID()
        call(media_type, 8, (Pointer, Pointer), guid("1652c33d-d6b2-4012-b834-72030849a37d"), c.byref(size))
        call(media_type, 8, (Pointer, Pointer), guid("c459a2e8-3d2c-4e44-b132-fee5156c7bb0"), c.byref(rate))
        call(media_type, 10, (Pointer, Pointer), guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5"), subtype)
        format_code = bytes(subtype)[:4].decode("ascii", errors="replace")
        yield index, size.value >> 32, size.value & 0xffffffff, rate.value >> 32, rate.value & 0xffffffff, format_code, media_type


def read_sample(reader):
    flags, sample = DWORD(), Pointer()
    call(reader, 9, (DWORD, DWORD, Pointer, Pointer, Pointer, Pointer),
         VIDEO, 0, None, c.byref(flags), None, c.byref(sample))
    if not sample:
        return None
    with ExitStack() as stack:
        released(stack, sample)
        data = Pointer()
        call(sample, 41, (Pointer,), c.byref(data))
        released(stack, data)
        address, used = Pointer(), DWORD()
        call(data, 3, (Pointer, Pointer, Pointer), c.byref(address), None, c.byref(used))
        try:
            return c.string_at(address, used.value)
        finally:
            call(data, 4, ())


def set_mode(reader, media_type):
    call(reader, 7, (DWORD, Pointer, Pointer), VIDEO, None, media_type)


def sample_mode(reader, media_type):
    set_mode(reader, media_type)
    times, changed = [], 0
    previous = None
    deadline = perf_counter() + 2
    while perf_counter() < deadline:
        payload = read_sample(reader)
        if not payload:
            continue
        digest = hashlib.blake2s(payload).digest()
        times.append(perf_counter())
        changed += digest != previous
        previous = digest
    span = times[-1] - times[0] if len(times) > 1 else 0
    return (len(times), (len(times) - 1) / span if span else None, (changed - 1) / span if span else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("--mode", type=int)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        reader = open_reader(stack, args.device)
        all_modes = list(modes(stack, reader))
        for index, width, height, numerator, denominator, format_code, media_type in all_modes:
            if args.mode is not None and index != args.mode:
                continue
            print(index, f"{width}x{height}", f"{numerator}/{denominator}", repr(format_code), flush=True)
            if args.mode is not None:
                print("frames, delivered FPS, changed payloads/s:", sample_mode(reader, media_type), flush=True)
    if args.benchmark:
        for index, *_ in all_modes:
            try:
                subprocess.run([sys.executable, "-m", __spec__.name, "--device", str(args.device),
                                "--mode", str(index)], timeout=7, check=True)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                print(f"Mode {index} did not complete", flush=True)


if __name__ == "__main__":
    main()
