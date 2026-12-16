"""Use the fastest allowed core class only while dispatching CUDA work on Windows."""
import ctypes
import logging
import struct
import sys
from contextlib import contextmanager
from functools import lru_cache


@lru_cache(maxsize=1)
def core_groups():
    if sys.platform != "win32":
        return {}
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    size = ctypes.c_ulong()
    api.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), None, 0)
    buf = ctypes.create_string_buffer(size.value)
    if not api.GetSystemCpuSetInformation(buf, size, ctypes.byref(size), None, 0):
        return {}
    groups = {}
    offset = 0
    while offset < size.value:
        length, kind = struct.unpack_from("<II", buf, offset)
        if length < 20:
            return {}
        if kind == 0:
            group, index, _, _, _, efficiency = struct.unpack_from("<HBBBBB", buf, offset+12)
            if group or index >= 64:
                return {}  # Respect Windows processor groups on larger systems.
            groups[efficiency] = groups.get(efficiency, 0) | (1 << index)
        offset += length
    return groups


@contextmanager
def performance_cores(enabled):
    old = 0
    if enabled and sys.platform == "win32":
        try:
            groups = core_groups()
            if len(groups) > 1:
                api = ctypes.WinDLL("kernel32", use_last_error=True)
                api.GetCurrentThread.restype = ctypes.c_void_p
                thread = api.GetCurrentThread()
                set_mask = api.SetThreadAffinityMask
                set_mask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
                set_mask.restype = ctypes.c_size_t
                old = set_mask(thread, groups[max(groups)])
                if old and (old & groups[max(groups)]) != groups[max(groups)]:
                    # A pre-existing restriction takes precedence.
                    set_mask(thread, old)
                    old = 0
        except (AttributeError, OSError, struct.error):
            logging.warning("CPU topology unavailable. Using OS scheduling.")
    try:
        yield bool(old)
    finally:
        if old and not set_mask(thread, old):
            logging.warning("Failed to restore thread affinity")
