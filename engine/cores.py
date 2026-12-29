"""Keep this program on the processor's performance cores.

Laptop chips mix fast and slow cores. Windows says which logical processors belong to the
fastest kind, and the whole process, including threads it starts later, is restricted to
them. On other systems this does nothing.
"""
import ctypes
import os
import struct
import sys


def pick_fast(cores):
    """Logical processors of the fastest cores, from (speed class, processors) pairs."""
    fastest = max(speed for speed, _ in cores)
    return sorted(cpu for speed, cpus in cores if speed == fastest for cpu in cpus)


def _bits(mask):
    return [i for i in range(64) if mask >> i & 1]


if sys.platform == "win32":
    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.GetCurrentProcess.restype = ctypes.c_void_p
    _kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    _kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

    def _read_cores():
        size = ctypes.c_ulong(0)
        _kernel.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
        data = ctypes.create_string_buffer(size.value)
        if not _kernel.GetLogicalProcessorInformationEx(0, data, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        cores, at = [], 0
        while at < size.value:
            length = struct.unpack_from("<I", data, at + 4)[0]
            speed = data.raw[at + 9]
            cores.append((speed, _bits(struct.unpack_from("<Q", data, at + 32)[0])))
            at += length
        return cores

    def allowed_cpus():
        mine, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not _kernel.GetProcessAffinityMask(_kernel.GetCurrentProcess(), ctypes.byref(mine),
                                              ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        return _bits(mine.value)

    def _restrict(cpus):
        mask = sum(1 << cpu for cpu in cpus)
        if not _kernel.SetProcessAffinityMask(_kernel.GetCurrentProcess(), mask):
            raise ctypes.WinError(ctypes.get_last_error())

    FAST_CPUS = pick_fast(_read_cores())
else:
    def allowed_cpus():
        return list(range(os.cpu_count() or 1))

    def _restrict(cpus):
        pass

    FAST_CPUS = allowed_cpus()


def use_fast_cores():
    """Restrict this process, respecting any tighter limit already placed on it."""
    _restrict([cpu for cpu in FAST_CPUS if cpu in allowed_cpus()] or FAST_CPUS)
