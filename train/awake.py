"""Stop Windows going to sleep while training runs. Ends with the program."""
import ctypes
import sys


def stay_awake():
    if sys.platform == "win32":
        continuous, system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(continuous | system_required))
