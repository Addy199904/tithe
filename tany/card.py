"""How much memory may be used: graphics card and RAM."""
import ctypes
import os
import subprocess

MB = 2 ** 20


def smi(what):
    """One number from the NVIDIA driver tool, or None."""
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return float(r.stdout.splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def limit(spare=400):
    """Bytes this program may use on the card. Beyond that Windows would silently continue in slow main memory, so PyTorch is told to stop there."""
    import torch
    torch.zeros(1, device="cuda")
    total, free = torch.cuda.get_device_properties(0).total_memory, smi("memory.free")
    room = min(total - spare * MB, int(os.environ.get("TITHE_CARD_MB", 1 << 20)) * MB)           # a smaller card can be imitated for tests
    if free is not None:
        room = min(room, int(free - 180) * MB + torch.cuda.memory_reserved())
    torch.cuda.set_per_process_memory_fraction(max(.05, room / total))
    return room


class _Mem(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("total", "free", "ptotal", "pfree", "vtotal", "vfree", "ext")]


def ram_free():
    """Bytes of main memory that are free right now."""
    try:
        m = _Mem()
        m.len = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.free
    except AttributeError:
        return int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) * 1024


def plugged_in():
    """False only when the laptop is certainly on battery."""
    class P(ctypes.Structure):
        _fields_ = [(k, ctypes.c_ubyte) for k in ("ac", "flag", "percent", "saver")] + [("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    try:
        p = P()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
        return p.ac != 0
    except AttributeError:
        return True
