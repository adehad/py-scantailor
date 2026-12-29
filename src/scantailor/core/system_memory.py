"""Physical memory of the machine and resident memory of its processes.

Standard library only: ctypes on Windows, sysconf and procfs elsewhere. Each
function returns None when the platform does not say, so callers fall back to
not limiting anything.
"""

import ctypes
import os
import sys
from pathlib import Path

_PROC = Path("/proc")
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = (
        ("length", ctypes.c_ulong),
        ("memory_load", ctypes.c_ulong),
        ("total_physical", ctypes.c_ulonglong),
        ("available_physical", ctypes.c_ulonglong),
        ("total_page_file", ctypes.c_ulonglong),
        ("available_page_file", ctypes.c_ulonglong),
        ("total_virtual", ctypes.c_ulonglong),
        ("available_virtual", ctypes.c_ulonglong),
        ("available_extended_virtual", ctypes.c_ulonglong),
    )
    """The layout of MEMORYSTATUSEX. ctypes matches fields by order, not name."""


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = (
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    )


def _windows_memory_status() -> _MemoryStatusEx | None:
    if sys.platform == "win32":
        status = _MemoryStatusEx()
        status.length = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status
    return None


def total_ram_bytes() -> int | None:
    """Physical memory installed, in bytes.

    Returns:
        int | None: Total physical memory, or None when it cannot be read.
    """
    if sys.platform == "win32":
        status = _windows_memory_status()
        return None if status is None else int(status.total_physical)
    else:
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except AttributeError, OSError, ValueError:
            return None


def available_ram_bytes() -> int | None:
    """Physical memory that programs can take without paging others out, in bytes.

    Returns:
        int | None: Free memory and the file cache the system would give up, from
            Windows or Linux's ``MemAvailable``; None on other systems.
    """
    if sys.platform == "win32":
        status = _windows_memory_status()
        return None if status is None else int(status.available_physical)
    try:
        lines = (_PROC / "meminfo").read_text().splitlines()
        fields = dict(line.split(":", 1) for line in lines if ":" in line)
        return int(fields["MemAvailable"].split()[0]) << 10
    except OSError, ValueError, KeyError, IndexError:
        return None


def process_rss_bytes(pid: int | None = None) -> int | None:
    """Resident memory of a process, in bytes.

    Args:
        pid (int | None): Process to read; None means the current one.

    Returns:
        int | None: The working set on Windows, the resident set from procfs
            elsewhere, or None when neither can be read.
    """
    if sys.platform == "win32":
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        process = ctypes.c_void_p(
            kernel32.OpenProcess(
                _PROCESS_QUERY_LIMITED_INFORMATION,
                False,
                os.getpid() if pid is None else pid,
            )
        )
        if not process:
            return None
        try:
            if not kernel32.K32GetProcessMemoryInfo(
                process, ctypes.byref(counters), counters.cb
            ):
                return None
        finally:
            kernel32.CloseHandle(process)
        return int(counters.WorkingSetSize)
    else:
        try:
            statm = _PROC / ("self" if pid is None else str(pid)) / "statm"
            resident_pages = int(statm.read_text().split()[1])
            return resident_pages * os.sysconf("SC_PAGE_SIZE")
        except OSError, ValueError, IndexError:
            return None
