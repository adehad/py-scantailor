"""Physical and resident memory readings on Windows and POSIX, and their failures."""

import ctypes
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scantailor.core import system_memory
from scantailor.core.system_memory import (
    available_ram_bytes,
    process_rss_bytes,
    total_ram_bytes,
)

_GIB = 1 << 30


def _structure(by_reference: Any) -> Any:
    """Return the ctypes structure that ``ctypes.byref`` wrapped."""
    return by_reference._obj


def _kernel32(
    total_physical: int | None = None,
    working_set: int | None = None,
    available_physical: int = 0,
) -> SimpleNamespace:
    """Stand in for kernel32, failing each call whose value is None, as Win32 does.

    Only this process and process 77 can be opened; 77 holds twice as much.
    ``open_handles`` lists the handles nobody closed.
    """

    def global_memory_status_ex(status: Any) -> int:
        if total_physical is None:
            return 0
        _structure(status).total_physical = total_physical
        _structure(status).available_physical = available_physical
        return 1

    def get_process_memory_info(process: Any, counters: Any, size: int) -> int:
        if working_set is None:
            return 0
        _structure(counters).WorkingSetSize = working_set * process.value
        return 1

    open_handles: list[int] = []

    def open_process(access: int, inherit: bool, pid: int) -> int | None:
        handle = {os.getpid(): 1, 77: 2}.get(pid)
        if handle is not None:
            open_handles.append(handle)
        return handle

    def close_handle(handle: Any) -> int:
        open_handles.remove(handle.value)
        return 1

    return SimpleNamespace(
        GlobalMemoryStatusEx=global_memory_status_ex,
        K32GetProcessMemoryInfo=get_process_memory_info,
        OpenProcess=open_process,
        CloseHandle=close_handle,
        open_handles=open_handles,
    )


@pytest.fixture
def on_windows(monkeypatch: pytest.MonkeyPatch) -> Callable[[SimpleNamespace], None]:
    """Return a setter that runs the module as on Windows with the given kernel32."""

    def install(kernel32: SimpleNamespace) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(
            ctypes, "windll", SimpleNamespace(kernel32=kernel32), raising=False
        )

    return install


@pytest.fixture
def on_posix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Run the module as on Linux with 4 KiB pages; return the /proc it reads."""
    sizes = {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 2 * _GIB // 4096}
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "sysconf", sizes.__getitem__, raising=False)
    monkeypatch.setattr(system_memory, "_PROC", tmp_path)
    for process in ("self", "77"):
        (tmp_path / process).mkdir()
    return tmp_path


class TestOnWindows:
    def test_total_ram_is_the_physical_memory_kernel32_reports(self, on_windows):
        on_windows(_kernel32(total_physical=16 * _GIB))

        assert total_ram_bytes() == 16 * _GIB

    def test_total_ram_is_unknown_when_kernel32_fails(self, on_windows):
        on_windows(_kernel32())

        assert total_ram_bytes() is None

    def test_resident_memory_is_the_working_set_kernel32_reports(self, on_windows):
        on_windows(_kernel32(working_set=300 << 20))

        assert process_rss_bytes() == 300 << 20

    def test_available_memory_is_what_kernel32_reports(self, on_windows):
        on_windows(_kernel32(total_physical=16 * _GIB, available_physical=5 * _GIB))

        assert available_ram_bytes() == 5 * _GIB

    def test_resident_memory_of_another_process_is_its_own(self, on_windows):
        kernel32 = _kernel32(working_set=300 << 20)
        on_windows(kernel32)

        assert process_rss_bytes(77) == 600 << 20
        assert process_rss_bytes(78) is None
        assert kernel32.open_handles == []

    def test_resident_memory_is_unknown_when_kernel32_fails(self, on_windows):
        on_windows(_kernel32())

        assert process_rss_bytes() is None


class TestOnPosix:
    def test_total_ram_is_the_page_size_times_the_physical_pages(self, on_posix):
        assert total_ram_bytes() == 2 * _GIB

    def test_total_ram_is_unknown_when_sysconf_lacks_the_name(
        self, on_posix, monkeypatch
    ):
        def unknown(name: str) -> int:
            raise ValueError(name)

        monkeypatch.setattr(os, "sysconf", unknown, raising=False)

        assert total_ram_bytes() is None

    def test_resident_memory_is_the_resident_pages_of_statm(self, on_posix):
        for process, pages in (("self", 2500), ("77", 40)):
            statm = on_posix / process / "statm"
            statm.write_text(f"90000 {pages} 600 10 0 4000 0\n", encoding="ascii")

        assert process_rss_bytes() == 2500 * 4096
        assert process_rss_bytes(77) == 40 * 4096

    def test_available_memory_is_mem_available_of_meminfo(self, on_posix):
        (on_posix / "meminfo").write_text(
            "MemTotal:       16318500 kB\nMemFree:          300000 kB\n"
            "MemAvailable:    5000000 kB\n",
            encoding="ascii",
        )

        assert available_ram_bytes() == 5_000_000 * 1024

    @pytest.mark.parametrize("meminfo", [None, "MemFree: 300000 kB\n"])
    def test_available_memory_is_unknown_without_mem_available(self, on_posix, meminfo):
        if meminfo is not None:
            (on_posix / "meminfo").write_text(meminfo, encoding="ascii")

        assert available_ram_bytes() is None

    @pytest.mark.parametrize("statm", [None, "", "90000 lots"])
    def test_resident_memory_is_unknown_without_a_readable_statm(self, on_posix, statm):
        if statm is not None:
            (on_posix / "self" / "statm").write_text(statm, encoding="ascii")

        assert process_rss_bytes() is None


def test_this_machine_reports_more_ram_than_this_process_holds():
    total, resident = total_ram_bytes(), process_rss_bytes()

    assert total is not None and resident is not None
    assert total > resident > 0


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS does not say")
def test_this_machine_reports_free_memory_and_a_process_by_its_id():
    total, available = total_ram_bytes(), available_ram_bytes()

    assert total is not None and available is not None
    assert total > available > 0
    assert (process_rss_bytes(os.getpid()) or 0) > 0
