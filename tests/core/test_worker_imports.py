"""What a process loads before it does any work."""

import subprocess
import sys
from pathlib import Path

import pytest

_FROZEN_SCRIPTS = Path(__file__).parents[2] / "tools" / "pyinstaller"


@pytest.mark.parametrize(
    ("modules", "unwanted"),
    [
        pytest.param(
            "scantailor.__main__, scantailor.cli.__main__, scantailor.core.batch",
            {"PySide6", "pikepdf", "pypdfium2"},
            id="batch worker",
        ),
        pytest.param("scantailor.cli.main", {"PySide6"}, id="command line"),
    ],
)
def test_a_fresh_process_loads_no_library_it_never_uses(modules, unwanted):
    """An installed program's worker imports both the entry point and the batch."""
    code = f"import sys, {modules}; print(*sys.modules)"
    loaded = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()

    assert "scantailor.core.settings" in loaded
    assert unwanted.isdisjoint(loaded)


@pytest.mark.parametrize("script", ["scantailor_cli.py", "scantailor_gui.py"])
def test_a_frozen_worker_starts_before_the_program_is_loaded(script):
    """In a worker of a frozen program, ``freeze_support`` never returns."""
    code = """
import multiprocessing, runpy, sys

def become_a_worker():
    print(*sys.modules)
    raise SystemExit

multiprocessing.freeze_support = become_a_worker
runpy.run_path(sys.argv[1], run_name="__main__")
"""
    loaded = subprocess.run(
        [sys.executable, "-c", code, str(_FROZEN_SCRIPTS / script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()

    assert "multiprocessing" in loaded
    assert "scantailor" not in loaded
