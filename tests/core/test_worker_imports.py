"""What a process loads before it does any work."""

import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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
        pytest.param(
            "scantailor.cli.main, scantailor.cli.run",
            {"PySide6", "numpy", "cv2", "pikepdf", "scantailor_plugin"},
            id="command line until its workers start",
        ),
        pytest.param(
            "scantailor.cli.run, scantailor.core.batch, scantailor.core.propagation, "
            "scantailor.core.carried_text",
            {"PySide6", "pikepdf", "pypdfium2", "scantailor_plugin"},
            id="run without a plugin",
        ),
        pytest.param(
            "scantailor.cli.operations",
            {"PySide6", "scantailor_plugin"},
            id="export without a plugin",
        ),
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


@pytest.mark.parametrize(
    ("script", "package"),
    [("scantailor_cli.py", "scantailor.cli"), ("scantailor_gui.py", "scantailor")],
)
def test_a_frozen_program_starts_like_the_installed_one(script, package, monkeypatch):
    monkeypatch.setitem(
        sys.modules, f"{package}.__main__", SimpleNamespace(main=lambda: 7)
    )
    monkeypatch.setitem(sys.modules, f"{package}.main", None)

    with pytest.raises(SystemExit) as ended:
        runpy.run_path(str(_FROZEN_SCRIPTS / script), run_name="__main__")

    assert ended.value.code == 7
