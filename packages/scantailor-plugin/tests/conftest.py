"""Plugin folders, and a way to talk to one in a real process."""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src"
PLUGINS = Path(__file__).resolve().parent / "plugins"


@dataclass
class Finished:
    """What a plugin process left behind."""

    code: int
    messages: list[dict]
    log: str


@pytest.fixture
def copy_plugin() -> Callable[[str, Path], Path]:
    """Return a function that copies one of the test plugins into a folder."""

    def copy(name: str, folder: Path) -> Path:
        return shutil.copytree(PLUGINS / name, folder, dirs_exist_ok=True)

    return copy


@pytest.fixture
def plugin_folder(tmp_path: Path, copy_plugin: Callable) -> Path:
    """Return a folder with a working plugin that also prints."""
    return copy_plugin("fake", tmp_path)


@pytest.fixture
def run_command() -> Callable[..., subprocess.CompletedProcess[str]]:
    """Return a function that runs one of the package's commands."""

    def run(*args: object, text: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "scantailor_plugin", *map(str, args)],
            input=text,
            capture_output=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONPATH": str(SOURCE), "PYTHONIOENCODING": "cp1252"},
            check=False,
        )

    return run


@pytest.fixture
def ask(plugin_folder: Path, run_command: Callable) -> Callable[..., Finished]:
    """Return a function that asks the plugin for one page per given word."""

    def send(*words: str) -> Finished:
        page = {"image": "p.tif", "width": 40, "height": 20, "dpi_x": 300, "dpi_y": 300}
        requests = [
            {"type": "page", "request": n, "page": page, "settings": {"word": word}}
            for n, word in enumerate(words)
        ]
        lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
        done = run_command("serve", plugin_folder, text=lines)
        messages = [json.loads(line) for line in done.stdout.splitlines()]
        return Finished(done.returncode, messages, done.stderr)

    return send
