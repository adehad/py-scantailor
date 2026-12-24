"""Plugin folders, and a way to talk to one in a real process."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src"

PLUGIN = """
import subprocess
import sys

print("printed while loading")

from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin


class Settings(PluginSettings):
    word: str = "hello"


plugin = WordsPlugin(id="fake-ocr", name="Fake", version="1.2", settings=Settings)


@plugin.on_page
def find_words(page: Page, settings: Settings) -> list[Line]:
    print("printed for a page")
    if settings.word == "crash":
        raise RuntimeError("no engine")
    if settings.word == "invalid":
        return ["not a line"]
    if settings.word == "child":
        code = "import sys; print('from a child'); sys.exit(len(sys.stdin.read()))"
        subprocess.run([sys.executable, "-c", code], check=True)
    box = Box(left=0, top=0, right=page.width, bottom=page.height)
    return [Line(words=[Word(text=settings.word, box=box)])]
"""


@dataclass
class Finished:
    """What a plugin process left behind."""

    code: int
    messages: list[dict]
    log: str


@pytest.fixture
def plugin_folder(tmp_path: Path) -> Path:
    """Return a folder with a working plugin that also prints."""
    (tmp_path / "plugin.py").write_text(PLUGIN, encoding="utf-8")
    return tmp_path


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
        assert run_command("build", plugin_folder).returncode == 0
        requests = [
            {"type": "page", "request": n, "page": page, "settings": {"word": word}}
            for n, word in enumerate(words)
        ]
        lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
        done = run_command("serve", plugin_folder, text=lines)
        messages = [json.loads(line) for line in done.stdout.splitlines()]
        return Finished(done.returncode, messages, done.stderr)

    return send
