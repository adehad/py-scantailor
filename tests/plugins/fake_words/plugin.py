"""Reads no image and does what its settings say.

``switches.json`` beside it changes what the plugin is, or keeps it from loading.
"""

import json
import os
import shutil
import socket
import threading
from pathlib import Path
from typing import Literal

from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin

_FILE = Path(__file__).with_name("switches.json")
_SWITCHES = json.loads(_FILE.read_text("utf-8")) if _FILE.exists() else {}
if "touch" in _SWITCHES:
    Path(_SWITCHES["touch"]).touch()
if "hang_connected_to" in _SWITCHES:
    connection = socket.create_connection(_SWITCHES["hang_connected_to"])
    threading.Event().wait()
if "error" in _SWITCHES:
    raise RuntimeError(_SWITCHES["error"])


class Settings(PluginSettings):
    word: str = _SWITCHES.get("word", "hello")
    on_second_page: Literal["read", "fail", "exit", "hang"] = "read"
    exit_always: bool = False
    program: Path = Path("none")


plugin = WordsPlugin(
    id=_SWITCHES.get("id", "fake-words"),
    name="Fake words",
    version=_SWITCHES.get("version", "1"),
    settings=Settings,
)


@plugin.on_page
def find_words(page: Page, settings: Settings) -> list[Line]:
    print("reading", page.image.name)
    # Like an engine that downloads its model into its folder on the first page.
    model = settings.program / "eng.bin"
    if settings.program.is_dir() and not model.exists():
        model.touch()
    if file := page.debug_image(f"page {page.image.stem}"):
        shutil.copyfile(page.image, file)
    if settings.exit_always:
        os._exit(3)
    if "2" in page.image.name:
        if settings.on_second_page == "fail":
            raise RuntimeError("no engine")
        if settings.on_second_page == "exit":
            os._exit(3)
        if settings.on_second_page == "hang":
            threading.Event().wait()
    box = Box(left=10, top=10, right=page.width / 2, bottom=40)
    if settings.word == "none":
        return []
    known = {"program": str(settings.program), "number": str(page.number)}
    text = known.get(settings.word, settings.word)
    return [Line(words=[Word(text=text, box=box)])]
