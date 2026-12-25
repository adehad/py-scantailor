"""A plugin folder for tests, which reads no image and does what it is told."""

from pathlib import Path

import numpy as np
from scantailor_plugin.manifest import write_manifest
from scantailor_plugin.plugin import WordsPlugin

from scantailor.core.image_io import write_image
from scantailor.core.models import Dpi

SOURCE = """
import os
import threading
from pathlib import Path
from typing import Literal

from scantailor_plugin import Box, Line, PluginSettings, Word, WordsPlugin


class Settings(PluginSettings):
    word: str = "hello"
    on_second_page: Literal["read", "fail", "exit", "hang"] = "read"
    exit_always: bool = False
    program: Path = Path("none")


plugin = WordsPlugin(id="fake-ocr", name="Fake OCR", version="1", settings=Settings)


@plugin.on_page
def find_words(page, settings):
    print("reading", page.image.name)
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
    text = str(settings.program) if settings.word == "program" else settings.word
    return [Line(words=[Word(text=text, box=box)])]
"""


def write_fake_plugin(folder: Path, source: str = SOURCE) -> Path:
    """Write the plugin and its manifest.

    Args:
        folder (pathlib.Path): A folder to create.
        source (str): The code of ``plugin.py``.

    Returns:
        pathlib.Path: The folder.
    """
    folder.mkdir()
    (folder / "plugin.py").write_text(source, encoding="utf-8")
    code: dict[str, object] = {}
    exec(source, code)
    plugin = code["plugin"]
    assert isinstance(plugin, WordsPlugin)
    write_manifest(plugin.manifest, folder)
    return folder


def write_output_page(path: Path) -> Path:
    """Write a blank output image.

    Args:
        path (pathlib.Path): The TIFF file, in a folder that exists.

    Returns:
        pathlib.Path: The file.
    """
    write_image(path, np.zeros((100, 300), dtype=bool), Dpi.uniform(300))
    return path
