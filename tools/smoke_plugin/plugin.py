"""The plugin that the smoke test runs from a frozen build.

It fails when the executable's own libraries come before those of the plugin.
"""

import ctypes
import os
import sys

from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin

plugin = WordsPlugin(id="smoke", name="Smoke", version="1", settings=PluginSettings)


@plugin.on_page
def find_words(page: Page, settings: PluginSettings) -> list[Line]:
    """Return one word, after checking where libraries are looked for."""
    bundled = [name for name, value in os.environ.items() if "_internal" in value]
    if bundled:
        raise RuntimeError(f"these variables name the bundled libraries: {bundled}")
    if sys.platform == "win32":
        folder = ctypes.create_unicode_buffer(1024)
        ctypes.windll.kernel32.GetDllDirectoryW(len(folder), folder)
        if folder.value:
            raise RuntimeError(f"Windows looks for libraries in {folder.value}")
    box = Box(left=10, top=10, right=page.width / 2, bottom=40)
    return [Line(words=[Word(text="smoke", box=box)])]
