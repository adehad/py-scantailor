"""Finds the first word of the sample page."""

import sys

from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin


class Settings(PluginSettings):
    shift: int = 0
    ink: bool = True
    stop_here: bool = False


plugin = WordsPlugin(id="reader", name="Reader", version="1", settings=Settings)


@plugin.on_page
def find_words(page: Page, settings: Settings) -> list[Line]:
    if settings.stop_here:
        sys.breakpointhook()
    if file := page.debug_image("threshold"):
        file.write_bytes(page.image.read_bytes())
    if "words" not in page.image.name:
        return []
    left = 130 + settings.shift
    box = Box(left=left, top=130, right=left + 70, bottom=170)
    return [Line(words=[Word(text="The", box=box, confidence=0.456)])]
