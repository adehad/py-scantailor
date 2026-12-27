"""A working plugin that also prints."""

import subprocess
import sys

from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin


class Settings(PluginSettings):
    word: str = "hello"


print("printed while loading")

plugin = WordsPlugin(id="fake-ocr", name="Fake", version="1.2", settings=Settings)


@plugin.on_page
def find_words(page: Page, settings: Settings) -> list[Line]:
    print("printed for a page")
    if settings.word == "crash":
        raise RuntimeError("no engine")
    if settings.word == "invalid":
        return ["not a line"]  # type: ignore[list-item]
    if settings.word == "child":
        code = "import sys; print('from a child'); sys.exit(len(sys.stdin.read()))"
        subprocess.run([sys.executable, "-c", code], check=True)
    box = Box(left=0, top=0, right=page.width, bottom=page.height)
    return [Line(words=[Word(text=settings.word, box=box)])]
