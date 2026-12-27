"""A plugin that can exit, fork and hang."""

import os
import subprocess
import sys
import threading
import time

from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin


class Settings(PluginSettings):
    word: str = "hello"


plugin = WordsPlugin(id="fake-ocr", name="Fake", version="1.2", settings=Settings)


@plugin.on_page
def find_words(page: Page, settings: Settings) -> list[Line]:
    started_by = os.getpid()
    print("asked for", settings.word)
    if settings.word == "exit":
        os._exit(3)
    if settings.word == "crash":
        raise RuntimeError("no engine")
    if settings.word == "orphan" and os.fork():  # type: ignore[attr-defined]
        os._exit(3)
    if settings.word == "orphan":
        while os.getppid() == started_by:
            time.sleep(0.01)
        print("orphan ready")
        threading.Event().wait()
    if settings.word == "hang":
        code = "import time; print('child ready', flush=True); time.sleep(600)"
        subprocess.run([sys.executable, "-c", code])
        threading.Event().wait()
    box = Box(left=0, top=0, right=page.width, bottom=page.height)
    return [Line(words=[Word(text=settings.word, box=box)])]
