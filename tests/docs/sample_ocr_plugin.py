"""An OCR plugin for the manual that knows the text of the pages it reads."""

SOURCE = """
from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import Field
from scantailor_plugin import Box, Line, PluginSettings, Word, WordsPlugin


class Settings(PluginSettings):
    language: Literal["English", "Arabic", "French"] = "English"
    min_confidence: Annotated[float, Field(ge=0, le=1, title="Lowest confidence")] = 0.3
    straighten: Annotated[bool, Field(title="Straighten lines first")] = False


plugin = WordsPlugin(
    id="example-ocr", name="Example OCR", version="1.0.0", settings=Settings
)

PAGES = {pages!r}
# Words the picture shows as uncertain.
CONFIDENCE = {{"ledger": 0.7, "neat": 0.45}}


def _runs(filled):
    edges = np.flatnonzero(np.diff(np.concatenate(([0], filled, [0])).astype(np.int8)))
    return edges.reshape(-1, 2)


def _words(ink, top, bottom, text):
    letters = _runs(ink[top:bottom].any(axis=0))
    gaps = letters[1:, 0] - letters[:-1, 1]
    # The widest gaps of a line are the spaces between its words.
    ends = np.sort(np.argsort(gaps)[len(gaps) - len(text) + 1 :])
    first = [0, *(ends + 1)]
    last = [*ends, len(letters) - 1]
    for word, start, end in zip(text, first, last, strict=True):
        yield Word(
            text=word,
            confidence=CONFIDENCE.get(word, 0.95),
            box=Box(
                left=int(letters[start][0]),
                top=int(top),
                right=int(letters[end][1]),
                bottom=int(bottom),
            ),
        )


@plugin.on_page
def find_words(page, settings):
    ink = cv2.imread(str(page.image), cv2.IMREAD_GRAYSCALE) < 128
    rows = _runs(ink.any(axis=1))
    for lines in PAGES:
        if len(lines) == len(rows):
            break
    else:
        return []
    return [
        Line(words=list(_words(ink, top, bottom, text.split())))
        for (top, bottom), text in zip(rows, lines, strict=True)
    ]
"""


def sample_ocr_source(*pages: list[str]) -> str:
    """Write the plugin's code.

    Args:
        *pages (list[str]): The lines of each page from top to bottom. The plugin
            tells the pages apart by their number of lines.

    Returns:
        str: The code of ``plugin.py``.
    """
    return SOURCE.format(pages=pages)
