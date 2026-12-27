"""An OCR plugin for the manual that knows the text of the pages it reads.

``pages.json`` beside it holds the lines of each page from top to bottom, and the
pages are told apart by their number of lines.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import Field
from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin


class Settings(PluginSettings):
    language: Literal["English", "Arabic", "French"] = "English"
    min_confidence: Annotated[float, Field(ge=0, le=1, title="Lowest confidence")] = 0.3
    straighten: Annotated[bool, Field(title="Straighten lines first")] = False


plugin = WordsPlugin(
    id="example-ocr", name="Example OCR", version="1.0.0", settings=Settings
)

# Words the picture shows as uncertain.
CONFIDENCE = {"ledger": 0.7, "neat": 0.45}


def _color_of(confidence: float) -> Literal["warning", "error"] | None:
    if confidence < 0.6:
        return "error"
    return "warning" if confidence < 0.8 else None


def _runs(filled: np.ndarray) -> np.ndarray:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], filled, [0])).astype(np.int8)))
    return edges.reshape(-1, 2)


def _words(ink: np.ndarray, top: int, bottom: int, text: list[str]) -> Iterator[Word]:
    letters = _runs(ink[top:bottom].any(axis=0))
    gaps = letters[1:, 0] - letters[:-1, 1]
    # The widest gaps of a line are the spaces between its words.
    ends = np.sort(np.argsort(gaps)[len(gaps) - len(text) + 1 :])
    first = [0, *(ends + 1)]
    last = [*ends, len(letters) - 1]
    for word, start, end in zip(text, first, last, strict=True):
        confidence = CONFIDENCE.get(word, 0.95)
        yield Word(
            text=word,
            confidence=confidence,
            color=_color_of(confidence),
            box=Box(
                left=int(letters[start][0]),
                top=int(top),
                right=int(letters[end][1]),
                bottom=int(bottom),
            ),
        )


@plugin.on_page
def find_words(page: Page, settings: Settings) -> list[Line]:
    gray = cv2.imread(str(page.image), cv2.IMREAD_GRAYSCALE)
    assert gray is not None, f"cannot read {page.image}"
    ink = gray < 128
    if file := page.debug_image("threshold"):
        cv2.imwrite(str(file), np.where(ink, np.uint8(0), np.uint8(255)))
    rows = _runs(ink.any(axis=1))
    if file := page.debug_image("lines"):
        shaded = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for top, bottom in rows:
            shaded[top:bottom, :, 0] //= 2
        cv2.imwrite(str(file), shaded)
    pages = json.loads(Path(__file__).with_name("pages.json").read_text("utf-8"))
    for lines in pages:
        if len(lines) == len(rows):
            break
    else:
        return []
    return [
        Line(words=list(_words(ink, top, bottom, text.split())))
        for (top, bottom), text in zip(rows, lines, strict=True)
    ]
