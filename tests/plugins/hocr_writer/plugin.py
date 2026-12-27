"""Finds words, and writes them to an hOCR file that other programs can correct.

The file is valid XML too, which gImageReader needs.
"""

import os
import threading
from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin

_HEAD = """<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
<head>
<meta charset="utf-8"/>
<title>Recognised text</title>
<meta name="ocr-capabilities"
 content="ocr_page ocr_carea ocr_par ocr_line ocrx_word"/>
</head>
<body>
"""


class Settings(PluginSettings):
    first_word: str = "page"
    file_name: str = "book.html"
    fail_on: str = ""
    exit_on: str = ""
    hang_on_book: bool = False


plugin = WordsPlugin(
    id="hocr-writer", name="hOCR writer", version="1", settings=Settings
)


@plugin.on_page
def find_words(page: Page, settings: Settings) -> list[Line]:
    """Return the first word and the name of the image, in place of real OCR."""
    if page.image.stem == settings.fail_on:
        raise RuntimeError("no engine")
    if page.image.stem in settings.exit_on.split():
        os._exit(3)
    middle = page.width / 2
    first = Box(left=10, top=10, right=middle - 5, bottom=40)
    second = Box(left=middle, top=10, right=page.width - 10, bottom=40)
    return [
        Line(
            words=[
                Word(text=settings.first_word, box=first, confidence=0.5),
                Word(text=page.image.stem, box=second, confidence=0.9),
            ]
        )
    ]


@plugin.on_document
def write_book(
    pages: list[tuple[Page, list[Line]]], folder: Path, settings: Settings
) -> None:
    """Write the whole book to one file."""
    if settings.hang_on_book:
        print("writing the book")
        threading.Event().wait()
    (folder / settings.file_name).write_text(_write(pages, folder), encoding="utf-8")


def _write(pages: Sequence[tuple[Page, list[Line]]], folder: Path) -> str:
    """Describe a book.

    Args:
        pages (Sequence[tuple[Page, list[Line]]]): The pages with their lines.
        folder (Path): Where the file will be. Paths to the images start there.

    Returns:
        The text of the file.
    """
    body = [_page(page, lines, folder) for page, lines in pages]
    return f"{_HEAD}{''.join(body)}</body>\n</html>\n"


def _page(page: Page, lines: list[Line], folder: Path) -> str:
    number = page.number
    image = Path(os.path.relpath(page.image, folder)).as_posix()
    title = (
        f'image "{image}"; bbox 0 0 {page.width} {page.height}; '
        f"ppageno {number - 1}; scan_res {page.dpi_x:.0f} {page.dpi_y:.0f}"
    )
    area = ""
    if lines:
        box = _around([word.box for line in lines for word in line.words])
        text = "".join(_line(number, place, line) for place, line in enumerate(lines))
        area = (
            f'<div class="ocr_carea" id="block_{number}_1" title="{box}">\n'
            f'<p class="ocr_par" id="par_{number}_1" title="{box}">\n'
            f"{text}</p>\n</div>\n"
        )
    return (
        f'<div class="ocr_page" id="page_{number}" title={quoteattr(title)}>\n'
        f"{area}</div>\n"
    )


def _line(number: int, place: int, line: Line) -> str:
    words = " ".join(
        _word(f"word_{number}_{place}_{index}", word)
        for index, word in enumerate(line.words)
    )
    box = _around([word.box for word in line.words])
    return (
        f'<span class="ocr_line" id="line_{number}_{place}" title="{box}">'
        f"{words}</span>\n"
    )


def _word(name: str, word: Word) -> str:
    title = _around([word.box])
    if word.confidence is not None:
        title += f"; x_wconf {word.confidence * 100:.0f}"
    return (
        f'<span class="ocrx_word" id="{name}" title="{title}">'
        f"{escape(word.text)}</span>"
    )


def _around(boxes: list[Box]) -> str:
    left = min(box.left for box in boxes)
    top = min(box.top for box in boxes)
    right = max(box.right for box in boxes)
    bottom = max(box.bottom for box in boxes)
    return f"bbox {left:.0f} {top:.0f} {right:.0f} {bottom:.0f}"
