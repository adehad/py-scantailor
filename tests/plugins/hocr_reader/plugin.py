"""Takes the words from an hOCR file that was corrected in another program.

The file may come from anyone. `HTMLParser` loads nothing it refers to and knows no
entities but those of HTML, so it can neither reach the network nor grow while it is
read.
"""

import re
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath

from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin

_LINE_CLASSES = {"ocr_line", "ocr_header", "ocr_caption", "ocr_textfloat"}
_IMAGE = re.compile(r"""\bimage\s+(["'])(.*)\1""")
_NUMBER = r"(-?\d+(?:\.\d+)?)"
_BOX = re.compile(rf"\bbbox\s+{_NUMBER}\s+{_NUMBER}\s+{_NUMBER}\s+{_NUMBER}")
_CONFIDENCE = re.compile(rf"\bx_wconf\s+{_NUMBER}")


class Settings(PluginSettings):
    file: Path = Path("corrected.html")


plugin = WordsPlugin(
    id="hocr-reader", name="hOCR reader", version="1", settings=Settings
)


@plugin.on_page
def find_words(page: Page, settings: Settings) -> list[Line]:
    """Return the words the file has for this image."""
    pages = _read(settings.file.resolve())
    if page.image.name not in pages:
        print(f"{settings.file} has no page for {page.image.name}")
    return pages.get(page.image.name, [])


@lru_cache(maxsize=1)
def _read(file: Path) -> dict[str, list[Line]]:
    """Read a file once for all pages.

    Args:
        file (Path): The hOCR file.

    Returns:
        The lines of each page, by the name of its image without folders.
    """
    parser = _Parser()
    parser.feed(file.read_text(encoding="utf-8"))
    parser.close()
    return {
        name: [Line(words=words) for words in lines if words]
        for name, lines in parser.pages.items()
    }


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.pages: dict[str, list[list[Word]]] = {}
        self._lines: list[list[Word]] = []
        self._title = ""
        self._text: list[str] = []
        # How many spans are open, counted from that of the word. 0 is outside a word.
        self._depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._depth:
            self._depth += tag == "span"
            return
        values = dict(attrs)
        classes = set((values.get("class") or "").split())
        title = values.get("title") or ""
        if "ocr_page" in classes:
            self._lines = []
            if image := _IMAGE.search(title):
                name = PurePosixPath(image[2].replace("\\", "/")).name
                self.pages[name] = self._lines
        elif classes & _LINE_CLASSES:
            self._lines.append([])
        elif "ocrx_word" in classes and tag == "span":
            self._title, self._text, self._depth = title, [], 1

    def handle_data(self, data: str) -> None:
        if self._depth:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if not self._depth or tag != "span":
            return
        self._depth -= 1
        if not self._depth:
            if not self._lines:
                self._lines.append([])
            self._lines[-1] += _words("".join(self._text), self._title)


def _words(text: str, title: str) -> list[Word]:
    """Split a text that has spaces, because a correction can join two words."""
    parts, box = text.split(), _BOX.search(title)
    if not parts or box is None:
        return []
    left, top, right, bottom = map(float, box.groups())
    if right <= left or bottom <= top:
        return []
    found = _CONFIDENCE.search(title)
    confidence = None if found is None else min(max(float(found[1]) / 100, 0), 1)
    per_letter = (right - left) / (sum(map(len, parts)) + len(parts) - 1)
    words = []
    for part in parts:
        end = left + per_letter * len(part)
        words.append(
            Word(
                text=part,
                box=Box(left=left, top=top, right=end, bottom=bottom),
                confidence=confidence,
            )
        )
        left = end + per_letter
    return words
