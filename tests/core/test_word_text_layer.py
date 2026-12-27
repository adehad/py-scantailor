"""Recognised words read back from the PDF, in two independent PDF readers."""

import io
import unicodedata
from pathlib import Path

import numpy as np
import pikepdf
import pymupdf
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageFont, features
from scantailor_plugin import Box, Line, Word

from scantailor.core.pdf_export import export_pdf
from scantailor.core.word_text_layer import (
    PageWords,
    _blank_truetype,
    build_word_layers,
)

DPI = 100
WIDTH, HEIGHT = 600, 300


def page_of(*lines: str, gap: int = 10, right_to_left: bool = False) -> PageWords:
    """Lay words out along lines, 12 pixels a character.

    Args:
        *lines (str): Lines of words separated by spaces, in reading order.
        gap (int): Pixels between two words.
        right_to_left (bool): Whether each line starts at the right.

    Returns:
        PageWords: The page.
    """
    rows = []
    for row, text in enumerate(lines):
        x, words = 20, []
        for word in text.split():
            width = 12 * len(word)
            left = WIDTH - x - width if right_to_left else x
            top = 20 + 40 * row
            box = Box(left=left, top=top, right=left + width, bottom=top + 24)
            words.append(Word(text=word, box=box))
            x += width + gap
        rows.append(Line(words=words))
    return PageWords(rows, HEIGHT, (DPI, DPI))


def export(tmp_path: Path, *pages: PageWords | None) -> Path:
    """Export blank pages that carry the found words.

    Args:
        tmp_path (Path): Folder for the PDF.
        *pages (PageWords | None): The words of each page.

    Returns:
        Path: The PDF.
    """
    image = tmp_path / "page.png"
    Image.fromarray(np.full((HEIGHT, WIDTH), 255, np.uint8)).save(image)
    out = tmp_path / "out.pdf"
    layers = build_word_layers(pages)
    export_pdf([(image, DPI)] * len(pages), out, text_layers=layers)
    return out


def pdfium_text(path: Path, index: int = 0) -> str:
    """Read a page with PDFium.

    Args:
        path (Path): The PDF.
        index (int): The page.

    Returns:
        str: Its text with single spaces and composed letters.
    """
    with pdfium.PdfDocument(path) as document:
        return normalised(document[index].get_textpage().get_text_range())


def mupdf_text(path: Path, index: int = 0) -> str:
    """Read a page with MuPDF.

    Args:
        path (Path): The PDF.
        index (int): The page.

    Returns:
        str: Its text with single spaces and composed letters.
    """
    with pymupdf.open(path) as document:
        return normalised(document[index].get_text())


def normalised(text: str) -> str:
    """Make texts that differ only in spacing or in how accents are stored equal.

    Args:
        text (str): Any text.

    Returns:
        str: The text to compare.
    """
    return unicodedata.normalize("NFC", " ".join(text.split()))


@pytest.mark.parametrize("read", [pdfium_text, mupdf_text])
@pytest.mark.parametrize(
    ("line", "right_to_left"),
    [
        ("I sold a mill (1887) & 3 more.", False),
        ("naïve cafe\u0301", False),
        ("漢字 かな 한국어", False),
        ("a \U0001d49c 𐐷b", False),
        ("كتاب قديم و جدا", True),
        ("كِتَاب قَدِيم", True),
        ("سنة 1887 كتاب", True),
        ("ספר ישן", True),
        ("کتاب گچی پژو", True),
        ("ܟܬܒܐ ܥܬܝܩܐ", True),
    ],
    ids=[
        "english",
        "accents",
        "east asian",
        "outside the basic plane",
        "arabic",
        "arabic with vowels",
        "arabic with a number",
        "hebrew",
        "persian",
        "syriac",
    ],
)
def test_a_line_reads_back_as_it_was_recognised(tmp_path, read, line, right_to_left):
    path = export(tmp_path, page_of(line, right_to_left=right_to_left))

    assert read(path) == normalised(line)


@pytest.mark.parametrize("word", ["بِسْمِ", "ص٢٥", "(كتاب)", "שָׁלוֹם"])
def test_pdfium_reads_marks_digits_and_brackets_inside_a_right_to_left_word(
    tmp_path, word
):
    """MuPDF reorders these words by its own rules, so only PDFium is asked."""
    path = export(tmp_path, page_of(f"{word} قديم", right_to_left=True))

    assert pdfium_text(path) == normalised(f"{word} قديم")


@pytest.mark.parametrize("read", [pdfium_text, mupdf_text])
@pytest.mark.parametrize("gap", [0, -6], ids=["touching", "overlapping"])
@pytest.mark.parametrize(
    ("line", "right_to_left"), [("one two", False), ("كتاب قديم", True)]
)
def test_words_without_a_gap_stay_separate(tmp_path, read, gap, line, right_to_left):
    path = export(tmp_path, page_of(line, gap=gap, right_to_left=right_to_left))

    assert read(path) == line


def test_each_word_sits_over_its_box(tmp_path):
    page = page_of("one three", "كتاب")
    path = export(tmp_path, page)

    with pymupdf.open(path) as document:
        found = [word[:4] for word in document[0].get_text("words")]

    boxes = [word.box for line in page.lines for word in line.words]
    expected = [(b.left, b.top, b.right, b.bottom) for b in boxes]
    points = np.array(expected) * 72 / DPI
    np.testing.assert_allclose(found, points, atol=0.5)


def test_pages_share_one_font_and_a_page_without_words_has_no_layer(tmp_path):
    path = export(tmp_path, page_of("one"), None, page_of(), page_of("two"))

    assert [pdfium_text(path, i) for i in range(4)] == ["one", "", "", "two"]
    with pikepdf.open(path) as document:
        fonts = {document.pages[i].Resources.Font["/STO"].objgen for i in (0, 3)}
    assert len(fonts) == 1


def test_the_font_paints_nothing_even_when_text_is_made_visible(tmp_path):
    path = export(tmp_path, page_of("one two"))
    with pikepdf.open(path, allow_overwriting_input=True) as document:
        contents = document.pages[0].Contents
        text = contents.read_bytes().partition(b"\nQ\n")[0] + b"\nQ\n"
        contents.write(text.replace(b"3 Tr", b"0 Tr"))
        document.save(path)

    with pdfium.PdfDocument(path) as document:
        assert document[0].render().to_numpy().min() == 255


@pytest.mark.skipif(not features.check("freetype2"), reason="Pillow has no FreeType")
def test_the_embedded_font_file_loads():
    font = ImageFont.truetype(io.BytesIO(_blank_truetype()), 20)

    assert font.getlength("a") == 20
