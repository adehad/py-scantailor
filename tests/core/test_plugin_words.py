"""How the words of plugins take the place of the source text of a PDF's pages."""

import pypdfium2 as pdfium
import pytest
from scantailor_plugin import Box, Line, Word

from scantailor.core.pdf_export import export_pdf
from scantailor.core.plugins.runner import StepResult
from scantailor.core.plugins.words import add_words
from scantailor.core.text_layer import TextLayer
from tests.core.fake_plugin import write_output_page


@pytest.fixture
def pages(tmp_path):
    """Three output pages, at a resolution the files do not have."""
    files = [write_output_page(tmp_path / f"page{n}.tif") for n in (1, 2, 3)]
    return [(file, (150.0, 150.0)) for file in files]


def saying(text: str) -> list[Line]:
    """Make the result of a page with one word.

    Args:
        text (str): The word.

    Returns:
        list[Line]: One line.
    """
    box = Box(left=10, top=10, right=150, bottom=40)
    return [Line(words=[Word(text=text, box=box)])]


def test_the_last_step_that_found_words_on_a_page_wins_and_others_keep_their_text(
    pages, tmp_path
):
    first, second, third = (file for file, _ in pages)
    source = TextLayer(b"")
    results = [
        StepResult(lines={first: saying("one"), second: saying("one")}),
        StepResult(lines={first: saying("two"), second: []}, failed={third: "no"}),
    ]

    layers = add_words(pages, [source] * 3, results)
    export_pdf(pages, tmp_path / "book.pdf", text_layers=layers)

    assert layers[2] is source
    with pdfium.PdfDocument(tmp_path / "book.pdf") as document:
        texts = [page.get_textpage().get_text_range() for page in document]
        left = document[0].get_textpage().get_charbox(0)[0]
    assert texts == ["two", "one", ""]
    # At the 300 dpi of the file the word would start 2.4 points from the left.
    assert left == pytest.approx(10 * 72 / 150, abs=0.1)
