"""How the words of a plugin join the source text of a PDF's pages."""

from collections.abc import Callable
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from scantailor.core.pdf_export import export_pdf
from scantailor.core.plugins.environments import ApplicationEnvironment
from scantailor.core.plugins.ocr_runner import OcrRunner
from scantailor.core.plugins.ocr_text import add_recognised_text
from scantailor.core.plugins.registry import RegisteredPlugin
from scantailor.core.text_layer import TextLayer
from tests.core.fake_ocr_plugin import write_fake_plugin, write_output_page


@pytest.fixture
def runner(tmp_path: Path) -> Callable[..., OcrRunner]:
    """Return a function that prepares a run with the given settings."""
    plugin = RegisteredPlugin(
        id="fake-ocr",
        folder=write_fake_plugin(tmp_path / "plugin"),
        environment=ApplicationEnvironment(),
        enabled=True,
    )
    return lambda **settings: OcrRunner(plugin, settings, tmp_path)


def test_words_follow_the_resolution_the_page_has_in_the_pdf(runner, tmp_path):
    # The file says 300 dpi, at which the word would start 2.4 points from the left.
    pages = [(write_output_page(tmp_path / "page1.tif"), (150.0, 150.0))]

    layers, _ = add_recognised_text(pages, [None], runner())
    export_pdf(pages, tmp_path / "book.pdf", text_layers=layers)

    with pdfium.PdfDocument(tmp_path / "book.pdf") as document:
        left = document[0].get_textpage().get_charbox(0)[0]
    assert left == pytest.approx(10 * 72 / 150, abs=0.1)


def test_replacing_keeps_the_source_text_of_a_page_the_plugin_fails_on(
    runner, tmp_path
):
    files = [write_output_page(tmp_path / f"page{n}.tif") for n in (1, 2)]
    source = [TextLayer(b""), TextLayer(b"")]

    layers, result = add_recognised_text(
        [(file, (300.0, 300.0)) for file in files],
        source,
        runner(on_second_page="fail"),
        replace=True,
    )

    assert list(result.failed) == [files[1]]
    assert layers[0] is not source[0]
    assert layers[1] is source[1]
