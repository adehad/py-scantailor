"""The files a plugin writes for the whole book, and words corrected in them."""

import os
import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from threading import Thread

import pypdfium2 as pdfium
import pytest
from loguru import logger
from scantailor_plugin.client import PluginProcess

from scantailor.core.models import ImageId, PageId
from scantailor.core.pdf_export import export_pdf
from scantailor.core.plugins.document import DocumentResult
from scantailor.core.plugins.runner import StepRunner
from scantailor.core.plugins.steps import StepsRun
from scantailor.core.plugins.words import add_words
from scantailor.core.project import PluginStep
from tests.core.fake_plugin import (
    enabled_plugin,
    write_fake_plugin,
    write_output_page,
)

BOOK = Path("plugins", "hocr-writer", "book.html")
SECOND = BOOK.with_name("book-2.html")

pytestmark = pytest.mark.usefixtures("isolated_application_settings")


class Book:
    """An output folder with two pages, and the plugin that writes hOCR."""

    def __init__(self, folder: Path) -> None:
        """Write the pages and the plugin.

        Args:
            folder (pathlib.Path): An empty folder.
        """
        self.output = folder / "out"
        self.output.mkdir()
        self.images = [
            write_output_page(self.output / f"{n}.tif") for n in ("one", "two")
        ]
        self.plugin = write_fake_plugin(folder / "writer", "hocr_writer")

    @property
    def file(self) -> Path:
        """The file the plugin writes."""
        return self.output / BOOK

    @property
    def text(self) -> str:
        """What that file holds."""
        return self.file.read_text(encoding="utf-8")

    @property
    def files(self) -> dict[PageId, Path | None]:
        """The output file of each page."""
        return {
            PageId(image_id=ImageId(file_path=image)): image for image in self.images
        }

    def runner(self, first_word: str = "page", **settings: object) -> StepRunner:
        """Prepare the plugin.

        Args:
            first_word (str): A setting that changes the words.
            **settings (object): Other settings.

        Returns:
            StepRunner: The run.
        """
        chosen = {"first_word": first_word, **settings}
        return StepRunner(enabled_plugin(self.plugin), chosen, self.output)

    def write(
        self, first_word: str = "page", **settings: object
    ) -> DocumentResult | None:
        """Run the plugin on the whole book.

        Args:
            first_word (str): As for ``runner``.
            **settings (object): As for ``runner``.

        Returns:
            DocumentResult | None: What became of its file.
        """
        result = self.runner(first_word, **settings).run_book(self.images)
        assert result.problem == ""
        return result.document

    def correct(self, old: str, new: str) -> None:
        """Change a word in the file, as the user would.

        Args:
            old (str): The word.
            new (str): What it should be.
        """
        text = self.text
        assert old in text
        self.file.write_text(text.replace(old, new), encoding="utf-8")


@pytest.fixture
def book(tmp_path: Path) -> Book:
    """Return the pages and the plugin.

    Returns:
        Book: Nothing has run yet.
    """
    return Book(tmp_path)


def test_a_corrected_word_comes_back_and_is_in_the_pdf(book, tmp_path):
    reader = enabled_plugin(write_fake_plugin(tmp_path / "reader", "hocr_reader"))
    steps = StepsRun(
        [PluginStep(plugin="hocr-writer"), PluginStep(plugin=reader.id)],
        [book.runner(), StepRunner(reader, {}, book.output, {"file": str(book.file)})],
    )
    book.write()
    book.correct(">page</span>", ">p&amp;ge fixed</span>")

    results = steps.run_book(book.files)

    pages = [(image, (300.0, 300.0)) for image in book.images]
    layers = add_words(pages, [None, None], results)
    destination = tmp_path / "book.pdf"
    export_pdf(pages, destination, text_layers=layers)
    with pdfium.PdfDocument(destination) as document:
        texts = [page.get_textpage().get_text_range() for page in document]
    assert texts == ["p&ge fixed one", "p&ge fixed two"]


def test_a_later_step_reads_the_file_that_the_same_run_wrote(book, tmp_path):
    reader = enabled_plugin(write_fake_plugin(tmp_path / "reader", "hocr_reader"))
    book.write("old")
    read = StepRunner(reader, {}, book.output, {"file": str(book.file)})

    steps = [PluginStep(plugin="hocr-writer"), PluginStep(plugin=reader.id)]
    _, result = StepsRun(steps, [book.runner("new"), read]).run_book(book.files)

    assert {lines[0].words[0].text for lines in result.lines.values()} == {"new"}


def test_the_file_of_a_limited_step_holds_only_its_own_pages(book):
    book.images.insert(1, write_output_page(book.output / "between.tif"))
    first, between, last = book.files
    step = PluginStep(plugin="hocr-writer", pages=[first, last])

    # The page the step does not use has no output.
    StepsRun([step], [book.runner()]).run_book(book.files | {between: None})

    titles = re.findall(r'id="page_(\d+)" title=.*?([a-z]+\.tif)', book.text)
    assert titles == [("1", "one.tif"), ("3", "two.tif")]


def test_a_changed_page_number_writes_the_book_again_and_reads_no_page_again(
    book, monkeypatch
):
    files = book.files
    step = PluginStep(plugin="hocr-writer", pages=list(files))
    StepsRun([step], [book.runner()]).run_book(files)
    new_page = PageId(image_id=ImageId(file_path=book.output / "cover.tif"))
    monkeypatch.setattr(PluginProcess, "find_words", None)

    (result,) = StepsRun([step], [book.runner()]).run_book({new_page: None} | files)

    assert result.failed == {}
    assert result.document == DocumentResult(written=[BOOK])
    assert re.findall(r'id="page_(\d+)"', book.text) == ["2", "3"]


def test_a_declared_entity_in_a_corrected_file_is_not_expanded(book, tmp_path):
    reader = enabled_plugin(write_fake_plugin(tmp_path / "reader", "hocr_reader"))
    book.write()
    declared = '<!DOCTYPE html [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]>'
    book.correct("<!DOCTYPE html>", declared)
    book.correct(">page</span>", ">&b;</span>")
    read = StepRunner(reader, {}, book.output, {"file": str(book.file)})

    result = read.run(book.images)

    assert result.failed == {}
    assert {lines[0].words[0].text for lines in result.lines.values()} == {"&b;"}


def test_the_file_lists_the_pages_in_order_with_paths_that_start_at_it(book):
    assert book.write() == DocumentResult(written=[BOOK])

    titles = [
        element.get("title", "").split('"')[1]
        for element in ElementTree.parse(book.file).iter()
        if element.get("class") == "ocr_page"
    ]
    assert [(book.file.parent / title).resolve() for title in titles] == book.images


def test_a_single_page_writes_no_file(book):
    result = book.runner().run(book.images[:1])

    assert result.document is None
    assert not book.file.exists()


def test_nothing_is_written_again_while_the_words_stay_the_same(book):
    book.write()
    book.correct("page", "mine")

    assert book.write() is None
    assert [file.name for file in book.file.parent.iterdir()] == ["book.html"]


def test_new_words_replace_a_file_the_user_did_not_change(book):
    book.write()

    assert book.write("other") == DocumentResult(written=[BOOK])
    assert "other" in book.text


def test_new_words_go_beside_a_changed_file_even_when_its_size_and_time_match(book):
    book.write()
    before = book.file.stat()
    book.correct("page", "mine")
    os.utime(book.file, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = book.file.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)

    for word in ("second", "third"):
        assert book.write(word) == DocumentResult(written=[SECOND], kept={BOOK: SECOND})
        assert "mine" in book.text
        assert word in (book.output / SECOND).read_text(encoding="utf-8")


def test_one_failed_page_does_not_keep_the_file_from_being_written(book):
    book.write()

    assert book.write("other", fail_on="one") == DocumentResult(written=[BOOK])
    assert "other" in book.text
    assert ">one</span>" not in book.text


def test_a_page_that_cannot_be_opened_is_left_out_of_the_file(book):
    book.images[0].write_bytes(b"not an image")

    assert book.write() == DocumentResult(written=[BOOK])
    assert "one.tif" not in book.text
    assert "two.tif" in book.text


def test_a_plugin_that_stopped_too_often_leaves_the_file_alone(book):
    book.write()

    document = book.write("other", exit_on="one two")

    assert document == DocumentResult(error="the plugin stopped too often")
    assert "page" in book.text


def test_stopping_while_the_file_is_written_keeps_the_old_one(book):
    book.write()
    job = book.runner("other", hang_on_book=True)

    def cancel_when_writing(message: str) -> None:
        if "writing the book" in message:
            Thread(target=job.cancel).start()

    handler = logger.add(cancel_when_writing)
    result = job.run_book(book.images)
    logger.remove(handler)

    assert result.cancelled
    assert result.document is None
    assert "page" in book.text
    assert [each.name for each in book.file.parent.parent.iterdir()] == ["hocr-writer"]


def test_a_folder_that_a_crash_left_is_removed_and_no_other(book):
    folder = book.output / "plugins"
    kept = [".new-hocr-writer-mine", ".new-other-abcd1234", "new-hocr-writer-abcd1234"]
    for name in (".new-hocr-writer-abcd_234", *kept):
        (folder / name).mkdir(parents=True)

    book.write()

    assert {each.name for each in folder.iterdir()} == {*kept, "hocr-writer"}


def test_a_file_is_the_users_when_the_record_is_lost(book):
    book.write()
    record = book.output / "cache" / "plugins" / "hocr-writer" / "document.json"
    record.write_text("{", encoding="utf-8")

    result = book.write("other")

    assert result.kept == {BOOK: SECOND}


def test_a_deleted_file_is_written_again(book):
    book.write()
    book.file.unlink()

    assert book.write() == DocumentResult(written=[BOOK])


def test_a_plugin_that_fails_to_write_keeps_the_old_file_and_the_words(book):
    book.write()

    result = book.runner(file_name="missing/book.html").run_book(book.images)

    assert len(result.lines) == 2
    assert "FileNotFoundError" in result.document.error
    assert "page" in book.text
    assert [each.name for each in book.file.parent.parent.iterdir()] == ["hocr-writer"]
