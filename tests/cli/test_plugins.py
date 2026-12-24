"""The plugins commands, and OCR during run and export pdf, with a fake plugin."""

import json
import os
import sys

import pikepdf
import pypdfium2 as pdfium
import pytest

from scantailor.cli.errors import ExitCode
from scantailor.cli.main import main
from scantailor.core.batch import output_file_names
from scantailor.core.image_io import list_image_pages
from scantailor.core.models import Dpi
from scantailor.core.pdf_source import PdfSource
from scantailor.core.project import OcrBlock, Project
from scantailor.core.settings import ApplicationSettings
from scantailor.core.text_geometry import TextGeometry
from scantailor.core.transformation import ImageTransformation
from tests.core.fake_ocr_plugin import write_fake_plugin, write_output_page


@pytest.fixture
def plugin_folder(tmp_path, monkeypatch):
    """A plugin folder, with an empty list of plugins and a usable helper package."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, sys.path)))
    ApplicationSettings.set_config_path(tmp_path / "config" / "settings.json")
    yield write_fake_plugin(tmp_path / "plugin")
    ApplicationSettings.reset_instance()


@pytest.fixture
def command(capsys):
    """Return a function that runs a command and returns its code and report."""

    def run(*argv):
        code = main([str(arg) for arg in argv])
        written = capsys.readouterr()
        return code, json.loads(written.out) if written.out else written.err

    return run


@pytest.fixture
def enabled(plugin_folder, command):
    """Add the fake plugin and allow it to run."""
    assert command("plugins", "add", plugin_folder, "--app-python")[0] == ExitCode.OK
    assert command("plugins", "enable", "fake-ocr")[0] == ExitCode.OK


@pytest.fixture
def processed(project_path):
    """The project with an output file per page, as if a batch had run."""
    project = Project.load(project_path)
    project.output_directory.mkdir(parents=True, exist_ok=True)
    for name in output_file_names(project.get_pages(), "LTR").values():
        write_output_page(project.output_directory / name)
    return project_path


def texts(path):
    """Return the text of each page of a PDF."""
    with pdfium.PdfDocument(path) as document:
        return [page.get_textpage().get_text_range() for page in document]


def test_an_added_plugin_shows_its_command_and_does_not_run_until_enabled(
    plugin_folder, command, processed, tmp_path
):
    _, report = command("plugins", "add", plugin_folder, "--app-python")

    (plugin,) = report["plugins"]
    assert plugin["enabled"] is False
    assert "scantailor_plugin serve" in plugin["commands"][0]
    code, error = command(
        "export", "pdf", processed, tmp_path / "b.pdf", "--ocr", "fake-ocr"
    )
    assert code == ExitCode.PLUGIN
    assert "not enabled" in error
    assert not (tmp_path / "b.pdf").exists()


def test_a_plugin_whose_folder_is_gone_is_listed_with_the_reason(
    enabled, plugin_folder, command
):
    (plugin_folder / "scantailor-plugin.json").unlink()

    code, report = command("plugins", "list")

    assert code == ExitCode.OK
    assert "is missing" in report["plugins"][0]["problem"]


def test_a_plugin_can_be_turned_off_and_removed_but_its_folder_stays(
    enabled, plugin_folder, command
):
    _, report = command("plugins", "disable", "fake-ocr")
    assert not report["plugins"][0]["enabled"]

    _, report = command("plugins", "remove", "fake-ocr")
    assert report["plugins"] == []
    assert plugin_folder.is_dir()


def test_export_writes_the_words_the_plugin_finds(
    enabled, command, processed, tmp_path
):
    pdf = tmp_path / "book.pdf"

    code, report = command(
        *("export", "pdf", processed, pdf),
        *("--ocr", "fake-ocr", "--ocr-set", "word=كتاب"),
    )

    assert code == ExitCode.OK
    assert report["ocr"] == {
        "plugin": "fake-ocr",
        "pages": 2,
        "without_words": [],
        "failed": {},
    }
    assert texts(pdf) == ["كتاب", "كتاب"]


def test_export_names_the_pages_it_found_no_words_on(
    enabled, processed, command, tmp_path
):
    code, report = command(
        "export", "pdf", processed, tmp_path / "book.pdf",
        "--ocr", "fake-ocr", "--ocr-set", "word=none",
    )  # fmt: skip

    assert code == ExitCode.OK
    assert report["ocr"]["pages"] == 0
    assert len(report["ocr"]["without_words"]) == 2


def test_export_uses_the_plugin_saved_in_the_project(
    enabled, command, processed, tmp_path
):
    project = Project.load(processed)
    project.plugin_blocks = [OcrBlock(plugin="fake-ocr", settings={"word": "saved"})]
    project.save(processed)

    command("export", "pdf", processed, tmp_path / "book.pdf")

    assert texts(tmp_path / "book.pdf") == ["saved", "saved"]


def test_a_path_in_a_project_is_ignored_and_one_on_the_command_line_is_used(
    enabled, command, processed, tmp_path
):
    project = Project.load(processed)
    chosen = {"word": "program", "program": "theirs"}
    project.plugin_blocks = [OcrBlock(plugin="fake-ocr", settings=chosen)]
    project.save(processed)
    export = ("export", "pdf", processed, tmp_path / "book.pdf", "--ocr", "fake-ocr")

    command(*export)
    assert texts(tmp_path / "book.pdf") == ["none", "none"]

    command(*export, "--ocr-set", "program=mine")
    assert texts(tmp_path / "book.pdf") == ["mine", "mine"]


def test_a_project_with_a_missing_plugin_can_be_exported_without_ocr(
    plugin_folder, command, processed, tmp_path
):
    project = Project.load(processed)
    project.plugin_blocks = [OcrBlock(plugin="gone")]
    project.save(processed)
    export = ("export", "pdf", processed, tmp_path / "book.pdf")

    assert command(*export)[0] != ExitCode.OK
    assert command(*export, "--no-ocr")[0] == ExitCode.OK


def test_a_page_that_fails_is_exported_without_text_and_reported(
    enabled, command, processed, tmp_path
):
    code, report = command(
        *("export", "pdf", processed, tmp_path / "book.pdf"),
        *("--ocr", "fake-ocr", "--ocr-set", "on_second_page=fail"),
    )

    assert code == ExitCode.FAILED
    assert list(report["ocr"]["failed"]) == ["page_02.tif"]
    assert texts(tmp_path / "book.pdf") == ["hello", ""]


def add_source_text(project_path, folder):
    """Give the first page a source PDF that says "source".

    Args:
        project_path (pathlib.Path): The project to change.
        folder (pathlib.Path): Where to write the PDF.
    """
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(72, 24))
    font = pikepdf.Dictionary(
        Type=pikepdf.Name.Font,
        Subtype=pikepdf.Name.Type1,
        BaseFont=pikepdf.Name.Helvetica,
    )
    page.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
    page.Contents = pdf.make_stream(b"BT /F1 8 Tf 10 10 Td (source) Tj ET")
    pdf.save(folder / "source.pdf")
    project = Project.load(project_path)
    first = project.get_pages()[0]
    file = first.image_id.file_path
    project.pdf_sources = [
        PdfSource(
            pdf_path=folder / "source.pdf",
            dpi=300,
            pages_dir=file.parent,
            pages={file.name: 0},
        )
    ]
    dpi = Dpi.uniform(300)
    whole_page = ImageTransformation.from_size(300, 100, dpi)
    geometry = TextGeometry.of(whole_page, dpi)
    project.set_text_geometry(first, geometry.model_dump(mode="json"))
    project.save(project_path)


@pytest.mark.parametrize(
    ("options", "expected"),
    [((), ["source", "hello"]), (("--ocr-replace-text",), ["hello", "hello"])],
    ids=["kept", "replaced"],
)
def test_a_page_with_source_text_keeps_it_unless_replacement_is_on(
    enabled, command, processed, tmp_path, options, expected
):
    add_source_text(processed, tmp_path)

    command(
        *("export", "pdf", processed, tmp_path / "book.pdf"),
        *("--ocr", "fake-ocr", *options),
    )

    assert texts(tmp_path / "book.pdf") == expected


def test_an_export_without_ocr_does_not_carry_source_text(processed, command, tmp_path):
    add_source_text(processed, tmp_path)

    _, report = command("export", "pdf", processed, tmp_path / "book.pdf")

    assert report["ocr"] is None
    assert texts(tmp_path / "book.pdf") == ["", ""]


def test_settings_without_a_plugin_are_refused(processed, command, tmp_path):
    code, error = command(
        "export", "pdf", processed, tmp_path / "book.pdf", "--ocr-set", "word=x"
    )

    assert code == ExitCode.USAGE
    assert "--ocr ID" in error


def test_a_malformed_plugin_id_is_reported_as_not_installed(
    plugin_folder, processed, command, tmp_path
):
    code, error = command(
        "export", "pdf", processed, tmp_path / "book.pdf", "--ocr", "Fake_OCR"
    )

    assert code == ExitCode.PLUGIN
    assert "not installed" in error


@pytest.mark.slow
def test_run_saves_words_and_text_geometry_for_the_export(
    enabled, command, project_path, tmp_path, plugin_folder
):
    code, report = command("run", project_path, "--workers", "1", "--ocr", "fake-ocr")

    assert code == ExitCode.OK
    assert report["ocr"]["pages"] == 2
    project = Project.load(project_path)
    assert project.plugin_blocks == []
    assert all(project.text_geometry_of(page) for page in project.get_pages())


def test_check_reads_the_words_back_from_a_pdf(plugin_folder, command):
    code, report = command("plugins", "check", plugin_folder, "--app-python")

    # The fake plugin finds a word on the blank sample page too.
    assert code == ExitCode.OK
    assert [step["name"] for step in report["steps"]][-1] == "PDF"
    assert {step["status"] for step in report["steps"]} == {"passed"}


def test_check_reports_a_missing_manifest_as_a_failed_step(
    enabled, plugin_folder, command
):
    (plugin_folder / "scantailor-plugin.json").unlink()

    _, report = command("plugins", "check", "fake-ocr")

    assert not report["passed"]
    assert report["steps"][0]["status"] == "failed"


def test_check_refuses_a_folder_that_now_holds_another_plugin(
    enabled, plugin_folder, command
):
    for name in ("plugin.py", "scantailor-plugin.json"):
        file = plugin_folder / name
        file.write_text(file.read_text().replace("fake-ocr", "other-ocr"))

    code, error = command("plugins", "check", "fake-ocr")

    assert code == ExitCode.PLUGIN
    assert "now holds the plugin 'other-ocr'" in error


def test_check_uses_the_python_named_on_the_command_line(enabled, command, tmp_path):
    code, error = command(
        "plugins", "check", "fake-ocr", "--python", tmp_path / "other"
    )

    assert code == ExitCode.PLUGIN
    assert "there is no Python at" in error


def test_check_marks_the_words_on_an_image_of_the_users(enabled, command, tmp_path):
    scan = write_output_page(tmp_path / "scan.tif")
    marked = tmp_path / "marked.png"

    _, report = command("plugins", "check", "fake-ocr", "--page", scan, marked)

    assert report["page_words"] == 1
    _, metadata = list_image_pages(marked)[0]
    assert (metadata.width, metadata.height) == (300, 100)


def test_check_of_a_folder_asks_what_should_run_it(plugin_folder, command):
    code, error = command("plugins", "check", plugin_folder)

    assert code == ExitCode.USAGE
    assert "--app-python" in error
