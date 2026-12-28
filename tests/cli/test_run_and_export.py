"""A full run on two generated pages, then the PDF and TIFF exports of its output."""

from pathlib import Path

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest

from scantailor.cli.create import create_project
from scantailor.cli.errors import CliError, ExitCode
from scantailor.cli.main import main
from scantailor.cli.operations import (
    export_pdf_file,
    export_tiff_files,
    project_status,
)
from scantailor.cli.run import run_project
from scantailor.core.batch import output_file_names
from scantailor.core.carried_text import records_with_text_geometry
from scantailor.core.image_io import write_image
from scantailor.core.models import Dpi, ImageId, SubPage
from scantailor.core.project import Project
from scantailor.core.stage_params import collect_stage_params
from scantailor.core.stage_sequence import StageSequence
from scantailor.filters.output.color_options import ColorCommonOptions
from scantailor.filters.select_content.content_box import ContentBox
from tests.cli.source_text import add_source_text, write_text_pdf


def texts(path: Path) -> list[str]:
    """Return the text of each page of a PDF.

    Args:
        path (pathlib.Path): The PDF.

    Returns:
        list[str]: One per page.
    """
    with pdfium.PdfDocument(path) as document:
        return [page.get_textpage().get_text_range() for page in document]


def write_blank_output(project_path: Path) -> None:
    """Write a blank processed file for every page of a project.

    Args:
        project_path (pathlib.Path): The project.
    """
    project = Project.load(project_path).project
    project.output_directory.mkdir(parents=True, exist_ok=True)
    for name in output_file_names(project.get_pages(), "LTR").values():
        blank = np.zeros((100, 300), dtype=bool)
        write_image(project.output_directory / name, blank, Dpi.uniform(300))


def test_export_before_run_has_nothing_to_write(
    project_path: Path, tmp_path: Path
) -> None:
    with pytest.raises(CliError) as refused:
        export_pdf_file(project_path, tmp_path / "book.pdf", "jbig2")

    assert refused.value.code == ExitCode.NOTHING_TO_EXPORT
    assert not (tmp_path / "book.pdf").exists()


def test_tiff_export_before_run_has_nothing_to_copy(
    project_path: Path, tmp_path: Path
) -> None:
    with pytest.raises(CliError) as refused:
        export_tiff_files(project_path, tmp_path / "tiffs")

    assert refused.value.code == ExitCode.NOTHING_TO_EXPORT


@pytest.mark.parametrize("target", ["project", "source PDF", "scan", "processed file"])
def test_pdf_export_never_replaces_a_file_of_the_project(
    project_path, tmp_path, target
):
    write_blank_output(project_path)
    add_source_text(project_path, tmp_path)
    project = Project.load(project_path).project
    destination = {
        "project": project_path,
        "source PDF": project.pdf_sources[0].pdf_path,
        "scan": project.images[0].id.file_path,
        "processed file": project.output_directory / "page_01.tif",
    }[target]
    before = destination.read_bytes()

    with pytest.raises(CliError, match="would replace") as refused:
        export_pdf_file(project_path, destination, "jbig2")

    assert refused.value.code == ExitCode.PROJECT
    assert destination.read_bytes() == before


def test_tiff_export_into_the_folder_of_the_scans_leaves_every_scan_alone(
    project_path, sample_scans
):
    write_blank_output(project_path)
    project = Project.load(project_path).project
    scan = sample_scans / "page_02.tif"
    scan.write_bytes(b"the original scan")
    project.images[1].id = ImageId(file_path=scan)
    project.save(project_path)

    with pytest.raises(CliError, match=r"page_02\.tif"):
        export_tiff_files(project_path, sample_scans)

    assert scan.read_bytes() == b"the original scan"
    assert not (sample_scans / "page_01.tif").exists()


def test_pdf_export_of_a_right_to_left_project_says_so_and_starts_with_the_right_half(
    project_path, tmp_path
):
    project = Project.load(project_path).project
    project.layout_direction = "RTL"
    project.images = [project.images[0].model_copy(update={"num_sub_pages": 2})]
    project.save(project_path)
    widths = {SubPage.LEFT_PAGE: 100, SubPage.RIGHT_PAGE: 200}
    names = output_file_names(project.get_pages(), "RTL")
    project.output_directory.mkdir(parents=True, exist_ok=True)
    for page, name in names.items():
        blank = np.zeros((50, widths[page.sub_page]), dtype=bool)
        write_image(project.output_directory / name, blank, Dpi.uniform(72))
    destination = tmp_path / "book.pdf"

    export_pdf_file(project_path, destination, "g4")

    with pikepdf.open(destination) as pdf:
        assert pdf.Root.ViewerPreferences.Direction == pikepdf.Name.R2L
        assert [round(float(page.mediabox[2])) for page in pdf.pages] == [200, 100]


def test_pdf_export_keeps_the_text_of_the_source_pdf(project_path, tmp_path):
    write_blank_output(project_path)
    add_source_text(project_path, tmp_path)

    export_pdf_file(project_path, tmp_path / "book.pdf", "jbig2")

    assert texts(tmp_path / "book.pdf") == ["source", ""]

    bare = tmp_path / "bare.pdf"
    main(["export", "pdf", str(project_path), str(bare), "--no-text-layer"])

    assert texts(bare) == ["", ""]


def test_pdf_export_leaves_out_the_text_of_a_source_pdf_that_does_not_open(
    project_path, tmp_path, log_messages
):
    write_blank_output(project_path)
    add_source_text(project_path, tmp_path)
    (tmp_path / "source.pdf").write_bytes(b"not a PDF")

    report = export_pdf_file(project_path, tmp_path / "book.pdf", "jbig2")

    assert report.exported == 2
    assert texts(tmp_path / "book.pdf") == ["", ""]
    assert any("Leaving out the text" in message for message in log_messages)


@pytest.mark.slow
def test_run_stores_what_the_export_needs_to_keep_the_source_text(tmp_path):
    lines = [f"line number {n} of the page" for n in range(12)]
    source = write_text_pdf(tmp_path / "book.pdf", (150, 170), *lines)
    path = tmp_path / "proj" / "project.json"
    create_project(
        source,
        path,
        dpi=None,
        layout_direction="LTR",
        output_directory=None,
        pages_directory=None,
        force=False,
    )
    run_project(path, max_workers=1)
    project = Project.load(path).project
    assert len(records_with_text_geometry(project)) == 1
    # A version that does not store it wrote the page last.
    (geometry,) = project.text_geometry
    project.set_text_geometry(geometry.page, geometry.geometry)
    project.save(path)

    report = run_project(path, max_workers=1)
    export_pdf_file(path, tmp_path / "out.pdf", "jbig2")

    assert report.kept == 0
    (text,) = texts(tmp_path / "out.pdf")
    assert all(line in text for line in lines)


def _run_and_export(folder, size, lines, edit):
    """Run a project made from a one-page PDF and export it.

    Args:
        folder (pathlib.Path): An empty folder.
        size (tuple[int, int]): Width and height of the page in points.
        lines (list[tuple[int, int, str]]): Left end of the baseline, in points
            from the bottom left corner, and the words.
        edit (Callable[[Project, StageSequence], None]): Changes the settings.

    Returns:
        pathlib.Path: The exported PDF. The project is proj/project.json.
    """
    source = write_text_pdf(folder / "book.pdf", size)
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        shown = [f"BT /F1 12 Tf {x} {y} Td ({words}) Tj ET" for x, y, words in lines]
        pdf.pages[0].Contents = pdf.make_stream("\n".join(shown).encode("ascii"))
        pdf.save(source)
    path = folder / "proj" / "project.json"
    create_project(
        source,
        path,
        dpi=None,
        layout_direction="LTR",
        output_directory=None,
        pages_directory=None,
        force=False,
    )
    project, stages = Project.load(path).project, StageSequence()
    edit(project, stages)
    project.stage_params = collect_stage_params(stages, project.get_pages())
    project.save(path)
    run_project(path, max_workers=1)
    export_pdf_file(path, folder / "out.pdf", "jbig2")
    return folder / "out.pdf"


def _ink_and_text_box(path):
    """Measure where the first page of a PDF shows ink and where it has text.

    Args:
        path (pathlib.Path): The PDF.

    Returns:
        tuple[list[float], list[float]]: Left, bottom, right and top in points.
    """
    with pdfium.PdfDocument(path) as document:
        page = document[0]
        ys, xs = np.nonzero(page.render(scale=1).to_numpy()[:, :, 0] < 128)
        height = page.get_height()
        ink = [xs.min(), height - ys.max(), xs.max(), height - ys.min()]
        textpage = page.get_textpage()
        boxes = np.array(
            [textpage.get_charbox(index) for index in range(textpage.count_chars())]
        )
        boxes = boxes[boxes[:, 2] > boxes[:, 0]]
        return ink, [*boxes[:, :2].min(axis=0), *boxes[:, 2:].max(axis=0)]


@pytest.mark.slow
@pytest.mark.parametrize("degrees", [90, 180, 270])
def test_text_of_a_page_turned_by_fix_orientation_lies_on_its_ink(tmp_path, degrees):
    def turn(project, stages):
        (page,) = project.get_pages()
        stages.fix_orientation_filter.settings.load_params(
            page.image_id, {"degrees": degrees}
        )
        stages.deskew_filter.set_manual_angle(page, 0.0)

    size = (300, 400) if degrees == 180 else (400, 300)
    lines = [(40, 250 - 18 * row, "in the first corner only") for row in range(6)]
    exported = _run_and_export(tmp_path, size, lines, turn)

    ink, text = _ink_and_text_box(exported)
    assert text == pytest.approx(ink, abs=4)

    # As stored by a version that did not say how the page was turned.
    project_path = tmp_path / "proj" / "project.json"
    project = Project.load(project_path).project
    for entry in project.text_geometry:
        del entry.geometry["rotation"]
    project.save(project_path)
    export_pdf_file(project_path, exported, "jbig2")
    assert _ink_and_text_box(exported)[1] == pytest.approx(ink, abs=4)


@pytest.mark.slow
@pytest.mark.parametrize("fill_margins", [True, False])
def test_export_has_a_word_in_the_margin_only_when_output_shows_it(
    tmp_path, fill_margins
):
    body = [(40, 100 + 16 * row, "words in the body") for row in range(6)]

    def crop_to_body(project, stages):
        (page,) = project.get_pages()
        image = project.images[0].metadata
        scale = image.dpi.horizontal / 72
        stages.deskew_filter.set_manual_angle(page, 0.0)
        stages.select_content_filter.set_manual_content(
            page,
            ContentBox(
                x=30 * scale,
                y=image.height - 200 * scale,
                width=180 * scale,
                height=110 * scale,
            ),
        )
        settings = stages.output_filter.settings
        options = ColorCommonOptions(fill_margins=fill_margins)
        settings.set_params(page, settings.get_params(page).with_color_common(options))

    lines = [*body, (40, 204, "margin"), (40, 270, "header")]
    (text,) = texts(_run_and_export(tmp_path, (300, 300), lines, crop_to_body))

    assert text.count("words in the body") == len(body)
    assert ("margin" in text) is not fill_margins
    assert "header" not in text


@pytest.mark.slow
def test_each_half_of_a_spread_is_exported_with_its_own_text(tmp_path):
    rows = [100 + 20 * row for row in range(12)]

    def split_without_filling(project, stages):
        project.images = [project.images[0].model_copy(update={"num_sub_pages": 2})]
        settings = stages.output_filter.settings
        options = ColorCommonOptions(fill_margins=False, fill_offcut=False)
        for page in project.get_pages():
            params = settings.get_params(page).with_color_common(options)
            settings.set_params(page, params)

    # Near enough to the fold for the margin of one half to reach into the other.
    lines = [
        *((165, y, "this line is on the left") for y in rows),
        *((304, y, "this line is on the right") for y in rows),
    ]
    left, right = texts(
        _run_and_export(tmp_path, (600, 400), lines, split_without_filling)
    )

    assert left.splitlines() == ["this line is on the left"] * len(rows)
    assert right.splitlines() == ["this line is on the right"] * len(rows)


@pytest.mark.slow
def test_run_writes_one_tiff_per_page_and_status_reports_them(
    project_path: Path, log_messages: list[str]
) -> None:
    report = run_project(project_path, max_workers=1)

    batch_lines = [line for line in log_messages if line.lower().startswith("batch")]
    assert [line.split(":")[0] for line in batch_lines] == ["batch start", "batch end"]
    assert report.written == 2
    assert report.failed == {}
    assert report.cancelled == 0
    status = project_status(project_path)
    assert status.outputs_present == 2
    assert all(Path(page.output or "").is_file() for page in status.pages)


@pytest.mark.slow
def test_pdf_export_after_run_has_one_page_per_scan(
    project_path: Path, tmp_path: Path
) -> None:
    run_project(project_path, max_workers=1)
    destination = tmp_path / "exports" / "book.pdf"

    report = export_pdf_file(project_path, destination, "jbig2")

    assert report.exported == 2
    assert report.skipped == []
    with pikepdf.open(destination) as pdf:
        assert len(pdf.pages) == 2


@pytest.mark.slow
def test_tiff_export_after_run_copies_the_processed_files(
    project_path: Path, tmp_path: Path
) -> None:
    run_project(project_path, max_workers=1)
    destination = tmp_path / "tiffs"

    report = export_tiff_files(project_path, destination)

    assert report.exported == 2
    assert sorted(path.name for path in destination.iterdir()) == [
        "page_01.tif",
        "page_02.tif",
    ]


@pytest.mark.slow
def test_run_saves_the_new_size_of_a_replaced_scan(project_path: Path) -> None:
    project = Project.load(project_path).project
    first = project.images[0]
    width, height = first.metadata.width, first.metadata.height
    first.metadata = first.metadata.model_copy(
        update={"width": width + 7, "height": height + 5}
    )
    project.save(project_path)

    run_project(project_path, max_workers=1)

    stored = Project.load(project_path).project.images[0].metadata
    assert (stored.width, stored.height) == (width, height)
