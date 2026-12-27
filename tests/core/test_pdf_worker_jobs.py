"""PDF import and export jobs: guards, progress, stored geometry and cancel."""

import threading
from pathlib import Path

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest
from pikepdf import Dictionary, Name, OutlineItem

from scantailor.app.ui.pdf_worker import (
    SOURCE_FILE_NAME,
    PagePlan,
    PdfExportRequest,
    PdfSource,
    StoredTextRequest,
    TextRequest,
    export_pdf_pages,
    import_pdf_pages,
)
from scantailor.core.image_io import write_image
from scantailor.core.models import Dpi
from scantailor.core.pdf_pool import PdfCancelled
from scantailor.core.text_geometry import TextGeometry
from scantailor.core.transformation import ImageTransformation

WORDS = ["alpha", "bravo"]
DPI = Dpi.uniform(144)
SIZE = (400, 600)


def _source(path: Path, words: list[str] | None = None) -> Path:
    pdf = pikepdf.Pdf.new()
    font = pdf.make_indirect(
        Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)
    )
    for word in WORDS if words is None else words:
        page = pdf.add_blank_page(page_size=(200, 300))
        page.Resources = Dictionary(Font=Dictionary(F1=font))
        page.Contents = pdf.make_stream(
            f"BT /F1 24 Tf 40 200 Td ({word}) Tj ET".encode()
        )
    with pdf.open_outline() as outline:
        outline.root.extend([OutlineItem("One", 0), OutlineItem("Two", 1)])
    pdf.save(path)
    return path


def _images(folder: Path) -> list[Path]:
    paths = []
    for index in range(len(WORDS)):
        path = folder / f"out_{index}.tif"
        write_image(path, np.zeros(SIZE[::-1], dtype=bool), DPI)
        paths.append(path)
    return paths


def _transformation() -> ImageTransformation:
    return ImageTransformation.from_size(*SIZE, DPI)


def _plans(
    images: list[Path], source: PdfSource | None = None, text: object = None
) -> list[PagePlan]:
    plans = []
    for index, image in enumerate(images):
        request = None
        if text == "live":
            request = TextRequest(index, _transformation(), DPI, False)
        elif text == "stored":
            request = StoredTextRequest(index, TextGeometry.of(_transformation(), DPI))
        plans.append(PagePlan(image, (144.0, 144.0), request, source))
    return plans


def _page_text(path: Path, index: int) -> str:
    document = pdfium.PdfDocument(str(path))
    try:
        return document[index].get_textpage().get_text_range()
    finally:
        document.close()


def _export(
    tmp_path: Path,
    *,
    out: Path | None = None,
    carry_text: bool = True,
    text: object = "live",
    source: PdfSource | None = None,
    cancel: threading.Event | None = None,
    report: list | None = None,
):
    pdf = _source(tmp_path / "book.pdf")
    images = _images(tmp_path)
    book = source or PdfSource(pdf_path=pdf, dpi=144)
    request = PdfExportRequest(
        _plans(images, book, text),
        out or tmp_path / "out.pdf",
        sources=[book],
        carry_text=carry_text,
    )
    sink = [] if report is None else report
    return export_pdf_pages(
        request, lambda *a: sink.append(a), cancel or threading.Event()
    )


def test_the_source_pdf_is_never_overwritten_when_text_is_carried(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="replace a source PDF"):
        _export(tmp_path, out=tmp_path / "book.pdf")

    assert "alpha" in _page_text(tmp_path / "book.pdf", 0)


def test_the_source_pdf_is_never_overwritten_when_text_is_not_carried(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="replace a source PDF"):
        _export(tmp_path, out=tmp_path / "book.pdf", carry_text=False)

    assert "alpha" in _page_text(tmp_path / "book.pdf", 0)


def test_without_carry_text_the_pages_have_no_text_but_keep_the_bookmarks(
    tmp_path: Path,
) -> None:
    result = _export(tmp_path, carry_text=False)

    assert result.text_pages == 0
    assert _page_text(result.out_path, 0).strip() == ""
    with pikepdf.open(result.out_path) as pdf, pdf.open_outline() as outline:
        assert [str(item.title) for item in outline.root] == ["One", "Two"]


def test_text_is_carried_by_default(tmp_path: Path) -> None:
    result = _export(tmp_path)

    assert result.text_pages == len(WORDS)
    assert "alpha" in _page_text(result.out_path, 0)


def test_geometry_stored_with_the_project_carries_the_same_text(
    tmp_path: Path,
) -> None:
    result = _export(tmp_path, text="stored")

    assert result.text_pages == len(WORDS)
    for index, word in enumerate(WORDS):
        assert word in _page_text(result.out_path, index)


def test_the_export_reports_each_page_and_the_save(tmp_path: Path) -> None:
    report: list[tuple[int, int, str]] = []

    _export(tmp_path, report=report)

    assert report[0] == (0, 2, "Reading text")
    assert (1, 2, "Writing PDF") in report
    assert (2, 2, "Writing PDF") in report
    assert report[-1] == (2, 2, "Saving PDF")


def test_a_cancelled_export_leaves_neither_the_file_nor_a_partial_one(
    tmp_path: Path,
) -> None:
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(PdfCancelled):
        _export(tmp_path, cancel=cancel)

    assert not (tmp_path / "out.pdf").exists()
    assert not (tmp_path / "out.pdf.part").exists()


def test_a_source_pdf_that_does_not_open_still_exports_without_text(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a PDF")

    result = _export(tmp_path, source=PdfSource(pdf_path=broken, dpi=144))

    assert (result.pages, result.text_pages) == (2, 0)


def test_a_missing_source_pdf_still_exports_without_text(tmp_path: Path) -> None:
    pdf = _source(tmp_path / "book.pdf")
    source = PdfSource(pdf_path=pdf, dpi=144)
    images = _images(tmp_path)
    pdf.unlink()
    request = PdfExportRequest(
        _plans(images, source, "live"), tmp_path / "out.pdf", sources=[source]
    )

    result = export_pdf_pages(request, lambda *_: None, threading.Event())

    assert result.pages == len(WORDS)
    assert result.text_pages == 0


def _two_sources(tmp_path: Path) -> tuple[PdfSource, PdfSource, list[Path]]:
    first = PdfSource(pdf_path=_source(tmp_path / "first.pdf"), dpi=144)
    second = PdfSource(
        pdf_path=_source(tmp_path / "second.pdf", ["charlie", "delta"]), dpi=144
    )
    return first, second, _images(tmp_path)


def _two_page_plans(
    images: list[Path], first: PdfSource, second: PdfSource
) -> list[PagePlan]:
    return [
        PagePlan(
            images[0],
            (144.0, 144.0),
            TextRequest(0, _transformation(), DPI, False),
            first,
        ),
        PagePlan(
            images[1],
            (144.0, 144.0),
            TextRequest(1, _transformation(), DPI, False),
            second,
        ),
    ]


def test_each_page_carries_text_from_the_source_it_came_from(tmp_path: Path) -> None:
    first, second, images = _two_sources(tmp_path)
    request = PdfExportRequest(
        _two_page_plans(images, first, second),
        tmp_path / "out.pdf",
        sources=[first, second],
    )

    result = export_pdf_pages(request, lambda *_: None, threading.Event())

    assert result.text_pages == 2
    assert "alpha" in _page_text(result.out_path, 0)
    assert "delta" in _page_text(result.out_path, 1)


def test_a_source_pdf_that_is_gone_costs_only_the_text_of_its_own_pages(
    tmp_path: Path,
) -> None:
    first, second, images = _two_sources(tmp_path)
    Path(second.pdf_path).unlink()
    request = PdfExportRequest(
        _two_page_plans(images, first, second),
        tmp_path / "out.pdf",
        sources=[first, second],
    )

    result = export_pdf_pages(request, lambda *_: None, threading.Event())

    assert result.text_pages == 1
    assert "alpha" in _page_text(result.out_path, 0)


def test_bookmarks_are_carried_only_when_there_is_a_single_source(
    tmp_path: Path,
) -> None:
    first, second, images = _two_sources(tmp_path)
    request = PdfExportRequest(
        _two_page_plans(images, first, second),
        tmp_path / "out.pdf",
        sources=[first, second],
    )

    result = export_pdf_pages(request, lambda *_: None, threading.Event())

    with pikepdf.open(result.out_path) as pdf, pdf.open_outline() as outline:
        assert list(outline.root) == []


def test_writing_over_any_of_the_source_pdfs_is_refused(tmp_path: Path) -> None:
    first, second, images = _two_sources(tmp_path)
    request = PdfExportRequest(
        _plans(images, first, "live"),
        Path(second.pdf_path),
        sources=[first, second],
    )

    with pytest.raises(ValueError, match="replace a source PDF"):
        export_pdf_pages(request, lambda *_: None, threading.Event())

    assert "charlie" in _page_text(Path(second.pdf_path), 0)


def test_a_cancelled_import_leaves_an_earlier_import_in_the_folder(
    tmp_path: Path,
) -> None:
    pdf = _source(tmp_path / "book.pdf")
    pages = tmp_path / "book_pages"
    first = import_pdf_pages(pdf, pages, 72, lambda *_: None, threading.Event())
    before = {p.name: p.read_bytes() for p in first.images}
    cancel = threading.Event()

    with pytest.raises(PdfCancelled):
        import_pdf_pages(pdf, pages, 100, lambda *_: cancel.set(), cancel)

    assert {p.name: p.read_bytes() for p in pages.glob("page_*.png")} == before


def test_an_import_leaves_the_mapping_to_the_project_not_a_sidecar_file(
    tmp_path: Path,
) -> None:
    pdf = _source(tmp_path / "book.pdf")
    pages = tmp_path / "pages"

    imported = import_pdf_pages(pdf, pages, 72, lambda *_: None, threading.Event())

    assert imported.source.pdf_path == pdf
    assert imported.source.pages == {p.name: n for n, p in enumerate(imported.images)}
    assert not (pages / SOURCE_FILE_NAME).exists()


def test_import_reports_the_pages_as_they_are_rendered(tmp_path: Path) -> None:
    pdf = _source(tmp_path / "book.pdf")
    report: list[tuple[int, int, str]] = []

    import_pdf_pages(
        pdf, tmp_path / "pages", 72, lambda *a: report.append(a), threading.Event()
    )

    assert report == [
        (0, 2, "Rendering"),
        (1, 2, "Rendering"),
        (2, 2, "Rendering"),
    ]
