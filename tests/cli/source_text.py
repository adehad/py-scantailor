"""Give a project's page a source PDF that has text."""

from pathlib import Path

import pikepdf

from scantailor.core.models import Dpi
from scantailor.core.pdf_source import PdfSource
from scantailor.core.project import Project
from scantailor.core.text_geometry import TextGeometry
from scantailor.core.transformation import ImageTransformation


def write_text_pdf(path: Path, size: tuple[int, int], *lines: str) -> Path:
    """Write a PDF of one page with lines of real text.

    Args:
        path (pathlib.Path): The file.
        size (tuple[int, int]): Width and height of the page in points.
        *lines (str): Its lines from bottom to top, in 8 point type.

    Returns:
        pathlib.Path: The file.
    """
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=size)
    font = pikepdf.Dictionary(
        Type=pikepdf.Name.Font,
        Subtype=pikepdf.Name.Type1,
        BaseFont=pikepdf.Name.Helvetica,
    )
    page.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
    shown = [
        f"BT /F1 8 Tf 10 {10 + 12 * row} Td ({line}) Tj ET"
        for row, line in enumerate(lines)
    ]
    page.Contents = pdf.make_stream("\n".join(shown).encode("ascii"))
    pdf.save(path)
    return path


def add_source_text(project_path: Path, folder: Path) -> None:
    """Give the first page a source PDF that says "source", as if a batch had run.

    Args:
        project_path (pathlib.Path): The project to change.
        folder (pathlib.Path): Where to write the PDF.
    """
    write_text_pdf(folder / "source.pdf", (72, 24), "source")
    project = Project.load(project_path).project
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
