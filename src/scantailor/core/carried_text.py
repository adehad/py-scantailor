"""Carry the text of a project's source PDFs over to its output pages."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from scantailor.core.batch import RenderInfo
from scantailor.core.models import Dpi, PageId
from scantailor.core.project import PageOutputRecord, Project
from scantailor.core.text_geometry import TextGeometry, TextLayerJob

if TYPE_CHECKING:
    from scantailor.core.text_layer import TextLayer


def remember_text_geometry(
    project: Project, render_info: Mapping[PageId, RenderInfo]
) -> None:
    """Store how the pages a batch wrote relate to their source pages.

    Args:
        project (Project): The project to store it in.
        render_info (Mapping[PageId, RenderInfo]): ``BatchResult.render_info``.
    """
    for page, info in render_info.items():
        geometry = TextGeometry.of(
            info.transformation,
            info.output_dpi,
            dewarped=info.was_dewarped,
            dewarp=info.dewarp,
        )
        project.set_text_geometry(page, geometry.model_dump(mode="json"))


def records_with_text_geometry(project: Project) -> dict[PageId, PageOutputRecord]:
    """List the output files a batch may keep without losing source text.

    Args:
        project (Project): The project.

    Returns:
        dict[PageId, PageOutputRecord]: Its output records, except those of pages
            from a PDF whose geometry was never stored. Rendering stores it.
    """
    return {
        page: record
        for page, record in project.output_record_map().items()
        if project.source_of(page.image_id.file_path) is None
        or project.text_geometry_of(page) is not None
    }


def carried_text_layers(
    project: Project, pages: Sequence[PageId]
) -> list[TextLayer | None]:
    """Build the text layers that output pages take from their source PDF.

    Args:
        project (Project): The project, with the geometry a batch stored.
        pages (Sequence[PageId]): The output pages.

    Returns:
        list[TextLayer | None]: One per page. None when the page has no source PDF
            on disk, no stored geometry, or no text there.
    """
    # Loads the PDF libraries, which storing the geometry does without.
    from scantailor.core.text_layer import build_text_layers

    jobs = [_job_of(project, page) for page in pages]
    built = iter(build_text_layers([job for job in jobs if job is not None]))
    return [None if job is None else next(built) for job in jobs]


def _job_of(project: Project, page: PageId) -> TextLayerJob | None:
    file = page.image_id.file_path
    source = project.source_of(file)
    stored = project.text_geometry_of(page)
    if source is None or stored is None or not source.is_available:
        return None
    index = source.page_index(file)
    if index is None:
        return None
    geometry = TextGeometry.model_validate(stored)
    return geometry.job(source.pdf_path, index, Dpi.uniform(source.dpi))
