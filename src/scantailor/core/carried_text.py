"""Carry the text of a project's source PDFs over to its output pages."""

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

from loguru import logger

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
        project (Project): The project to store it in, with the output records of
            the batch already set.
        render_info (Mapping[PageId, RenderInfo]): ``BatchResult.render_info``.
    """
    records = project.output_record_map()
    for page, info in render_info.items():
        geometry = TextGeometry.of(
            info.transformation,
            info.output_dpi,
            dewarped=info.was_dewarped,
            dewarp=info.dewarp,
        )
        record = records.get(page)
        project.set_text_geometry(
            page,
            geometry.model_dump(mode="json"),
            None if record is None else record.params_hash,
        )


def records_with_text_geometry(project: Project) -> dict[PageId, PageOutputRecord]:
    """List the output files a batch may keep without losing source text.

    Args:
        project (Project): The project.

    Returns:
        dict[PageId, PageOutputRecord]: Its output records, except those of pages
            from a PDF with no stored geometry for that output. Rendering stores it.
    """
    described = {entry.page: entry.params_hash for entry in project.text_geometry}
    return {
        page: record
        for page, record in project.output_record_map().items()
        if project.source_of(page.image_id.file_path) is None
        or described.get(page) == record.params_hash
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
            that opens, no stored geometry, or no text there.
    """
    return text_layers_of([_job_of(project, page) for page in pages])


def text_layers_of(
    jobs: Sequence[TextLayerJob | None], executor: ProcessPoolExecutor | None = None
) -> list[TextLayer | None]:
    """Build text layers, leaving out those of source PDFs that do not open.

    Args:
        jobs (Sequence[TextLayerJob | None]): One per output page, None for a page
            without text.
        executor (concurrent.futures.ProcessPoolExecutor | None): As in
            ``text_layer.build_text_layers``.

    Returns:
        list[TextLayer | None]: One per page, None where a page has no layer.
    """
    # Loads the PDF libraries, which storing the geometry does without.
    from scantailor.core.text_layer import build_text_layers

    readable = _readable({job.pdf_path for job in jobs if job is not None})
    kept = [job if job and job.pdf_path in readable else None for job in jobs]
    built = iter(
        build_text_layers([job for job in kept if job is not None], executor=executor)
    )
    return [None if job is None else next(built) for job in kept]


def _readable(paths: set[str]) -> set[str]:
    import pikepdf

    readable = set()
    for path in paths:
        try:
            pikepdf.open(path).close()
        except (pikepdf.PdfError, OSError) as error:
            logger.warning("Leaving out the text of {}: {}", path, error)
        else:
            readable.add(path)
    return readable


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
