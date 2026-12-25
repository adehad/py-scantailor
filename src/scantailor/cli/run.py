"""The batch run of ``scantailor-cli run``.

Importing this module loads neither NumPy nor OpenCV, so the workers start first.
"""

from collections.abc import Sequence
from pathlib import Path

from scantailor.cli.project_file import (
    output_directory_of,
    read_project,
    restore_project_stages,
    save_project,
)
from scantailor.cli.reports import BatchReport, absolute
from scantailor.core.models import page_name
from scantailor.core.worker_pool import pool_size, spawn_pool, start_workers


def run_project(
    project_path: Path,
    max_workers: int | None,
    *,
    ocr: str | None = None,
    ocr_settings: Sequence[str] = (),
    no_ocr: bool = False,
) -> BatchReport:
    """Process every page of a project through all stages and save the result.

    An image that Page Split finds to hold two pages is processed and saved
    as its two halves. Pages that fail are reported and left out of the
    output. A page whose settings, source file and output files are unchanged
    since the last run keeps its output file. The project is saved either
    way, so detected parameters and the record of what was written are kept
    for the next run. With OCR, the words of the output pages are then found and
    saved for the export.

    Args:
        project_path (pathlib.Path): The project JSON file.
        max_workers (int | None): Worker processes; the CPU count when None.
        ocr (str | None): Id of the plugin to use instead of the project's.
        ocr_settings (Sequence[str]): Settings of the plugin, as NAME=VALUE.
        no_ocr (bool): Leave the project's OCR out.

    Returns:
        BatchReport: Counts of written, failed and cancelled pages.

    Raises:
        PluginError: When the plugin cannot run. Checked before the batch, except
            for a plugin that fails to start.
    """
    project = read_project(project_path)
    workers = pool_size(max_workers)
    with spawn_pool(workers) as pool:
        start_workers(pool, min(workers, len(project.images)))
        # These load NumPy, OpenCV and the stages while the workers do too.
        from scantailor.core.batch import run_batch
        from scantailor.core.carried_text import remember_text_geometry
        from scantailor.core.page_source import dpi_overrides_of
        from scantailor.core.propagation import (
            ProjectPageLister,
            adopt_stored_page_counts,
        )

        stages = restore_project_stages(project, project_path)
        out_dir = output_directory_of(project, project_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        step = None
        if not no_ocr and (ocr or ocr_settings or project.ocr_block):
            from scantailor.cli.ocr import OcrStep

            step = OcrStep.prepare(project, out_dir, ocr, ocr_settings)
        result = run_batch(
            stages,
            project.get_pages(),
            out_dir,
            layout_direction=project.layout_direction,
            max_workers=workers,
            dpi_overrides=dpi_overrides_of(project),
            executor=pool,
            file_labels=project.output_file_label_map(),
            output_records=project.output_record_map(),
            page_lister=ProjectPageLister(project, stages),
        )
    adopt_stored_page_counts(project, stages, result.reached_images())
    project.forget_output_records(result.replaced)
    project.set_output_records(result.output_records)
    for image_id, (width, height) in result.source_sizes.items():
        project.store_source_size(image_id, width, height)
    remember_text_geometry(project, result.render_info)
    save_project(project, stages, project_path)
    return BatchReport(
        output_directory=absolute(out_dir),
        written=len(result.written),
        kept=len(result.reused),
        failed={page_name(page): error for page, error in result.failed.items()},
        cancelled=len(result.cancelled),
        ocr=None if step is None else step.recognise(project, result.written),
    )
