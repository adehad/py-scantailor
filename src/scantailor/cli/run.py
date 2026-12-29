"""The batch run of ``scantailor-cli run``.

Importing this module loads neither NumPy nor OpenCV, so the workers start first.
"""

from pathlib import Path

from scantailor.cli.project_file import (
    output_directory_of,
    read_project,
    restore_project_stages,
    save_project,
    warn_of_unknown_parts,
)
from scantailor.cli.reports import BatchReport, absolute
from scantailor.core.models import page_name
from scantailor.core.worker_pool import pool_size, spawn_pool, start_workers


def run_project(
    project_path: Path,
    max_workers: int,
    keep_scans: bool | None = None,
    *,
    force: bool = False,
) -> BatchReport:
    """Process every page of a project through all stages and save the result.

    An image that Page Split finds to hold two pages is processed and saved
    as its two halves. Pages that fail are reported and left out of the
    output. A page whose settings, source file and output files are unchanged
    since the last run keeps its output file. The project is saved either
    way, so detected parameters and the record of what was written are kept
    for the next run.

    Args:
        project_path (pathlib.Path): The project JSON file.
        max_workers (int): Worker processes.
        keep_scans (bool | None): As for :func:`~scantailor.core.batch.run_batch`.
        force (bool): Save even if that removes parts this version does not know.

    Returns:
        BatchReport: Counts of written, failed and cancelled pages.

    Raises:
        CliError: As :func:`~scantailor.cli.project_file.load_project`.
    """
    loaded = read_project(project_path)
    project = loaded.project
    workers = pool_size(max_workers)
    with spawn_pool(workers) as pool:
        start_workers(pool, min(workers, len(project.images)))
        # These load NumPy, OpenCV and the stages while the workers do too.
        from scantailor.core.batch import run_batch
        from scantailor.core.carried_text import (
            records_with_text_geometry,
            remember_text_geometry,
        )
        from scantailor.core.page_source import dpi_overrides_of
        from scantailor.core.propagation import (
            ProjectPageLister,
            adopt_stored_page_counts,
        )

        warn_of_unknown_parts(loaded, project_path, refuse_unknown=not force)
        stages = restore_project_stages(project, project_path)
        out_dir = output_directory_of(project, project_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        result = run_batch(
            stages,
            project.get_pages(),
            out_dir,
            layout_direction=project.layout_direction,
            max_workers=workers,
            dpi_overrides=dpi_overrides_of(project),
            executor=pool,
            file_labels=project.output_file_label_map(),
            output_records=records_with_text_geometry(project),
            page_lister=ProjectPageLister(project, stages),
            keep_scans=keep_scans,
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
    )
