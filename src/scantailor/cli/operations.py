"""The project commands apart from the batch run: status, stage options and exports."""

import json
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from scantailor.cli.errors import CliError, ExitCode
from scantailor.cli.project_file import (
    load_project,
    output_directory_of,
    save_project,
)
from scantailor.cli.reports import (
    ExportReport,
    OptionsReport,
    PageStatus,
    ProjectStatus,
    absolute,
)
from scantailor.core.batch import output_file_names
from scantailor.core.carried_text import carried_text_layers
from scantailor.core.image_io import list_image_pages
from scantailor.core.models import PageId, page_name
from scantailor.core.pdf_export import BilevelCodec, export_pdf
from scantailor.core.project import Project
from scantailor.core.replaced_files import find_overwritten
from scantailor.core.stage_params import (
    STAGE_DEFAULT_CHOICES,
    apply_stage_defaults,
    collect_stage_defaults,
)
from scantailor.core.stage_sequence import StageSequence

FALLBACK_DPI = 300.0


def project_status(project_path: Path) -> ProjectStatus:
    """Summarise a project and which of its pages have processed output.

    Args:
        project_path (pathlib.Path): The project JSON file.

    Returns:
        ProjectStatus: Counts and one entry per page.
    """
    project, _ = load_project(project_path)
    out_dir = output_directory_of(project, project_path)
    names = _output_names(project)
    pages = [_page_status(page, names, out_dir) for page in project.get_pages()]
    return ProjectStatus(
        project=absolute(project_path),
        output_directory=absolute(out_dir),
        layout_direction=project.layout_direction,
        pdf_sources=[absolute(source.pdf_path) for source in project.pdf_sources],
        page_count=len(pages),
        outputs_present=sum(page.output_exists for page in pages),
        stage_params_set={
            key: len(entries) for key, entries in project.stage_params.items()
        },
        pages=pages,
    )


def show_options(project_path: Path) -> OptionsReport:
    """Read the stage-wide defaults of a project.

    Args:
        project_path (pathlib.Path): The project JSON file.

    Returns:
        OptionsReport: Current value of every option name.
    """
    _, stages = load_project(project_path)
    return OptionsReport(defaults=collect_stage_defaults(stages))


def set_option(
    project_path: Path, name: str, raw_value: str, *, force: bool = False
) -> OptionsReport:
    """Change one stage-wide default and save the project.

    The value is read as JSON when it parses, otherwise taken as text, so
    "colorOrGray" and "[0.1, 0.2]" both work.

    Args:
        project_path (pathlib.Path): The project JSON file.
        name (str): An option name from show_options.
        raw_value (str): The value as typed on the command line.
        force (bool): Save even if that removes parts this version does not know.

    Returns:
        OptionsReport: The defaults after the change.

    Raises:
        CliError: With ExitCode.OPTION for an unknown name or rejected value,
            or as :func:`~scantailor.cli.project_file.load_project`.
    """
    known = collect_stage_defaults(StageSequence())
    if name not in known:
        msg = f"unknown option {name!r}; known options: {', '.join(sorted(known))}"
        raise CliError(ExitCode.OPTION, msg)
    value = _parse_value(raw_value)
    choices = STAGE_DEFAULT_CHOICES.get(name)
    # Compared as JSON, because 1 == True in Python.
    if choices is not None and json.dumps(value) not in map(json.dumps, choices):
        accepted = ", ".join(_as_typed(choice) for choice in choices)
        msg = f"{name} cannot be {raw_value!r}; accepted values: {accepted}"
        raise CliError(ExitCode.OPTION, msg)
    project, stages = load_project(project_path, refuse_unknown=not force)
    try:
        apply_stage_defaults(stages, {name: value})
    except (TypeError, ValueError) as error:
        msg = f"{name} cannot be {raw_value!r}: {error}"
        raise CliError(ExitCode.OPTION, msg) from error
    save_project(project, stages, project_path)
    return OptionsReport(defaults=collect_stage_defaults(stages))


def export_pdf_file(
    project_path: Path,
    destination: Path,
    bilevel_codec: BilevelCodec,
    *,
    carry_text: bool = True,
) -> ExportReport:
    """Write the processed pages of a project into one PDF.

    Only the processed files are used, so the batch does not run again.
    Pages with no processed file are listed as skipped.

    Args:
        project_path (pathlib.Path): The project JSON file.
        destination (pathlib.Path): The PDF to write.
        bilevel_codec (str): "jbig2" or "g4" for black and white pages.
        carry_text (bool): Copy the text of the source PDF onto the pages.

    Returns:
        ExportReport: The PDF path, page count and skipped pages.

    Raises:
        CliError: With ExitCode.NOTHING_TO_EXPORT when no page has output,
            or ExitCode.PROJECT when the export would replace a file of the project.
    """
    project, _ = load_project(project_path)
    found = _processed_files(project, project_path)
    files = {page: file for page, file in found.items() if file is not None}
    included = [(file, _output_dpi(file)) for file in files.values()]
    if not included:
        raise CliError(ExitCode.NOTHING_TO_EXPORT, "no processed pages to export")
    destination = destination.resolve()
    _refuse_to_replace_project_files(
        [destination], project, project_path, files.values()
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    export_pdf(
        included,
        destination,
        bilevel_codec=bilevel_codec,
        text_layers=carried_text_layers(project, list(files)) if carry_text else None,
        outline_source=_source_pdf_of(project),
        layout_direction=project.layout_direction,
    )
    return ExportReport(
        destination=absolute(destination),
        exported=len(included),
        skipped=_skipped(found),
    )


def export_tiff_files(project_path: Path, destination: Path) -> ExportReport:
    """Copy the processed TIFF files of a project into a folder.

    Args:
        project_path (pathlib.Path): The project JSON file.
        destination (pathlib.Path): Folder to copy into; created when missing.

    Returns:
        ExportReport: The folder, file count and skipped pages.

    Raises:
        CliError: With ExitCode.NOTHING_TO_EXPORT when no page has output,
            or ExitCode.PROJECT when the export would replace a file of the project.
    """
    project, _ = load_project(project_path)
    found = _processed_files(project, project_path)
    files = [file for file in found.values() if file is not None]
    if not files:
        raise CliError(ExitCode.NOTHING_TO_EXPORT, "no processed pages to export")
    destination = destination.resolve()
    copies = {file: destination / file.name for file in files}
    _refuse_to_replace_project_files(copies.values(), project, project_path, files)
    destination.mkdir(parents=True, exist_ok=True)
    for file, copy in copies.items():
        shutil.copy2(file, copy)
    return ExportReport(
        destination=absolute(destination),
        exported=len(files),
        skipped=_skipped(found),
    )


def _parse_value(raw_value: str) -> Any:
    """Read a command-line value as JSON, falling back to the bare text."""
    try:
        return json.loads(raw_value)
    except json.JSONDecodeError:
        return raw_value


def _as_typed(choice: str | bool) -> str:
    """Spell a value the way :func:`_parse_value` reads it back."""
    return choice if isinstance(choice, str) else json.dumps(choice)


def _output_names(project: Project) -> dict[PageId, str]:
    """Name the processed file of every page, as the batch names them."""
    return output_file_names(
        project.get_pages(), project.layout_direction, project.output_file_label_map()
    )


def _processed_files(project: Project, project_path: Path) -> dict[PageId, Path | None]:
    """Map every page to its processed file, or None when that file is absent."""
    out_dir = output_directory_of(project, project_path)
    names = _output_names(project)
    found: dict[PageId, Path | None] = {}
    for page in project.get_pages():
        name = names.get(page)
        file = None if name is None else out_dir / name
        found[page] = file if file is not None and file.is_file() else None
    return found


def _refuse_to_replace_project_files(
    targets: Iterable[Path],
    project: Project,
    project_path: Path,
    processed: Iterable[Path],
) -> None:
    """Stop an export that would write over a file the project is made of.

    Args:
        targets (Iterable[pathlib.Path]): The files the export would write.
        project (Project): The project to export.
        project_path (pathlib.Path): Its file.
        processed (Iterable[pathlib.Path]): Its processed files.

    Raises:
        CliError: With ExitCode.PROJECT when a target is the project file, a
            scan, a source PDF or a processed file.
    """
    needed = [
        project_path,
        *(image.id.file_path for image in project.images),
        *(source.pdf_path for source in project.pdf_sources),
        *processed,
    ]
    replaced = find_overwritten(targets, needed)
    if replaced is not None:
        msg = f"the export would replace {replaced}, which the project needs"
        raise CliError(ExitCode.PROJECT, msg)


def _skipped(found: dict[PageId, Path | None]) -> list[str]:
    """List the pages that have no processed file, by page name."""
    return [page_name(page) for page, file in found.items() if file is None]


def _page_status(page: PageId, names: dict[PageId, str], out_dir: Path) -> PageStatus:
    """Describe the processing state of one page."""
    name = names.get(page)
    output = None if name is None else out_dir / name
    return PageStatus(
        page=page_name(page),
        source=absolute(page.image_id.file_path),
        output=None if output is None else absolute(output),
        output_exists=output is not None and output.is_file(),
    )


def _output_dpi(file: Path) -> tuple[float, float]:
    """Read the resolution stored in a processed file, or the fallback when absent."""
    _, metadata = list_image_pages(file)[0]
    horizontal, vertical = metadata.dpi.horizontal, metadata.dpi.vertical
    return (horizontal or FALLBACK_DPI, vertical or FALLBACK_DPI)


def _source_pdf_of(project: Project) -> Path | None:
    """Return the first source PDF of the project that is still on disk."""
    for source in project.pdf_sources:
        if source.pdf_path.is_file():
            return source.pdf_path
    return None
