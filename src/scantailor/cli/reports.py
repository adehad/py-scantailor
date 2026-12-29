"""JSON documents the commands write to standard output."""

from pathlib import Path

from pydantic import BaseModel, Field


class PageStatus(BaseModel):
    """Processing state of one page."""

    page: str
    """Source file name, with the half for split pages."""
    source: str
    """Absolute path of the source image."""
    output: str | None
    """Absolute path of the processed file, when named."""
    output_exists: bool
    """Whether the processed file is on disk."""


class ProjectStatus(BaseModel):
    """Summary of a project file and its output folder."""

    project: str
    """Absolute path of the project file."""
    output_directory: str
    """Absolute path of the output folder."""
    layout_direction: str
    """LTR or RTL."""
    pdf_sources: list[str] = Field(default_factory=list)
    """The PDFs the pages were rendered from."""
    page_count: int
    """Pages in the project."""
    outputs_present: int
    """Pages whose processed file exists."""
    stage_params_set: dict[str, int] = Field(default_factory=dict)
    """Explicitly set page parameters per stage."""
    pages: list[PageStatus] = Field(default_factory=list)
    """One entry per page, in project order."""


class BatchReport(BaseModel):
    """Outcome of ``run``."""

    output_directory: str
    """Folder the processed files were written to."""
    written: int
    """Pages that finished."""
    kept: int = 0
    """Pages among :attr:`written` whose output files were already up to date.

    They were not rendered again.
    """
    failed: dict[str, str] = Field(default_factory=dict)
    """Error text per page that failed."""
    cancelled: int = 0
    """Pages never started."""


class ExportReport(BaseModel):
    """Outcome of ``export pdf`` or ``export tiff``."""

    destination: str
    """The PDF file, or the folder the images were copied to."""
    exported: int
    """Pages written to the destination."""
    skipped: list[str] = Field(default_factory=list)
    """Pages with no processed file, by page name."""


class CreateReport(BaseModel):
    """Outcome of ``create``."""

    project: str
    """Absolute path of the new project file."""
    pages: int
    """Pages added."""
    source_kind: str
    """``folder`` or ``pdf``."""
    output_directory: str
    """Folder the processed files will go to."""


class OptionsReport(BaseModel):
    """Stage-wide defaults of a project."""

    defaults: dict[str, object]
    """Current value per option name."""


def absolute(path: Path) -> str:
    """Return the resolved absolute path as text.

    Args:
        path (pathlib.Path): Any path, relative or absolute.

    Returns:
        str: The path with symlinks and ``..`` resolved.
    """
    return str(path.resolve())
