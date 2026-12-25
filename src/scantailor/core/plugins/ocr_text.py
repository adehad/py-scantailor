"""Turn a plugin's words into the text of a PDF."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from scantailor.core.carried_text import carried_text_layers
from scantailor.core.models import PageId
from scantailor.core.ocr_text_layer import RecognisedPage, build_ocr_text_layers
from scantailor.core.plugins.ocr_runner import (
    OcrProgress,
    OcrResult,
    OcrRunner,
    page_of,
)
from scantailor.core.project import OcrBlock, Project
from scantailor.core.text_layer import TextLayer


def recognise_pages(
    project: Project,
    files: Mapping[PageId, Path],
    block: OcrBlock,
    runner: OcrRunner,
    on_progress: Callable[[OcrProgress], None] = lambda _: None,
) -> OcrResult:
    """Find the words an export of these pages will need, and save them.

    Args:
        project (Project): The project, which is not changed.
        files (Mapping[PageId, pathlib.Path]): The output file of each page.
        block (OcrBlock): Whether pages with source text are recognised too.
        runner (OcrRunner): The plugin to run.
        on_progress (Callable[[OcrProgress], None]): Told how far the plugin is.

    Returns:
        OcrResult: What the plugin did. Pages that keep their source text are in
            neither its lines nor its failures.

    Raises:
        PluginError: When the plugin cannot start.
    """
    images = list(files.values())
    if not block.replace_text:
        carried = carried_text_layers(project, list(files))
        images = [i for i, own in zip(images, carried, strict=True) if own is None]
    return runner.run(images, on_progress)


def add_recognised_text(
    pages: Sequence[tuple[Path, tuple[float, float]]],
    layers: Sequence[TextLayer | None],
    runner: OcrRunner,
    *,
    replace: bool = False,
    on_progress: Callable[[OcrProgress], None] = lambda _: None,
) -> tuple[list[TextLayer | None], OcrResult]:
    """Give the pages of a PDF the words a plugin finds.

    Args:
        pages (Sequence[tuple[pathlib.Path, tuple[float, float]]]): The output files,
            each with the resolution it has in the PDF.
        layers (Sequence[TextLayer | None]): The source text each page has.
        runner (OcrRunner): The plugin to run.
        replace (bool): Whether found words take the place of source text. A page
            without any keeps its source text.
        on_progress (Callable[[OcrProgress], None]): Told how far the plugin is.

    Returns:
        tuple[list[TextLayer | None], OcrResult]: The text of every page, and what
            the plugin did.

    Raises:
        PluginError: When the plugin cannot start.
    """
    result = runner.run(
        [
            image
            for (image, _), own in zip(pages, layers, strict=True)
            if replace or own is None
        ],
        on_progress,
    )
    recognised = build_ocr_text_layers(
        [
            RecognisedPage(result.lines[image], page_of(image).height, dpi)
            if image in result.lines
            else None
            for image, dpi in pages
        ]
    )
    return [f or own for f, own in zip(recognised, layers, strict=True)], result
