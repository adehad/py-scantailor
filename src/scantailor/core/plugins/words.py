"""What the steps that find words do for a PDF."""

from collections.abc import Sequence
from pathlib import Path

from scantailor_plugin import Line

from scantailor.core.plugins.pages import page_of
from scantailor.core.plugins.runner import StepResult
from scantailor.core.text_layer import TextLayer
from scantailor.core.word_text_layer import PageWords, build_word_layers


def add_words(
    pages: Sequence[tuple[Path, tuple[float, float]]],
    layers: Sequence[TextLayer | None],
    results: Sequence[StepResult],
) -> list[TextLayer | None]:
    """Put the words that plugins found in the place of the source text.

    Args:
        pages (Sequence[tuple[pathlib.Path, tuple[float, float]]]): The output files,
            each with the resolution it has in the PDF.
        layers (Sequence[TextLayer | None]): The source text each page has.
        results (Sequence[StepResult]): What the steps found, in their order. On a
            page where several found words, the last one counts.

    Returns:
        list[TextLayer | None]: The text of every page. One without found words
            keeps its source text.
    """
    found: dict[Path, list[Line]] = {}
    for result in results:
        found |= {image: lines for image, lines in result.lines.items() if lines}
    built = build_word_layers(
        [
            PageWords(found[image], page_of(image).height, dpi)
            if image in found
            else None
            for image, dpi in pages
        ]
    )
    return [new or own for new, own in zip(built, layers, strict=True)]
