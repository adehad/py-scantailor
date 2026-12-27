"""Describe an output file the way a plugin receives it."""

from pathlib import Path

from scantailor_plugin import Page

from scantailor.core.image_io import list_image_pages
from scantailor.core.page_source import FALLBACK_DPI


def page_of(image: Path, number: int = 1) -> Page:
    """Read the size and resolution of an output file.

    Args:
        image (pathlib.Path): The file.
        number (int): The page's place in the project, from 1. Only a plugin needs it.

    Returns:
        Page: What the plugin is told.

    Raises:
        ImageLoadError: When it is not a readable image.
        FileNotFoundError: When it does not exist.
    """
    _, metadata = list_image_pages(image)[0]
    return Page(
        image=image,
        width=metadata.width,
        height=metadata.height,
        dpi_x=metadata.dpi.horizontal or FALLBACK_DPI,
        dpi_y=metadata.dpi.vertical or FALLBACK_DPI,
        number=number,
    )
