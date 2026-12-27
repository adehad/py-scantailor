"""Read what `Page` says about an image from the start of its file."""

import struct
from pathlib import Path
from typing import BinaryIO

from .errors import PluginError
from .models import Page

_DPI_WHEN_UNKNOWN = 300.0
_PNG = b"\x89PNG\r\n\x1a\n"
_CM_PER_INCH = 2.54
_BYTE_ORDERS = {b"II*\0": "<", b"MM\0*": ">"}
_WIDTH, _HEIGHT, _DPI_X, _DPI_Y, _UNIT = 256, 257, 282, 283, 296
_SHORT, _RATIONAL = 3, 5
_CENTIMETRES = 3


def read_page(image: Path, number: int) -> Page:
    """Describe an image file as ScanTailor describes a finished page.

    Args:
        image (Path): A TIFF or PNG file.
        number (int): The page's place, from 1.

    Returns:
        The page, with 300 dpi when the file does not say.

    Raises:
        PluginError: When it cannot be read as one of these.
    """
    try:
        with image.open("rb") as file:
            start = file.read(8)
            if start == _PNG:
                size = _read_png(file)
            elif start[:4] in _BYTE_ORDERS:
                size = _read_tiff(file, start)
            else:
                raise PluginError(f"{image} is not a TIFF or PNG file")
    except (OSError, struct.error, KeyError) as error:
        raise PluginError(f"cannot read {image}: {error}") from error
    width, height, dpi_x, dpi_y = size
    return Page(
        image=image,
        width=int(width),
        height=int(height),
        dpi_x=dpi_x or _DPI_WHEN_UNKNOWN,
        dpi_y=dpi_y or _DPI_WHEN_UNKNOWN,
        number=number,
    )


def _read_png(file: BinaryIO) -> tuple[float, float, float, float]:
    width = height = across = down = 0
    while True:
        length, kind = struct.unpack(">I4s", file.read(8))
        if kind == b"IDAT":
            return width, height, across * 0.0254, down * 0.0254
        content = file.read(length)
        file.read(4)
        if kind == b"IHDR":
            width, height = struct.unpack(">II", content[:8])
        elif kind == b"pHYs" and content[8] == 1:
            across, down = struct.unpack(">II", content[:8])


def _read_tiff(file: BinaryIO, start: bytes) -> tuple[float, float, float, float]:
    order = _BYTE_ORDERS[start[:4]]
    file.seek(*struct.unpack(f"{order}I", start[4:]))
    (count,) = struct.unpack(f"{order}H", file.read(2))
    entries = file.read(12 * count)
    tags: dict[int, float] = {}
    for tag, kind, _, value in struct.iter_unpack(f"{order}HHI4s", entries):
        if tag not in (_WIDTH, _HEIGHT, _DPI_X, _DPI_Y, _UNIT):
            continue
        if kind == _RATIONAL:
            file.seek(*struct.unpack(f"{order}I", value))
            above, below = struct.unpack(f"{order}II", file.read(8))
            tags[tag] = above / below if below else 0
        elif kind == _SHORT:
            (tags[tag],) = struct.unpack(f"{order}H", value[:2])
        else:
            (tags[tag],) = struct.unpack(f"{order}I", value)
    per_inch = _CM_PER_INCH if tags.get(_UNIT) == _CENTIMETRES else 1
    dpi_x, dpi_y = (tags.get(tag, 0) * per_inch for tag in (_DPI_X, _DPI_Y))
    return tags[_WIDTH], tags[_HEIGHT], dpi_x, dpi_y
