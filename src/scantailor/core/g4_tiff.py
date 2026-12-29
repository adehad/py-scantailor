"""CCITT G4 TIFF writing of pages held at one bit per pixel."""

from typing import Any, BinaryIO, Final

import numpy as np
import PIL
from numpy.typing import NDArray
from PIL import Image, TiffImagePlugin

from scantailor.core.models import Dpi

_COMPRESSION_G4: Final = 4
_BLACK_IS_ZERO: Final = 1
_CONTIGUOUS_PLANES: Final = 1
_RESOLUTION_UNIT_INCH: Final = 2
_COMPRESSION_ARGUMENT: Final = (
    ("group4",) if int(PIL.__version__.partition(".")[0]) < 13 else ()
)
"""Arguments that select the compression in Pillow's libtiff encoder.

Up to Pillow 12 the encoder takes the compression as an argument as well as a tag.
"""


def save_g4_tiff(
    file: BinaryIO, packed: NDArray[np.uint8], width: int, dpi: Dpi | None = None
) -> None:
    """Save a bit-packed page as a TIFF, byte for byte as Pillow would.

    Pillow keeps a bilevel image at one byte per pixel. Here its libtiff encoder
    gets the packed bytes as the pixels of a grey image an eighth as wide, and
    tags that describe the page.

    Args:
        file (BinaryIO): Empty file on disk, open for reading and writing.
        packed (NDArray[np.uint8]): Rows as ``np.packbits(black, axis=1)`` makes
            them, a set bit being black. Not modified.
        width (int): Page width in pixels.
        dpi (Dpi | None): Resolution tags to store; omitted when None or null.

    Raises:
        ValueError: If the page is empty or its rows do not fit ``width``.
        RuntimeError: If libtiff cannot write the file.
    """
    # libtiff reads as many bytes a row as the width tag asks for, so a narrower
    # row would have it read past the end.
    if (
        packed.dtype != np.uint8
        or packed.ndim != 2
        or packed.size == 0
        or packed.shape[1] != (width + 7) // 8
    ):
        raise ValueError(
            f"Not packed rows of {width} pixels: "
            f"dtype={packed.dtype} shape={packed.shape}"
        )
    height, stride = packed.shape
    tags: dict[int, Any] = {
        TiffImagePlugin.IMAGEWIDTH: width,
        TiffImagePlugin.IMAGELENGTH: height,
        TiffImagePlugin.BITSPERSAMPLE: 1,
        TiffImagePlugin.COMPRESSION: _COMPRESSION_G4,
        TiffImagePlugin.PHOTOMETRIC_INTERPRETATION: _BLACK_IS_ZERO,
        TiffImagePlugin.ROWSPERSTRIP: max(
            1, min(TiffImagePlugin.STRIP_SIZE // stride, height)
        ),
        TiffImagePlugin.PLANAR_CONFIGURATION: _CONTIGUOUS_PLANES,
    }
    if dpi is not None and not dpi.is_null():
        tags[TiffImagePlugin.X_RESOLUTION] = float(dpi.horizontal)
        tags[TiffImagePlugin.Y_RESOLUTION] = float(dpi.vertical)
        tags[TiffImagePlugin.RESOLUTION_UNIT] = _RESOLUTION_UNIT_INCH
    white = np.invert(packed, order="C")
    carrier = Image.frombuffer("L", (stride, height), white, "raw", "L", 0, 1)
    file_name = ""
    tag_types: dict[int, int] = {}
    # Given a descriptor, libtiff writes the file itself. Its in-memory writer
    # leaves the padding byte before the tag directory uninitialised.
    carrier.tobytes(
        "libtiff",
        "L",
        *_COMPRESSION_ARGUMENT,
        file.fileno(),
        file_name,
        sorted(tags.items()),
        tag_types,
    )
