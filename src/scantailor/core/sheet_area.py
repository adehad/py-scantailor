"""A part of the output sheet that a render works on instead of the whole sheet."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SheetArea:
    """A rectangle of whole pixels on a sheet.

    Attributes:
        sheet: (height, width) of the sheet.
        rows: Rows of the sheet it covers.
        columns: Columns of the sheet it covers.
    """

    sheet: tuple[int, int]
    rows: slice
    columns: slice

    @classmethod
    def around(
        cls,
        polygon: Sequence[tuple[float, float]] | NDArray[np.float64],
        margin: int,
        sheet: tuple[int, int],
    ) -> Self:
        """Return the bounding box of a polygon and a margin, cut to the sheet.

        Args:
            polygon (Sequence[tuple[float, float]] | numpy.ndarray of numpy.float64):
                (x, y) vertices in the sheet's pixel coordinates.
            margin (int): Pixels added on every side.
            sheet (tuple[int, int]): (height, width) of the sheet.

        Returns:
            SheetArea: The rectangle, empty when it lies off the sheet.
        """
        points = np.asarray(polygon, dtype=np.float64)
        first = np.floor(points.min(axis=0)).astype(int) - margin
        # A vertex on pixel n paints that pixel.
        stop = np.ceil(points.max(axis=0)).astype(int) + 1 + margin
        height, width = sheet
        left, right = np.clip([first[0], stop[0]], 0, width).tolist()
        top, bottom = np.clip([first[1], stop[1]], 0, height).tolist()
        return cls(sheet, slice(top, bottom), slice(left, right))

    @property
    def shape(self) -> tuple[int, int]:
        """(height, width) of the rectangle."""
        return (
            self.rows.stop - self.rows.start,
            self.columns.stop - self.columns.start,
        )

    @property
    def origin(self) -> tuple[int, int]:
        """(x, y) of its first pixel on the sheet."""
        return self.columns.start, self.rows.start

    @property
    def pixels_around(self) -> int:
        """Number of the sheet's pixels outside the rectangle."""
        return math.prod(self.sheet) - math.prod(self.shape)

    def localized(
        self, polygon: Sequence[tuple[float, float]] | NDArray[np.float64]
    ) -> list[tuple[float, float]]:
        """Move a polygon from the sheet's pixels to the rectangle's.

        The vertices are rounded first, as drawing rounds them, so that the
        polygon covers the same pixels on both.

        Args:
            polygon (Sequence[tuple[float, float]] | numpy.ndarray of numpy.float64):
                (x, y) vertices.
        """
        moved = np.round(np.asarray(polygon, dtype=np.float64)) - self.origin
        return [(float(x), float(y)) for x, y in moved]

    def on_sheet(self, image: NDArray[np.uint8], around: int) -> NDArray[np.uint8]:
        """Return a sheet with an image in the rectangle.

        Args:
            image (numpy.ndarray of numpy.uint8): Gray image of the rectangle's shape.
            around (int): Gray level of the rest of the sheet.
        """
        sheet = np.full(self.sheet, np.uint8(around))
        sheet[self.rows, self.columns] = image
        return sheet


@dataclass(frozen=True)
class SheetCut:
    """What is known of a sheet when only the pixels of one area were rendered.

    Attributes:
        area: The area.
        small_sheet: Gray of the whole sheet, shrunk to the size at which its
            illumination is estimated.
    """

    area: SheetArea
    small_sheet: NDArray[np.uint8]
