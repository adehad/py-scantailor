"""Sums over a window around every pixel, for local thresholds and filters.

A window is clipped at the image border. An even side reaches one pixel further
before the centre than after, as OpenCV's default anchor sits at ``size // 2``.
"""

from collections.abc import Iterator, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from .row_bands import RowBand, row_bands

WindowSize = int | tuple[int, int]
"""Side of a square window, or (width, height) of a rectangular one."""

_LARGEST_BOX_BUFFER_BYTES = 32 << 20
"""Most bytes that OpenCV's box filter may keep for a window.

It keeps a row of float64 sums per window row. A window that would make it keep more is
summed by running column sums, which hold one row but cost more per pixel.
"""

_BAND_BYTES = 1 << 20
"""Sums that running column sums hand over at once."""


def window_shape(window_size: WindowSize) -> tuple[int, int]:
    """Return ``(width, height)`` of a square or rectangular window.

    Args:
        window_size (int | tuple[int, int]): Window side, or ``(width,
            height)``, in pixels.

    Returns:
        tuple[int, int]: Width and height.

    Raises:
        ValueError: If a side is below 1.
    """
    width, height = (
        (window_size, window_size) if isinstance(window_size, int) else window_size
    )
    if width < 1 or height < 1:
        msg = f"window size must be positive, got {width}x{height}"
        raise ValueError(msg)
    return width, height


def covering_window(shape: tuple[int, ...], window_size: WindowSize) -> tuple[int, int]:
    """Cut a window to the part that can lie inside the image.

    A side of ``2 * n - 1`` covers all ``n`` rows or columns from each of them,
    so a longer one gives the same sums. OpenCV's box filters hold one row of
    sums per row of the window, however few rows the image has.

    Args:
        shape (tuple[int, ...]): Shape of an image that is not empty; rows
            first, then columns.
        window_size (int | tuple[int, int]): Window side, or ``(width,
            height)``, in pixels.

    Returns:
        tuple[int, int]: Width and height of the window to use.
    """
    width, height = window_shape(window_size)
    return min(width, 2 * shape[1] - 1), min(height, 2 * shape[0] - 1)


def window_extent(length: int, size: int) -> NDArray[np.float64]:
    """Count the positions that the window around each one covers.

    Args:
        length (int): Rows or columns of the image.
        size (int): Side of the window along them.

    Returns:
        NDArray[np.float64]: ``length`` counts.
    """
    before = size // 2
    after = size - before
    centre = np.arange(length)
    return (np.minimum(length, centre + after) - np.maximum(0, centre - before)).astype(
        np.float64
    )


def window_sum(
    gray: NDArray[np.uint8], window_size: WindowSize, *, squared: bool = False
) -> NDArray[np.float64]:
    """Sum of the gray levels, or of their squares, over a window around each pixel.

    OpenCV gets float32 values because it sums those in float64, where sums of
    whole numbers are exact in any order. It sums a whole-number image in 32
    bits, which the squares of a window overflow from 182 pixels square.

    Args:
        gray (NDArray[np.uint8]): 2-D gray image that is not empty. Not modified.
        window_size (int | tuple[int, int]): Window side, or ``(width,
            height)``, in pixels.
        squared (bool): Sum the squares.

    Returns:
        NDArray[np.float64]: New array of the image's shape.
    """
    window = covering_window(gray.shape, window_size)
    row_bytes = gray.shape[1] * np.dtype(np.float64).itemsize
    if window[1] * row_bytes > _LARGEST_BOX_BUFFER_BYTES:
        sums = np.empty(gray.shape, dtype=np.float64)
        bands = row_bands(gray.shape[0], 0, row_bytes, band_bytes=_BAND_BYTES)
        running = running_window_sums(gray, window, bands, squared=squared)
        for band, band_sums in zip(bands, running, strict=True):
            sums[band.rows] = band_sums
        return sums
    box_filter = cv2.sqrBoxFilter if squared else cv2.boxFilter
    summed = box_filter(
        gray.astype(np.float32),
        cv2.CV_64F,
        window,
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    return np.asarray(summed, dtype=np.float64)


def running_window_sums(
    gray: NDArray[np.uint8],
    window: tuple[int, int],
    bands: Sequence[RowBand],
    *,
    squared: bool = False,
) -> Iterator[NDArray[np.float64]]:
    """Give the sums of :func:`window_sum` a band at a time, for a window of any height.

    One sum per column follows the window down the image, taking in the row that
    enters it and dropping the row that leaves. Sums of whole numbers are exact,
    so they do not drift.

    Args:
        gray (NDArray[np.uint8]): 2-D gray image. Not modified.
        window (tuple[int, int]): Window width and height, from :func:`covering_window`.
        bands (Sequence[RowBand]): Bands that cover the image from the top down.
        squared (bool): Sum the squares.

    Yields:
        NDArray[np.float64]: New array with the sums of the band's own rows.
    """
    width, height = window
    before = height // 2
    after = height - before
    rows, columns = gray.shape

    def levels(row: int) -> NDArray[np.uint8] | NDArray[np.uint16]:
        return np.square(gray[row], dtype=np.uint16) if squared else gray[row]

    column_sums = np.zeros(columns, dtype=np.float64)
    for row in range(min(rows, after - 1)):
        column_sums += levels(row)
    for band in bands:
        sums = np.empty((band.stop - band.first, columns), dtype=np.float64)
        for row in range(band.first, band.stop):
            entering, leaving = row + after - 1, row - before - 1
            if entering < rows:
                column_sums += levels(entering)
            if leaving >= 0:
                column_sums -= levels(leaving)
            sums[row - band.first] = column_sums
        summed = cv2.boxFilter(
            sums,
            cv2.CV_64F,
            (width, 1),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        yield np.asarray(summed, dtype=np.float64)
