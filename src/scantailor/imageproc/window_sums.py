"""Sums over a window around every pixel, for local thresholds and filters.

A window is clipped at the image border. An even side reaches one pixel further
before the centre than after, as OpenCV's default anchor sits at ``size // 2``.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

# Side of a square window, or (width, height) of a rectangular one.
WindowSize = int | tuple[int, int]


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
    box_filter = cv2.sqrBoxFilter if squared else cv2.boxFilter
    summed = box_filter(
        gray.astype(np.float32),
        cv2.CV_64F,
        covering_window(gray.shape, window_size),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    return np.asarray(summed, dtype=np.float64)
