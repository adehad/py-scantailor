"""Removal of scanner shadows and streaks before the skew is measured.

Scanner shadows along a page edge are long dark bands that would otherwise
pull the detected angle towards zero or towards their own edge. The bed can also
leave thin level streaks above or below the page, so the skew is measured without
the ink there. Garbage between the lines of text is left in place.
"""

import math
from functools import partial

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.core.models import Dpi
from scantailor.imageproc.row_bands import RowBand, map_row_strips

_REDUCE_WHILE_AT_LEAST_DPI = 200
"""Resolution below which the page is not halved further."""

_BRICK_DPI = 150
"""Resolution the brick is defined at. It is scaled to the reduced one."""

_BRICK_WIDTH_AT_BRICK_DPI = 200
_BRICK_HEIGHT_AT_BRICK_DPI = 14
_MIN_BRICK_PX = 1
_SHORTEST_LETTER_INCHES = 1 / 40
"""Height of the shortest letter, less than an x in 6 point type."""

_LABELLED_LETTERS = 8
"""Rows labelled at a time, in heights of the shortest letter."""

_INK = 0
_WHITE = 255
_MARK_BYTES_PER_PIXEL = 5
"""Bytes of temporaries per pixel of a strip for the labels under the
shadow, at most.
"""

_WHITEN_BYTES_PER_PIXEL = 1
"""Bytes per pixel of a strip for the mask of the touched pixels."""


def remove_horizontal_shadows(binary: NDArray[np.uint8], dpi: Dpi) -> NDArray[np.uint8]:
    """Remove every dark component that holds a long, thick horizontal run.

    The page is reduced to about 150 DPI and opened with a brick 200 pixels
    wide and 14 tall at that resolution. Whatever survives the opening marks a
    shadow, and the whole connected component of ink it touches is removed.

    Args:
        binary (numpy.ndarray of numpy.uint8): 2-D page with 0 for ink and 255 for
            background. Not modified.
        dpi (Dpi): Resolution of ``binary``; the axes may differ.

    Returns:
        numpy.ndarray of numpy.uint8: New array of the same shape and values with the
            shadows painted as background.
    """
    ink = (binary == _INK).astype(np.uint8)
    reduced = ink
    horizontal, vertical = dpi.horizontal, dpi.vertical
    while (
        horizontal >= _REDUCE_WHILE_AT_LEAST_DPI
        and vertical >= _REDUCE_WHILE_AT_LEAST_DPI
        and min(reduced.shape) >= 2
    ):
        reduced = _halve_keeping_two_of_four(reduced)
        horizontal //= 2
        vertical //= 2

    brick = (
        _from_150_dpi(_BRICK_HEIGHT_AT_BRICK_DPI, vertical),
        _from_150_dpi(_BRICK_WIDTH_AT_BRICK_DPI, horizontal),
    )
    opened = _open_with_brick(reduced, brick)
    if opened is None:
        return binary.copy()

    count, labels = cv2.connectedComponents(ink, connectivity=8)
    # The labels take four bytes a pixel, so nothing else of the page's size is
    # kept beside them and the rest is done a strip of rows at a time.
    del ink
    shadow = _upscale_integer_times(opened, binary.shape)
    touched = np.zeros(count, dtype=bool)
    mark = partial(_mark_touched, touched, labels, shadow)
    map_row_strips(binary.shape, _MARK_BYTES_PER_PIXEL, mark)
    del shadow, mark
    cleaned = binary.copy()
    whiten = partial(_whiten_touched, cleaned, touched, labels)
    map_row_strips(binary.shape, _WHITEN_BYTES_PER_PIXEL, whiten)
    return cleaned


def ink_between_letters(binary: NDArray[np.uint8], dpi: Dpi) -> NDArray[np.bool_]:
    """Return the ink from the first to the last mark as tall as a letter.

    Ink above and below them is streaks of the scanner bed or specks. A streak is
    level whatever the slope of the page, and a few long ones outweigh all of its
    text.

    Args:
        binary (numpy.ndarray of numpy.uint8): 2-D page with 0 for ink and 255 for
            background.
        dpi (Dpi): Resolution of ``binary``; not null.

    Returns:
        numpy.ndarray of numpy.bool: Mask of the same shape, True for ink. It holds
            all ink if no mark is that tall.
    """
    ink = binary == _INK
    shortest = math.ceil(_SHORTEST_LETTER_INCHES * dpi.vertical)
    above = _rows_before_a_letter(ink, shortest)
    if above is None:
        return ink
    below = _rows_before_a_letter(ink[::-1], shortest)
    ink[:above] = False
    ink[len(ink) - (below or 0) :] = False
    return ink


def _rows_before_a_letter(ink: NDArray[np.bool_], shortest: int) -> int | None:
    """Count the rows from the top to the first mark as tall as a letter.

    Labelling a whole page costs more than the search for its skew. So this skips
    runs of inked rows too short for a letter and labels the others a few rows at a
    time.

    Args:
        ink (numpy.ndarray of numpy.bool): 2-D mask, True for ink.
        shortest (int): Height of the shortest letter in pixels.

    Returns:
        int | None: The number of rows, or None when there is no such mark.
    """
    step = _LABELLED_LETTERS * shortest
    edges = np.flatnonzero(np.diff(ink.any(axis=1), prepend=False, append=False))
    for top, bottom in edges.reshape(-1, 2):
        if bottom - top < shortest:
            continue
        for start in range(top, bottom, step):
            # The parts overlap by a letter, so one that the end of a part cuts too
            # short is tall enough in the next.
            part = ink[start : min(start + step + shortest, bottom)]
            marks = cv2.connectedComponentsWithStats(
                np.ascontiguousarray(part).view(np.uint8), connectivity=8
            )[2][1:]
            letters = marks[marks[:, cv2.CC_STAT_HEIGHT] >= shortest]
            if len(letters) > 0:
                return start + int(letters[:, cv2.CC_STAT_TOP].min())
    return None


def _mark_touched(
    touched: NDArray[np.bool_],
    labels: NDArray[np.int32],
    shadow: NDArray[np.uint8],
    strip: RowBand,
) -> None:
    """Set ``touched`` for every label that lies under the shadow in a strip."""
    touched[labels[strip.rows][shadow[strip.rows] == 1]] = True


def _whiten_touched(
    cleaned: NDArray[np.uint8],
    touched: NDArray[np.bool_],
    labels: NDArray[np.int32],
    strip: RowBand,
) -> None:
    """Paint the pixels of the touched labels white in a strip of ``cleaned``."""
    cleaned[strip.rows][touched[labels[strip.rows]]] = _WHITE


def _open_with_brick(
    ink: NDArray[np.uint8], brick: tuple[int, int]
) -> NDArray[np.uint8] | None:
    """Keep the ink that a brick fitting inside the ink covers.

    Gives the pixels of ``cv2.morphologyEx`` with ``cv2.MORPH_OPEN``, for whose
    erosion the outside of the page is ink. A box sum costs the same at any brick
    size, and one past 255 stays at 255, so it is zero only where the box is empty.

    Args:
        ink (numpy.ndarray of numpy.uint8): 2-D mask, 1 for ink and 0 elsewhere.
        brick (tuple[int, int]): Height and width of the brick.

    Returns:
        numpy.ndarray of numpy.uint8 | None: Mask of the same shape, 1 for the ink
            kept; None when the brick fits nowhere.
    """
    box_sum = partial(
        cv2.boxFilter,
        ddepth=cv2.CV_8U,
        ksize=brick[::-1],
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    fits = box_sum(1 - ink) == 0
    if not fits.any():
        return None
    return (box_sum(fits.view(np.uint8)) != 0).view(np.uint8)


def _from_150_dpi(size: int, target_dpi: int) -> int:
    """Scale a length given at 150 DPI to ``target_dpi``, rounding half up."""
    return max(_MIN_BRICK_PX, (size * target_dpi + _BRICK_DPI // 2) // _BRICK_DPI)


def _halve_keeping_two_of_four(ink: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Halve both sides; a pixel is ink when at least two of its four sources are.

    ``ink`` holds 0 and 1, so the uint8 count of four never overflows.
    """
    height, width = ink.shape[0] // 2 * 2, ink.shape[1] // 2 * 2
    count = ink[0:height:2, 0:width:2] + ink[0:height:2, 1:width:2]
    count += ink[1:height:2, 0:width:2]
    count += ink[1:height:2, 1:width:2]
    return (count >= 2).view(np.uint8)


def _upscale_integer_times(
    mask: NDArray[np.uint8], shape: tuple[int, ...]
) -> NDArray[np.uint8]:
    """Repeat each pixel a whole number of times, padding the rest with zeros.

    Args:
        mask (numpy.ndarray of numpy.uint8): Reduced mask.
        shape (tuple[int, ...]): Height and width to reach; at least as large
            as ``mask``.

    Returns:
        numpy.ndarray of numpy.uint8: Mask of ``shape``.
    """
    y_scale = shape[0] // mask.shape[0]
    x_scale = shape[1] // mask.shape[1]
    expanded = np.repeat(np.repeat(mask, y_scale, axis=0), x_scale, axis=1)
    out = np.zeros(shape[:2], dtype=np.uint8)
    out[: expanded.shape[0], : expanded.shape[1]] = expanded
    return out
