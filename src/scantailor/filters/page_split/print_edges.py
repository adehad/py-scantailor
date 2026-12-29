"""Tell an edge in the print from the edge of the paper or a book's fold.

The side of a picture, a ruled frame and a column rule are straight dark lines
too. They end inside the page: blank paper of the same shade follows the end of
the line, and print follows that, such as a heading or a page number. A fold or
the edge of a page usually runs on to the end of the paper.

Each kind can look the same as the other. A frame with no print above or below
it counts as the edge of a page. The edge of a page counts as a frame when print,
such as a label, lies past its end on a lid of the paper's shade, or when its
shadow ends well before the last line of text.
"""

from typing import NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray

_REACH = 24
"""How far the strip that is measured reaches to each side of the line, 6 mm.

It is in pixels at 100 dpi, as every length here. A narrower strip misses the outer part
of a binding's shadow.
"""

_CORE = 6
"""Pixels to each side of the middle in which the line lies, 1.5 mm.

The finder places it up to about 1 mm off its mark.
"""

_BAND_ROWS = 10
"""Rows measured together, 2.5 mm.

Fewer rows hold too little paper between the lines of a text beside the line.
"""

_PAPER_PERCENTILE = 80
"""Percentile of the gray levels that is paper.

Ink covers less than a fifth of most text.
"""

_DEPTH_PERCENTILE = 90
"""Percentile of the bands' depths that is the line's depth.

It is close to the darkest band, but not set by a speck or a few letters.
"""

_LINE_SHARE = 0.5
"""Least share of the line's depth at which a band shows the line.

The shadow of a binding falls below it long before the shadow ends.
"""

_BLANK_SHARE = 0.1
"""Share of the line's depth that nothing in a blank band is darker than.

At 0.15 the faint shapes around a photographed page count as blank.
"""

_BLANK_BANDS = 3
"""Shortest blank stretch in bands, 7.5 mm.

A shorter gap can lie between two letters or lines of a heading.
"""

_MAX_END_GAP = 4
"""Most bands from the line's end to the start of the blank stretch, 10 mm.

A shadow that fades out takes longer than that to reach blank paper.
"""

_SAME_SHADE = 20.0
"""Gray levels the light may fall off between the line's end and the blank stretch.

Ink is darker than paper by more than this too. The bed around a page differs from the
paper by more.
"""

_MIN_MARKS = 2
"""Fewest marks of :data:`_MIN_MARK_SIZE` that are print.

Dust is smaller, and a stain is one mark.
"""

_MIN_MARK_SIZE = 4
"""Least size of a mark of print, 1 mm."""

_MAX_SHADOW_WIDTH = 60
"""Width above which a single mark beside a line is print too, 15 mm.

A picture or words joined by a rule are wider. The shadow of a page's edge is narrower.
"""


class _Bands(NamedTuple):
    """Measurements of each band of rows along a line."""

    left: NDArray[np.float64]
    """Gray level of the paper left of the line."""
    right: NDArray[np.float64]
    """Gray level of the paper right of the line."""
    depth: NDArray[np.float64]
    """Gray levels the darkest column of the line lies below its surroundings."""
    darkest: NDArray[np.float64]
    """Gray levels the darkest column of the whole strip lies below its surroundings."""


def ends_inside_the_paper(
    gray100: NDArray[np.uint8],
    first: tuple[float, float],
    second: tuple[float, float],
    *,
    spread: bool,
) -> bool:
    """Whether a line stops before more print, as an edge in the print does.

    Args:
        gray100 (numpy.ndarray of numpy.uint8): (H, W) page at 100 dpi.
        first (tuple[float, float]): One end of the line, in ``gray100`` pixels.
        second (tuple[float, float]): The other end, at a different y.
        spread (bool): The scan holds two pages side by side. The lines that
            matter there lie between the pages, so paper on one side of the line
            is enough, which includes the side of a picture. On a single page a
            line with paper on one side only may be the edge of the page.

    Returns:
        bool: True when blank paper and then print follow either end.
    """
    height = gray100.shape[0]
    return _stops_before_print(gray100, first, second, spread=spread) or (
        _stops_before_print(
            gray100[::-1],
            (first[0], height - first[1]),
            (second[0], height - second[1]),
            spread=spread,
        )
    )


def _stops_before_print(
    gray100: NDArray[np.uint8],
    first: tuple[float, float],
    second: tuple[float, float],
    *,
    spread: bool,
) -> bool:
    """Whether blank paper and then print follow the lower end of a line.

    Args:
        gray100 (numpy.ndarray of numpy.uint8): (H, W) page at 100 dpi.
        first (tuple[float, float]): One end of the line.
        second (tuple[float, float]): The other end, at a different y.
        spread (bool): As for :func:`ends_inside_the_paper`.

    Returns:
        bool: True when both follow, in that order.
    """
    bands = _measure(gray100, first, second, spread=spread)
    depth = float(np.percentile(bands.depth, _DEPTH_PERCENTILE))
    if depth <= 0:
        return False
    on_line = np.flatnonzero(bands.depth >= _LINE_SHARE * depth)
    blank = bands.darkest <= _BLANK_SHARE * depth
    after = int(on_line[-1]) + 1
    starts = [
        start
        for start in range(after, after + _MAX_END_GAP)
        if np.count_nonzero(blank[start : start + _BLANK_BANDS]) == _BLANK_BANDS
    ]
    if not starts:
        return False
    stretch = slice(starts[0], starts[0] + _BLANK_BANDS)
    shade = 0.5 * float(np.mean(bands.left[stretch] + bands.right[stretch]))
    same = [
        abs(float(side[on_line[-1]]) - shade) <= _SAME_SHADE
        for side in (bands.left, bands.right)
    ]
    if not (any(same) if spread else all(same)):
        return False
    row = starts[0] * _BAND_ROWS
    return _print_follows(gray100, first, second, row, shade - _SAME_SHADE)


def _measure(
    gray100: NDArray[np.uint8],
    first: tuple[float, float],
    second: tuple[float, float],
    *,
    spread: bool,
) -> _Bands:
    """Measure the strip along a line, band by band.

    Args:
        gray100 (numpy.ndarray of numpy.uint8): (H, W) page at 100 dpi, at least
            one band tall.
        first (tuple[float, float]): One end of the line.
        second (tuple[float, float]): The other end, at a different y.
        spread (bool): Measure depth from the brighter side of the line and not
            from the darker one, so that a picture without an outline has a
            depth at its side.

    Returns:
        _Bands: One value per whole band, from top to bottom.
    """
    height, width = gray100.shape
    count = height // _BAND_ROWS
    rows = np.arange(count * _BAND_ROWS)
    (x1, y1), (x2, y2) = first, second
    slope = (x2 - x1) / (y2 - y1)
    centres = np.rint(x1 + (rows + 0.5 - y1) * slope).astype(np.int64)
    columns = np.clip(centres[:, None] + np.arange(-_REACH, _REACH + 1), 0, width - 1)
    strip = gray100[rows[:, None], columns].reshape(count, _BAND_ROWS, -1)

    core = slice(_REACH - _CORE, _REACH + _CORE + 1)
    sides = (slice(None, core.start), slice(core.stop, None))
    left, right = (
        np.percentile(strip[:, :, side].reshape(count, -1), _PAPER_PERCENTILE, axis=1)
        for side in sides
    )
    means = strip.mean(axis=1, dtype=np.float64)
    left_side, right_side = (np.median(means[:, side], axis=1) for side in sides)
    surroundings = (np.maximum if spread else np.minimum)(left_side, right_side)
    return _Bands(
        left,
        right,
        surroundings - means[:, core].min(axis=1),
        surroundings - means.min(axis=1),
    )


def _print_follows(
    gray100: NDArray[np.uint8],
    first: tuple[float, float],
    second: tuple[float, float],
    row: int,
    ink_level: float,
) -> bool:
    """Whether there is print below the point where a line reaches a row.

    The region searched lies below both the row and a line square to this one,
    which keeps a tilted page out of it. Whatever touches the border of the region
    or of the scan is not print but a part of the scanner bed.

    Args:
        gray100 (numpy.ndarray of numpy.uint8): (H, W) page at 100 dpi.
        first (tuple[float, float]): One end of the line.
        second (tuple[float, float]): The other end, at a different y.
        row (int): Row at which the region starts on the line.
        ink_level (float): Gray level below which a pixel is dark.

    Returns:
        bool: True when at least :data:`_MIN_MARKS` marks lie there.
    """
    height, width = gray100.shape
    slope = (second[0] - first[0]) / (second[1] - first[1])
    rows = np.arange(row, height, dtype=np.float32)[:, None]
    columns = np.arange(width, dtype=np.float32)
    corner = first[0] + (row - first[1]) * slope
    region = rows - row >= np.float32(slope) * (corner - columns)
    return _mark_widths(~region | (gray100[row:] < ink_level)).size >= _MIN_MARKS


def has_print_beside(
    gray100: NDArray[np.uint8],
    first: tuple[float, float],
    second: tuple[float, float],
    *,
    right: bool,
) -> bool:
    """Whether there is print on one side of a line, all the way to the scan's edge.

    The search starts :data:`_REACH` from the line, past the shadow of a page's edge.
    Print that touches the line is cut off there and counts by the rest of it. A
    picture that runs on to the scan's edge looks like the scanner bed and does
    not count.

    Args:
        gray100 (numpy.ndarray of numpy.uint8): (H, W) page at 100 dpi.
        first (tuple[float, float]): One end of the line, in ``gray100`` pixels.
        second (tuple[float, float]): The other end, at a different y.
        right (bool): Look to the right of the line instead of to its left.

    Returns:
        bool: True when at least :data:`_MIN_MARKS` marks lie there, or one
        wide enough to be a picture.
    """
    height, width = gray100.shape
    slope = (second[0] - first[0]) / (second[1] - first[1])
    rows = np.arange(height, dtype=np.float32)[:, None]
    from_line = np.arange(width, dtype=np.float32) - np.float32(first[0])
    from_line = from_line - np.float32(slope) * (rows - np.float32(first[1]))
    region = from_line > _REACH if right else from_line < -_REACH
    surface = float(np.percentile(gray100[region], _PAPER_PERCENTILE))
    widths = _mark_widths(region & (gray100 < surface - _SAME_SHADE))
    return widths.size >= _MIN_MARKS or bool((widths > _MAX_SHADOW_WIDTH).any())


def _mark_widths(dark: NDArray[np.bool_]) -> NDArray[np.int32]:
    """Widths of the marks at least 1 mm in size that lie clear of the border.

    Args:
        dark (numpy.ndarray of numpy.bool): (H, W) mask of the dark pixels and
            of those outside the region searched.

    Returns:
        numpy.ndarray of numpy.int32: One width in pixels per mark.
    """
    framed = cv2.copyMakeBorder(
        dark.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(framed, connectivity=8)
    marks = np.delete(stats, [0, labels[0, 0]], axis=0)
    widths, heights = marks[:, cv2.CC_STAT_WIDTH], marks[:, cv2.CC_STAT_HEIGHT]
    return widths[np.maximum(widths, heights) >= _MIN_MARK_SIZE].astype(np.int32)
