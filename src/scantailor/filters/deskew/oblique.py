"""Automatic oblique (shear) detection.

On an upright page the lines of text start above each other and stop above each
other, and the upright strokes of the letters stand at a right angle to the lines.
A shear leans the two margins and the strokes by its own angle. One of the three can
lean alone: a margin in handwriting that drifts to one side, the strokes in
italics. An angle counts only if two of them have it.

The margins are read from a shrunk and levelled page. The lean of a margin is the
shear whose undoing gathers its line ends in the fewest columns. The middles of the
lines lean only when both margins do. They stand in for a margin that is too ragged
to tell, and for both margins of centred text.

Ragged text has one straight margin and middles in no order. Its margin counts if
the strokes share its lean. They are read from the page at 295 dpi or more, as lines
fitted to the sides of the strokes, and less surely than a margin. So the lean of
ragged text must be twice the least lean of a page with two margins.

A rotation left in the page leans the margins too, but it also slopes the lines. The
angle is dropped if they are not level.
"""

import math

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.filters.deskew.params import MAX_OBLIQUE_DEG
from scantailor.imageproc.skew_finder import pixel_height

_WORK_DPI = 100
"""Resolution the margins are measured at.

At it, a line end one pixel off turns a 6 inch column by 0.1 degrees.
"""

_INK_BELOW = 215
"""Gray level below which a pixel of the shrunk page counts as ink.

A small pixel this light still holds a thin stroke, a sixth of its area.
"""

_HALF_WAY = 127

_TALLEST_MARK_INCH = 1.3
"""Height above which a mark is no text.

Taller marks are rules, drawings and scanner bands.
"""

_WORD_GAP_INCH = 0.25
"""Gap that is closed between the words of a line.

Letters, which lean in italics, then drop out.
"""

_SHORTEST_LINE_INCH = 0.5
"""Length below which a mark is no line of text.

The shadow in a book's gutter leaves thin marks that do not stand upright.
"""

_FEWEST_LINES = 8
"""Fewest lines of text that an angle is measured on.

The ends of a few lines spread over a page line up at some angle by chance.
"""

_COARSE_STEP = 0.25
_FINE_STEP = 0.025
_OTHER_ANGLE = 0.75
"""Least distance in degrees from the best angle to one it is compared with.

A nearer angle scores high because of the best one.
"""

_BEST_OVER_OTHER_ANGLES = 2.4
"""How many times the score of the other angles the best one must reach.

Line ends in no order also have a best angle, but it hardly beats the others.
Fixed-pitch letters put even ragged line ends in some order.
"""

_MIN_DEGREES = 0.3
"""Least lean, in degrees, that counts.

The middles of centred lines and the level of a page are off by up to this much.
"""

_LEAST_LEAN_OF_STROKES = 0.6
"""Least lean of the strokes, in degrees, that counts.

The strokes of upright body type read up to 0.4 degrees off, which is two thirds of it.
From 24 point up the widening stems of some fonts read further off.
"""

_STROKES_DPI = 295
"""Least resolution at which the strokes of body type are tall enough to read.

It is a little under 300, since the size of a scan in metres can put it at 299.
"""

_FINEST_STROKES_DPI = 300
"""Resolution a finer page is reduced to before its strokes are read.

The stroke heights in pixels hold for it.
"""

_STROKE_END_PIXELS = 5
"""Pixels left out at each end of a stroke side.

Serifs and the joins of a letter bend the ends, and a bend of one pixel shows over five.
"""

_SHORTEST_STROKE_PIXELS = 9
"""Fewest rows of a stroke side that is read.

A shorter one does not tell a lean of a few degrees from none.
"""

_TALLEST_STROKE_INCH = 0.2
"""Height above which a side belongs to no letter.

Taller sides belong to rules, hatching and table cells. Up to 24 point type has small
letters under this height.
"""

_STROKE_BAND_INCH = 0.75
"""Height of the bands that are labelled one at a time, which bounds the labels held."""

_STROKE_SLACK_PIXELS = 1.5
"""How far a side may be off the common lean over its height.

A side that leans by another angle is off by more. Whole pixels cost a side that leans
alike up to one pixel.
"""

_FEWEST_STROKE_SIDES = 200
"""Fewest sides that stand for the letters of a page.

Fewer than this are a few marks.
"""

_MOST_STROKE_ROUNDS = 20
"""Most rounds in which the choice of sides is settled.

The mean of the sides near upright moves the choice of sides, which moves the mean.
Letters settle in a few rounds. Handwriting may not, and one round short its mean passes
for a lean that the page does not have.
"""


def find_oblique(binary: NDArray[np.uint8], rotation: float, dpi: int) -> float:
    """Find the oblique correction of a page.

    Args:
        binary (numpy.ndarray of numpy.uint8): (H, W) page as scanned, 0 for ink
            and 255 for background.
        rotation (float): Clockwise rotation that levels the page, in degrees.
        dpi (int): Resolution of ``binary``, the same along both axes.

    Returns:
        float: Lean of the levelled page in degrees, positive when it drifts right
            going down, as
            :meth:`~scantailor.core.transformation.ImageTransformation.set_post_oblique`
            takes it. Zero when the page is upright or shows too little to tell.
    """
    factor = max(1, round(dpi / _WORK_DPI))
    if min(binary.shape) < factor:
        return 0.0
    work_dpi = dpi / factor
    ink = _without_foreign_marks(_shrunk_ink(binary, factor), work_dpi)
    bars = _line_bars(_level(ink, rotation), work_dpi)

    steps = np.diff(bars.view(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    # np.nonzero is many times slower on a sparse 2-D mask than on a flat one.
    rows, starts = np.divmod(np.flatnonzero(steps > 0), steps.shape[1])
    stops = np.flatnonzero(steps < 0) % steps.shape[1]
    if 1 + np.count_nonzero(np.diff(rows) > 1) < _FEWEST_LINES:
        return 0.0
    heights = rows - 0.5 * bars.shape[0]
    left, right = _lean_of(starts, heights), _lean_of(stops, heights)
    margins = [margin for margin in (left, right) if margin is not None]
    alone = False
    if len(margins) == 2:
        lean = sum(margins) / 2
    else:
        lean = _lean_of_middles(starts, stops, heights)
        if lean is None and margins:
            lean, alone = margins[0], True
    if lean is None or abs(lean) < _MIN_DEGREES:
        return 0.0
    if not all(_alike(margin, lean) for margin in margins):
        return 0.0
    slope = _line_slope(bars)
    if abs(slope) >= _MIN_DEGREES:
        return 0.0
    # Lines that slope a little lean the margin and the strokes by as much.
    if alone and not _strokes_lean_by(lean + slope, binary, rotation - slope, dpi):
        return 0.0
    return lean


def _alike(lean: float, other: float) -> bool:
    """Tell whether two leans differ by less than a third of the second.

    A third off the middle of two margins means that one leans twice as far as the
    other.
    """
    return abs(lean - other) < abs(other) / 3


def _strokes_lean_by(
    lean: float, binary: NDArray[np.uint8], rotation: float, dpi: int
) -> bool:
    """Tell whether the strokes of the letters lean like a margin does.

    Args:
        lean (float): Lean of the margin from a right angle to the lines.
        binary (numpy.ndarray of numpy.uint8): (H, W) page as scanned, 0 for ink.
        rotation (float): Clockwise rotation that levels the lines, in degrees.
        dpi (int): Resolution of ``binary``.
    """
    if abs(lean) < _LEAST_LEAN_OF_STROKES:
        return False
    strokes = _stroke_lean(binary, dpi)
    return strokes is not None and _alike(strokes - rotation, lean)


def _pixels(inches: float, dpi: float) -> int:
    return max(1, round(inches * dpi))


def _shrunk_ink(binary: NDArray[np.uint8], factor: int) -> NDArray[np.uint8]:
    """Shrink a page a whole number of times. Returns 1 for ink and 0 elsewhere."""
    height, width = binary.shape[0] // factor, binary.shape[1] // factor
    # OpenCV shrinks by a whole factor in a third of the work of any other.
    whole_blocks = binary[: height * factor, : width * factor]
    small = cv2.resize(whole_blocks, (width, height), interpolation=cv2.INTER_AREA)
    return (np.asarray(small) < _INK_BELOW).view(np.uint8)


def _without_foreign_marks(ink: NDArray[np.uint8], dpi: float) -> NDArray[np.uint8]:
    """Drop marks too tall for a line of text, and letters the image border cuts."""
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    is_text = boxes[:, cv2.CC_STAT_HEIGHT] <= _pixels(_TALLEST_MARK_INCH, dpi)
    # The border leans once the page is levelled, and lines cut by it all end there.
    # Label 0, the paper, reaches it too and is dropped with them.
    is_text[labels[:, [0, -1]]] = False
    return is_text[labels].view(np.uint8)


def _level(ink: NDArray[np.uint8], degrees: float) -> NDArray[np.uint8]:
    """Turn a mask clockwise about its centre on a canvas that holds all of it."""
    if degrees == 0.0:
        return ink
    height, width = ink.shape
    turn = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), -degrees, 1.0)
    grow_x = math.ceil(abs(turn[0, 1]) * height / 2)
    grow_y = math.ceil(abs(turn[1, 0]) * width / 2)
    turn[:, 2] += grow_x, grow_y
    size = (width + 2 * grow_x, height + 2 * grow_y)
    turned = cv2.warpAffine(ink * np.uint8(255), turn, size, flags=cv2.INTER_LINEAR)
    return (np.asarray(turned) > _HALF_WAY).view(np.uint8)


def _line_bars(ink: NDArray[np.uint8], dpi: float) -> NDArray[np.uint8]:
    """Join the words of each line into a bar and drop what is too short for one."""
    word_gap = np.ones((1, _pixels(_WORD_GAP_INCH, dpi)), dtype=np.uint8)
    shortest = np.ones((1, _pixels(_SHORTEST_LINE_INCH, dpi)), dtype=np.uint8)
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, word_gap)
    return np.asarray(cv2.morphologyEx(joined, cv2.MORPH_OPEN, shortest), np.uint8)


def _line_slope(bars: NDArray[np.uint8]) -> float:
    """Return the median slope of the lines by squared length, in degrees.

    Only the lower edges count, since letters and the dots of a table of contents
    stand on one line but differ in height.
    """
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(bars, connectivity=8)
    slopes = []
    for number, (left, top, width, height, _) in enumerate(boxes[1:], start=1):
        line = labels[top : top + height, left : left + width] == number
        lower_edge = height - np.argmax(line[::-1], axis=0)
        slopes.append(np.polyfit(np.arange(width), lower_edge, 1)[0])
    # The slope of a short line depends on which letters it holds.
    weights = np.square(boxes[1:, cv2.CC_STAT_WIDTH], dtype=np.float64)
    order = np.argsort(slopes)
    reached = np.cumsum(weights[order])
    median = slopes[order[np.searchsorted(reached, 0.5 * reached[-1])]]
    return math.degrees(math.atan(median))


def _lean_of_middles(
    starts: NDArray[np.intp], stops: NDArray[np.intp], heights: NDArray[np.float64]
) -> float | None:
    """Find the lean of the middles between the first start and last stop of each row.

    Args:
        starts (numpy.ndarray of numpy.intp): First column of each run of ink, row
            by row and from left to right.
        stops (numpy.ndarray of numpy.intp): Column after each run of ink.
        heights (numpy.ndarray of numpy.float64): Row of each run, from the middle
            of the page.

    Returns:
        float | None: As :func:`_lean_of` returns it.
    """
    rows, first, runs = np.unique(heights, return_index=True, return_counts=True)
    return _lean_of(0.5 * (starts[first] + stops[first + runs - 1]), rows)


def _lean_of(
    columns: NDArray[np.intp] | NDArray[np.floating], heights: NDArray[np.float64]
) -> float | None:
    """Find the shear that gathers points in the fewest columns once it is undone.

    Args:
        columns (numpy.ndarray of numpy.intp or numpy.floating): Column of each point.
        heights (numpy.ndarray of numpy.float64): Row of each point, from the
            middle of the page.

    Returns:
        float | None: The lean in degrees, or None if no angle stands out.
    """
    count = round(MAX_OBLIQUE_DEG / _COARSE_STEP)
    angles = _COARSE_STEP * np.arange(-count, count + 1)
    scores = np.array([_sharpness(columns, heights, angle) for angle in angles])
    near = round(_COARSE_STEP / _FINE_STEP) - 1
    fine_angles = angles[np.argmax(scores)] + _FINE_STEP * np.arange(-near, near + 1)
    fine_angles = fine_angles[np.abs(fine_angles) <= MAX_OBLIQUE_DEG]
    fine_scores = [_sharpness(columns, heights, angle) for angle in fine_angles]
    best, best_score = float(fine_angles[np.argmax(fine_scores)]), max(fine_scores)

    elsewhere = scores[np.abs(angles - best) >= _OTHER_ANGLE]
    return best if best_score > _BEST_OVER_OTHER_ANGLES * elsewhere.max() else None


def _sharpness(
    columns: NDArray[np.intp] | NDArray[np.floating],
    heights: NDArray[np.float64],
    degrees: float,
) -> float:
    """Tell how few columns hold the points once a shear is undone.

    Args:
        columns (numpy.ndarray of numpy.intp or numpy.floating): Column of each point.
        heights (numpy.ndarray of numpy.float64): Row of each point, from the
            middle of the page.
        degrees (float): The shear to undo.

    Returns:
        float: Sum of the cubed numbers of points in each pair of neighbouring
            columns. Cubes favour one tall pile over many small ones.
    """
    moved = columns - math.tan(math.radians(degrees)) * heights
    moved -= math.floor(moved.min())
    left = moved.astype(np.intp)
    right_share = moved - left
    size = int(left.max()) + 2
    counts = np.bincount(left, 1.0 - right_share, size)
    counts += np.bincount(left + 1, right_share, size)
    return float(np.sum((counts[:-1] + counts[1:]) ** 3))


def _stroke_lean(binary: NDArray[np.uint8], dpi: int) -> float | None:
    """Find the lean of the upright strokes of the letters on the page as scanned.

    A line is fitted to each side of each stroke. The lean is the mean slope of
    the sides that lean alike, found by starting from upright and following the
    mean until it stays. Italics lead it to their own slant.

    Args:
        binary (numpy.ndarray of numpy.uint8): (H, W) page, 0 for ink.
        dpi (int): Resolution of ``binary``.

    Returns:
        float | None: The lean in degrees, positive when the strokes drift right
            going down, or None if the page is too coarse, has too few strokes
            or strokes with no lean in common.
    """
    # The sides of an enlarged scan run along its blocks of pixels, upright.
    step = pixel_height(binary)
    if dpi < step * _STROKES_DPI:
        return None
    page, page_dpi = binary[::step, ::step], dpi / step
    if page_dpi > _FINEST_STROKES_DPI:
        scale = _FINEST_STROKES_DPI / page_dpi
        gray = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        page = np.where(gray > _HALF_WAY, np.uint8(255), np.uint8(0))
        page_dpi = _FINEST_STROKES_DPI
    slopes, rows = _stroke_sides(page, page_dpi)
    # The error of a slope fitted to evenly spaced rows falls with their count cubed.
    weights = rows**3
    lean, settled = 0.0, None
    for _ in range(_MOST_STROKE_ROUNDS):
        alike = np.abs(slopes - lean) * rows <= _STROKE_SLACK_PIXELS
        if np.count_nonzero(alike) < _FEWEST_STROKE_SIDES:
            return None
        if settled is not None and np.array_equal(alike, settled):
            return math.degrees(math.atan(lean))
        lean, settled = float(np.average(slopes[alike], weights=weights[alike])), alike
    return None


def _stroke_sides(
    binary: NDArray[np.uint8], dpi: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit a line to each side of each stroke.

    A side is a chain of steps between ink and paper with one step in every row,
    less its two ends.

    Args:
        binary (numpy.ndarray of numpy.uint8): (H, W) page, 0 for ink.
        dpi (float): Resolution of ``binary``.

    Returns:
        tuple of two numpy.ndarray of numpy.float64: The slope of each side in
            columns per row, and the number of rows it was fitted to.
    """
    shortest = _SHORTEST_STROKE_PIXELS + 2 * _STROKE_END_PIXELS
    tallest = _pixels(_TALLEST_STROKE_INCH, dpi)
    band = _pixels(_STROKE_BAND_INCH, dpi)
    slopes, rows = [], []
    for first_row in range(0, binary.shape[0], band):
        ink = binary[first_row : first_row + band]
        steps = (ink[:, 1:] != ink[:, :-1]).view(np.uint8)
        count, labels = cv2.connectedComponents(steps, connectivity=8)
        # OpenCV's own statistics of the chains cost three times the labelling.
        points = cv2.findNonZero(steps)
        if points is None:
            continue
        xs, ys = points[:, 0, 0], points[:, 0, 1]
        chain = labels[ys, xs]
        top = np.full(count, band, dtype=np.int32)
        bottom = np.zeros(count, dtype=np.int32)
        np.minimum.at(top, chain, ys)
        np.maximum.at(bottom, chain, ys)
        heights = bottom - top + 1
        is_side = np.bincount(chain, minlength=count) == heights
        is_side &= (heights >= shortest) & (heights <= tallest)
        # A chain that the band cuts may be the short end of a tall one.
        is_side &= (top > 0) & (bottom < ink.shape[0] - 1)

        # Rows from the middle of the side, so that they sum to zero along it.
        down = ys - 0.5 * (top + bottom)[chain]
        fitted = heights - 2 * _STROKE_END_PIXELS
        kept = is_side[chain] & (2 * np.abs(down) < fitted[chain])
        length = fitted[is_side].astype(np.float64)
        slopes.append(
            np.bincount(chain[kept], xs[kept] * down[kept], count)[is_side]
            / (length * (length * length - 1) / 12)
        )
        rows.append(length)
    if not slopes:
        return np.empty(0), np.empty(0)
    return np.concatenate(slopes), np.concatenate(rows)
