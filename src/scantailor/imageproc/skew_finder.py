"""Skew of a black-and-white page found by shearing it and scoring the rows.

A shear that lines the text up makes row counts jump between text lines and
gaps, which shows as a large sum of squared differences between nearby rows.
Both searches score a coarse scan over the angles, refine the best one by
bisection, and compare rows further apart in enlarged scans. :func:`find_page_skew`
is for whole pages, which may hold columns or only a few lines.
:func:`find_skew_binary` scores whole rows only.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.imageproc.binary_shear import shift_blocks
from scantailor.imageproc.reduce_threshold import reduce_threshold

_DEG2RAD = math.pi / 180.0
_COARSE_STEP = 1.0
_PAGE_SCAN_STEP = 0.5
_LOW_SCORE = 1000.0
"""Whole-row score up to which the best angle comes from specks, not from text lines."""

_HALVED_FROM = 1400
"""Least shorter side of a page that is halved, in pixels.

Halving a smaller page, such as A4 at 150 dpi, blurs the steps between columns.
"""

_QUARTERS = 4
_TIE_WITH_LEVEL = 0.9
"""Share of the best score at which the level page ties with it.

A small shear moves a short word as one block, so its angle hardly shows.
"""

_OTHER_ANGLE = 2.5
"""Least distance in degrees from the best angle to another one it is compared with.

Text scores high near one angle only, a drawing wherever it has long strokes.
"""

_TEXT_OVER_OTHER_ANGLES = 1.6
_TALLEST_PIXEL = 8
"""Greatest height of an enlarged pixel that is looked for.

Deskew looks at 300 dpi at most, so this covers originals down to 38 dpi.
"""

_MORE_ALIKE = 0.5
"""How much more alike edge counts are in rows one pixel height apart than in
neighbours.

It is a share of all edges. Turned text that was not enlarged stays below 0.4.
"""

_EDGE_COLUMN_STEP = 8
"""Step between the columns whose edges are counted.

Edges repeat along a row, so a sample of the columns is enough and costs less.
"""

_TURNED_COLUMNS = 64
"""Columns turned at a time, few enough to keep the turned copy in the cache."""


@dataclass(frozen=True)
class SkewResult:
    """Result of skew detection."""

    angle: float
    """Detected skew angle in degrees.

    Positive values indicate clockwise skew (text slants to the right), negative values
    indicate counter-clockwise skew (text slants to the left).
    """
    confidence: float
    """Confidence score for the detection.

    Higher values indicate more reliable detection. A value >= 2.0 is considered good
    confidence.
    """
    method: str = "content"
    """Which detector measured the angle, for the log."""

    GOOD_CONFIDENCE: ClassVar[float] = 2.0

    def is_confident(self) -> bool:
        """Return True if confidence meets the threshold for reliability."""
        return self.confidence >= self.GOOD_CONFIDENCE


def find_page_skew(
    image: NDArray[np.bool_],
    *,
    max_angle: float = 7.0,
    min_angle: float = 0.1,
    accuracy: float = 0.1,
) -> SkewResult:
    """Find the skew of a page that may hold several columns of text.

    The lines of neighbouring columns need not be level with each other, and the
    slope from one column to the next then looks like a skew. Quarters of
    the page are scored apart to find the angle roughly. The search goes on with
    the whole page, its halves or its quarters, whichever makes the lines stand
    out most: the widest is the most exact where the columns do line up.

    Args:
        image (numpy.ndarray of numpy.bool): (H, W) page, True for black.
        max_angle (float): Largest skew searched for, both ways, in degrees. The
            confidence needs more than :data:`_OTHER_ANGLE`.
        min_angle (float): Smaller angles are reported as no skew.
        accuracy (float): Allowed error of the angle in degrees.

    Returns:
        SkewResult: The skew, positive for a page turned clockwise, and how far
            its score stands out from those of clearly different angles.

    Raises:
        ValueError: If the image is empty.
    """
    if image.size == 0:
        raise ValueError("image is empty")

    steps = int(max_angle / _PAGE_SCAN_STEP)
    angles = _PAGE_SCAN_STEP * np.arange(-steps, steps + 1)
    rows_apart = pixel_height(image)
    full_size = _DivisionScorer(image, rows_apart)
    scanned = full_size
    if min(image.shape) >= _HALVED_FROM:
        half_height = math.ceil(rows_apart / 2)
        scanned = _DivisionScorer(reduce_threshold(image, 1), half_height)
    scores = np.array([scanned.scores(angle) for angle in angles])
    best = int(np.argmax(scores[:, -1]))
    if scores[best, -1] == 0.0:
        return SkewResult(0.0, 0.0)
    average = np.maximum(scores.mean(axis=0), 1.0)
    division = int(np.argmax(scores[best] / average))

    def sharpness(angle: float) -> float:
        return full_size.scores(angle)[division]

    angle = float(angles[best])
    if accuracy < _PAGE_SCAN_STEP:
        # Bisecting the wide bracket can settle beside a narrow peak, so the
        # search repeats closer to its first answer.
        for reach in (_PAGE_SCAN_STEP, 0.5 * _PAGE_SCAN_STEP):
            angle, _ = _refine(sharpness, angle, reach, accuracy)
    if abs(angle) < min_angle or sharpness(0.0) >= _TIE_WITH_LEVEL * sharpness(angle):
        return SkewResult(0.0, SkewResult.GOOD_CONFIDENCE)
    # Scores grow with the size of the image, so only one size is compared.
    elsewhere = np.abs(angles - angle) >= _OTHER_ANGLE
    runner_up = scores[elsewhere, -1].max(initial=1.0)
    standing_out = float(scanned.scores(angle)[-1] / runner_up)
    return SkewResult(
        -angle, SkewResult.GOOD_CONFIDENCE * standing_out / _TEXT_OVER_OTHER_ANGLES
    )


def find_skew_binary(
    image: NDArray[np.bool_],
    *,
    max_angle: float = 7.0,
    min_angle: float = 0.1,
    accuracy: float = 0.1,
) -> SkewResult:
    """Find the skew of an image whose text lines are roughly horizontal.

    Args:
        image (numpy.ndarray of numpy.bool): (H, W) page, True for black.
        max_angle (float): Largest skew searched for, both ways, in degrees.
        min_angle (float): Smaller angles are reported as no skew.
        accuracy (float): Allowed error of the angle in degrees.

    Returns:
        SkewResult: The skew, positive for a page turned clockwise, and how far
            its score stands out from the other angles.

    Raises:
        ValueError: If the image is empty.
    """
    if image.size == 0:
        raise ValueError("image is empty")

    scorer = _ShearScorer(image, pixel_height(image))
    scores: list[float] = []
    best_coarse_score = 0.0
    best_coarse_angle = -max_angle
    angle = -max_angle
    while angle <= max_angle:
        score = scorer.score(angle)
        scores.append(score)
        if score > best_coarse_score:
            best_coarse_angle = angle
            best_coarse_score = score
        angle += _COARSE_STEP
    sum_coarse = sum(scores)
    num_coarse = len(scores)

    if accuracy >= _COARSE_STEP:
        confidence = 0.0
        if sum_coarse > 0:
            confidence = best_coarse_score / sum_coarse * num_coarse
        return SkewResult(-best_coarse_angle, confidence - 1.0)

    best_angle, best_score = _refine(
        scorer.score, best_coarse_angle, 0.5 * _COARSE_STEP, accuracy
    )
    if abs(best_angle) < min_angle:
        return SkewResult(0.0, SkewResult.GOOD_CONFIDENCE)
    if best_score <= _LOW_SCORE:
        return SkewResult(-best_angle, 0.0)

    confidence = best_score / sum_coarse * num_coarse if sum_coarse > 0 else 0.0
    return SkewResult(-best_angle, confidence - 1.0)


def _refine(
    score: Callable[[float], float], start: float, reach: float, accuracy: float
) -> tuple[float, float]:
    """Bisect for the angle with the best score around a rough one.

    Args:
        score (Callable[[float], float]): Scores a shear angle in degrees.
        start (float): The rough angle.
        reach (float): How far from ``start`` to search, in degrees.
        accuracy (float): Allowed error of the angle in degrees.

    Returns:
        tuple[float, float]: The best angle and its score.
    """
    bracket_high, bracket_low = start + reach, start - reach
    angle_plus, angle_minus = bracket_high, bracket_low
    score_plus, score_minus = score(angle_plus), score(angle_minus)
    while angle_plus - angle_minus > accuracy:
        if score_plus > score_minus:
            angle_minus = 0.5 * (angle_plus + angle_minus)
            score_minus = score(angle_minus)
        elif score_plus < score_minus:
            angle_plus = 0.5 * (angle_plus + angle_minus)
            score_plus = score(angle_plus)
        else:
            break

    if score_plus > score_minus:
        return angle_plus, score_plus
    if score_plus < score_minus:
        return angle_minus, score_minus
    # Both ends sit on a flat top of the score profile. The bisection may have
    # narrowed onto one side of it, so find where the flat stretch ends on each
    # side and report its centre.
    low = _flat_top_edge(score, angle_minus, bracket_low, score_plus, accuracy)
    high = _flat_top_edge(score, angle_plus, bracket_high, score_plus, accuracy)
    return 0.5 * (low + high), score_plus


def _flat_top_edge(
    score: Callable[[float], float],
    inside: float,
    outside: float,
    top_score: float,
    accuracy: float,
) -> float:
    """Bisect for where a flat top of the score profile ends.

    Args:
        score (Callable[[float], float]): Scores a shear angle in degrees.
        inside (float): An angle known to score ``top_score``.
        outside (float): The end of the search bracket on that side.
        top_score (float): The score on the flat top.
        accuracy (float): Allowed error of the edge in degrees.

    Returns:
        float: The angle furthest from ``inside`` towards ``outside`` that still
            scores ``top_score``, to within ``accuracy``.
    """
    if inside == outside or score(outside) == top_score:
        return outside
    while abs(outside - inside) > accuracy:
        middle = 0.5 * (inside + outside)
        if score(middle) == top_score:
            inside = middle
        else:
            outside = middle
    return inside


class _ShearScorer:
    """Scores how sharply a vertical shear of one image separates its rows.

    Args:
        image (numpy.ndarray of numpy.bool): (H, W) page, True for black.
        rows_apart (int): The height of the page's pixels, see :func:`pixel_height`.
    """

    def __init__(self, image: NDArray[np.bool_], rows_apart: int) -> None:
        self._running = _running_columns(image.view(np.int8), np.int32)
        self._rows_apart = rows_apart

    def score(self, angle: float) -> float:
        """Sum of squared differences between rows ``rows_apart`` apart after the shear.

        Args:
            angle (float): Shear angle in degrees.

        Returns:
            float: The score; larger means better aligned rows.
        """
        shear = math.tan(angle * _DEG2RAD)
        rows = _sheared_row_sums(self._running, shear, 1)[0].astype(np.float64)
        diffs = rows[self._rows_apart :] - rows[: -self._rows_apart]
        return float(np.dot(diffs, diffs))


class _DivisionScorer:
    """Scores a shear for the whole page, its halves and its quarters.

    The page is held as the change of ink from each row to the one
    ``rows_apart`` below it. Rows that the shear moves in from outside hold no
    change, so ink that runs off the sheet does not count as a line.

    Args:
        image (numpy.ndarray of numpy.bool): (H, W) page, True for black.
        rows_apart (int): The height of the page's pixels, see :func:`pixel_height`.
    """

    def __init__(self, image: NDArray[np.bool_], rows_apart: int) -> None:
        ink = image.view(np.int8)
        # A sum over a quarter of a page fits 16 bits up to a width of 131,068
        # pixels, and the difference of two running sums is right even where the
        # sums themselves wrap around.
        self._running = _running_columns(ink[rows_apart:] - ink[:-rows_apart], np.int16)

    def scores(self, angle: float) -> NDArray[np.float64]:
        """Sum of squared changes between rows after the shear.

        Args:
            angle (float): Shear angle in degrees.

        Returns:
            numpy.ndarray of numpy.float64: The scores of the whole page, of its
                halves and of its quarters; larger means better aligned rows.
        """
        shear = math.tan(angle * _DEG2RAD)
        quarters = _sheared_row_sums(self._running, shear, _QUARTERS).astype(np.float64)
        halves = quarters[::2] + quarters[1::2]
        whole = halves[0] + halves[1]
        return np.array([np.vdot(part, part) for part in (whole, halves, quarters)])


def pixel_height(image: NDArray[np.bool_] | NDArray[np.uint8]) -> int:
    """Rows that one pixel of the original covers in a scan that was enlarged.

    All ink edges of such a scan lie between those pixels. Compared from one row
    to the next they line up at 0 degrees, whatever the slope of the text.

    Args:
        image (numpy.ndarray of numpy.bool or numpy.uint8): (H, W) page in
            two values, one for black and one for white.

    Returns:
        int: The height, rounded where it is uneven. It is 1 for other scans,
            also ones enlarged smoothly, except for level pages whose edges
            repeat or lie in few rows, such as ruled paper, tables and
            halftones.
    """
    columns = image[:, ::_EDGE_COLUMN_STEP]
    edges = np.count_nonzero(columns[1:] != columns[:-1], axis=1)
    heights = range(1, min(_TALLEST_PIXEL, edges.size // 2) + 1)
    unlike = [int(np.abs(edges[n:] - edges[:-n]).sum()) for n in heights]
    if not unlike or unlike[0] - min(unlike) <= _MORE_ALIKE * edges.sum():
        return 1
    # Twice the height fits as well as the height itself, so the first fit counts.
    good_fit = 0.5 * (min(unlike) + unlike[0])
    return next(n for n in heights if unlike[n - 1] < good_fit)


def _running_columns(
    image: NDArray[np.int8], dtype: type[np.signedinteger]
) -> NDArray[np.signedinteger]:
    """Sum the columns of an image from the left edge up to each column.

    Args:
        image (numpy.ndarray of numpy.int8): (H, W) values.
        dtype (type[numpy.signedinteger]): Type of the sums; they may wrap around.

    Returns:
        numpy.ndarray of numpy.signedinteger: (W + 1, H) sums, zeros first. A
            column of the image is a row here, so reading one is a single
            stretch of memory.
    """
    height, width = image.shape
    running = np.zeros((width + 1, height), dtype=dtype)
    if height == 0:
        # A page of one row has no changes, and OpenCV turns no empty image.
        return running
    for left in range(0, width, _TURNED_COLUMNS):
        turned = cv2.transpose(image[:, left : left + _TURNED_COLUMNS])
        for column, values in enumerate(turned, left):
            np.add(running[column], values, out=running[column + 1], dtype=dtype)
    return running


def _sheared_row_sums(
    running: NDArray[np.signedinteger], shear: float, strips: int
) -> NDArray[np.signedinteger]:
    """Row sums of vertical strips of a sheared image, without building it.

    Shearing moves whole column blocks along y, so the row sums of the result
    follow from the running sums of the columns.

    Args:
        running (numpy.ndarray of numpy.signedinteger): (W + 1, H) sums from
            :func:`_running_columns`. The sum over a strip must fit their type.
        shear (float): Downward shift in pixels per column.
        strips (int): Number of strips of equal width.

    Returns:
        numpy.ndarray of numpy.signedinteger: (strips, H) sums of the same type.
    """
    height, width = running.shape[1], running.shape[0] - 1
    sums = np.zeros((strips, height), dtype=running.dtype)
    block = np.empty(height, dtype=running.dtype)
    blocks = shift_blocks(width, shear, 0.5 * width)
    for strip, row_sums in enumerate(sums):
        left, right = strip * width // strips, (strip + 1) * width // strips
        for block_start, block_stop, shift in blocks:
            start, stop = max(block_start, left), min(block_stop, right)
            if start >= stop or abs(shift) >= height:
                continue
            np.subtract(running[stop], running[start], out=block)
            if shift > 0:
                row_sums[shift:] += block[: height - shift]
            elif shift < 0:
                row_sums[: height + shift] += block[-shift:]
            else:
                row_sums += block
    return sums
