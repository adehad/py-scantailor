"""Skew of a black-and-white page found by shearing it and scoring the rows.

A shear that lines the text up makes row counts jump between text lines and
gaps, which shows as a large sum of squared differences between neighbouring
rows. Both searches score a coarse scan over the angles and refine the best one
by bisection. ``find_page_skew`` is for whole pages, which may hold columns,
only a few lines, or lines that curve. ``find_skew_binary`` scores whole rows
only.
"""

import math
from collections.abc import Callable
from functools import partial

import numpy as np
from numpy.typing import NDArray

from scantailor.imageproc.analysis import SkewResult
from scantailor.imageproc.binary_shear import shift_blocks
from scantailor.imageproc.reduce_threshold import reduce_threshold

_DEG2RAD = math.pi / 180.0
_COARSE_STEP = 1.0
_PAGE_SCAN_STEP = 0.5
# A whole-row score this low comes from specks, not from lines of text.
_LOW_SCORE = 1000.0
# Halving a smaller page, such as A4 at 150 dpi, blurs the steps between columns.
_HALVED_FROM = 1400
_QUARTERS = 4
# A small shear moves a short word as one block, so its angle hardly shows.
_TIE_WITH_LEVEL = 0.9
# Text scores high near one angle only, a drawing wherever it has long strokes.
_OTHER_ANGLE = 2.5
_TEXT_OVER_OTHER_ANGLES = 1.6
# Lines are curved when the quarters of the width, each at its own angle, line
# up this much better than they do at one angle. Straight lines, columns
# included, stay under 1.1, and lines that sag by 2 pixels across an A4 page at
# 200 dpi reach 1.35.
_CURVED_GAIN = 1.2
# A quarter that scores less than this share of the best one holds too little
# text to give an angle.
_QUARTER_WITH_TEXT = 0.1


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

    Lines that sag or arch have no angle at which they all line up. Each quarter
    then finds its own, and the page's skew is the middle one.

    Args:
        image (numpy.ndarray of numpy.bool): (H, W) page, True for black.
        max_angle (float): Largest skew searched for, both ways, in degrees. The
            confidence needs more than ``_OTHER_ANGLE``.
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
    angles = _PAGE_SCAN_STEP * np.arange(-steps, steps + 1, dtype=np.float64)
    full_size = _DivisionScorer(image)
    scanned = full_size
    if min(image.shape) >= _HALVED_FROM:
        scanned = _DivisionScorer(reduce_threshold(image, 1))
    scans = [scanned.scores_and_quarters(angle) for angle in angles]
    scores = np.array([together for together, _ in scans])
    best = int(np.argmax(scores[:, -1]))
    if scores[best, -1] == 0.0:
        return SkewResult(0.0, 0.0)
    average = np.maximum(scores.mean(axis=0), 1.0)
    division = int(np.argmax(scores[best] / average))

    def sharpness(angle: float) -> float:
        return full_size.scores(angle)[division]

    angle = float(angles[best])
    curved = None
    if accuracy < _PAGE_SCAN_STEP:
        angle, _ = _refine_twice(sharpness, angle, accuracy)
        quarters = np.array([apart for _, apart in scans])
        curved = _curved_lines(full_size, angles, quarters, angle, accuracy, max_angle)
    if curved is None:
        at_angle, at_level = sharpness(angle), sharpness(0.0)
        # Scores grow with the size of the image, so only one size is compared.
        runner_up = _best_elsewhere(scores[:, -1], angles, angle)
        standing_out = float(scanned.scores(angle)[-1] / runner_up)
    else:
        angle, at_angle, at_level, standing_out = curved
    if abs(angle) < min_angle or at_level >= _TIE_WITH_LEVEL * at_angle:
        return SkewResult(0.0, SkewResult.GOOD_CONFIDENCE)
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
    """Find the skew of a small image whose text lines are roughly horizontal.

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

    scorer = _ShearScorer(image)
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


def _refine_twice(
    score: Callable[[float], float], start: float, accuracy: float
) -> tuple[float, float]:
    """Bisect for the best angle within a scan step of a rough one.

    Bisecting the wide bracket can settle beside a narrow peak, so the search
    repeats closer to its first answer.
    """
    angle, best = start, 0.0
    for reach in (_PAGE_SCAN_STEP, 0.5 * _PAGE_SCAN_STEP):
        angle, best = _refine(score, angle, reach, accuracy)
    return angle, best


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
    """Scores how sharply a vertical shear of one image separates its rows."""

    def __init__(self, image: NDArray[np.bool_]) -> None:
        height, width = image.shape
        self._prefix = np.zeros((height, width + 1), dtype=np.int32)
        np.cumsum(image, axis=1, dtype=np.int32, out=self._prefix[:, 1:])

    def score(self, angle: float) -> float:
        """Sum of squared differences between neighbouring rows after the shear.

        Args:
            angle (float): Shear angle in degrees.

        Returns:
            float: The score; larger means better aligned rows.
        """
        shear = math.tan(angle * _DEG2RAD)
        diffs = np.diff(_sheared_row_sums(self._prefix, shear, 1)[0]).astype(np.float64)
        return float(np.dot(diffs, diffs))


class _DivisionScorer:
    """Scores a shear for the whole page, its halves and its quarters.

    The page is held as the change of ink from each row to the next. Rows that
    the shear moves in from outside hold no change, so ink that runs off the
    sheet does not count as a line.

    Attributes:
        width: Width of the page in pixels.
    """

    def __init__(self, image: NDArray[np.bool_]) -> None:
        height, width = image.shape
        self.width = width
        ink = image.view(np.int8)
        # A sum over a quarter of a page fits 16 bits up to a width of 131,068
        # pixels, and the difference of two running sums is right even where the
        # sums themselves wrap around.
        self._prefix = np.zeros((height - 1, width + 1), dtype=np.int16)
        np.cumsum(ink[1:] - ink[:-1], axis=1, dtype=np.int16, out=self._prefix[:, 1:])

    def scores(self, angle: float) -> NDArray[np.float64]:
        """Sum of squared changes between neighbouring rows after the shear.

        Args:
            angle (float): Shear angle in degrees.

        Returns:
            numpy.ndarray of numpy.float64: The scores of the whole page, of its
                halves and of its quarters; larger means better aligned rows.
        """
        return self.scores_and_quarters(angle)[0]

    def scores_and_quarters(
        self, angle: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Score a shear as ``scores`` does, and each quarter of the width by itself.

        Args:
            angle (float): Shear angle in degrees.

        Returns:
            tuple[numpy.ndarray of numpy.float64, numpy.ndarray of numpy.float64]:
                The scores of ``scores``, and one score for each quarter from
                the left.
        """
        shear = math.tan(angle * _DEG2RAD)
        quarters = _sheared_row_sums(self._prefix, shear, _QUARTERS).astype(np.float64)
        halves = quarters[::2] + quarters[1::2]
        whole = halves[0] + halves[1]
        together = [np.vdot(part, part) for part in (whole, halves, quarters)]
        apart = [np.vdot(quarter, quarter) for quarter in quarters]
        return np.array(together), np.array(apart)

    def quarter_score(self, angle: float, quarter: int) -> float:
        """Score a shear for one quarter of the width, counted from the left.

        Args:
            angle (float): Shear angle in degrees.
            quarter (int): The quarter.
        """
        shear = math.tan(angle * _DEG2RAD)
        rows = _sheared_row_sums(self._prefix, shear, _QUARTERS, quarter)[quarter]
        return float(np.vdot(rows, rows))


def _best_elsewhere(
    scanned_scores: NDArray[np.float64], angles: NDArray[np.float64], angle: float
) -> float:
    """Return the best scanned score at least ``_OTHER_ANGLE`` away from an angle."""
    return float(
        scanned_scores[np.abs(angles - angle) >= _OTHER_ANGLE].max(initial=1.0)
    )


def _curved_lines(
    full_size: _DivisionScorer,
    angles: NDArray[np.float64],
    scanned_quarters: NDArray[np.float64],
    straight: float,
    accuracy: float,
    widest_bend: float,
) -> tuple[float, float, float, float] | None:
    """Measure the skew of a page whose lines are curved.

    Args:
        full_size (_DivisionScorer): Scores the page.
        angles (numpy.ndarray of numpy.float64): The scanned angles in degrees.
        scanned_quarters (numpy.ndarray of numpy.float64): (angles, quarters)
            scores of the scan.
        straight (float): The angle that suits the page as a whole.
        accuracy (float): Allowed error of an angle in degrees.
        widest_bend (float): Largest difference between the angles of two
            quarters, in degrees. Strokes of a drawing differ by more.

    Returns:
        tuple[float, float, float, float] | None: The page's angle, the summed
            score of the quarters at their own angles, their summed score with
            the page turned level, and how far the least distinct quarter stands
            out from clearly other angles. None when the lines are straight, when
            the quarters differ by less than their angles can be told apart,
            or when they do not look like text on one curve.
    """
    own_angles, own_scores = np.zeros(_QUARTERS), np.zeros(_QUARTERS)
    for quarter in range(_QUARTERS):
        start = float(angles[np.argmax(scanned_quarters[:, quarter])])
        own_angles[quarter], own_scores[quarter] = _refine_twice(
            partial(full_size.quarter_score, quarter=quarter), start, accuracy
        )
    if (
        own_scores.sum()
        <= _CURVED_GAIN * full_size.scores_and_quarters(straight)[1].sum()
    ):
        return None
    lettered = own_scores >= _QUARTER_WITH_TEXT * own_scores.max()
    # A shear moves the ends of a quarter apart by whole pixels, so its angle
    # is known to one such step at best.
    one_pixel = math.degrees(math.atan(_QUARTERS / full_size.width))
    if not 2 * one_pixel < np.ptp(own_angles[lettered]) <= widest_bend:
        return None
    angle = float(np.median(own_angles[lettered]))
    level = sum(
        full_size.quarter_score(float(own - angle), quarter)
        for quarter, own in enumerate(own_angles)
    )
    nearest_scanned = np.abs(angles[:, None] - own_angles).argmin(axis=0)
    standing_out = min(
        scanned_quarters[nearest_scanned[quarter], quarter]
        / _best_elsewhere(scanned_quarters[:, quarter], angles, own_angles[quarter])
        for quarter in np.flatnonzero(lettered)
    )
    if standing_out < _TEXT_OVER_OTHER_ANGLES:
        # Strokes of a drawing also suit each quarter at an angle of its own.
        return None
    return angle, float(own_scores.sum()), float(level), float(standing_out)


def _sheared_row_sums(
    prefix: NDArray[np.signedinteger],
    shear: float,
    strips: int,
    only: int | None = None,
) -> NDArray[np.int64]:
    """Row sums of vertical strips of a sheared image, without building it.

    Shearing moves whole column blocks along y, so the row sums of the result
    follow from the running sums of each row.

    Args:
        prefix (numpy.ndarray of numpy.signedinteger): (H, W + 1) running sums
            along each row, starting at 0.
        shear (float): Downward shift in pixels per column.
        strips (int): Number of strips of equal width.
        only (int | None): The one strip to sum; None sums them all.

    Returns:
        numpy.ndarray of numpy.int64: (strips, H) sums, 0 for a strip left out.
    """
    height, width = prefix.shape[0], prefix.shape[1] - 1
    sums = np.zeros((strips, height), dtype=np.int64)
    blocks = shift_blocks(width, shear, 0.5 * width)
    for strip, row_sums in enumerate(sums):
        if only is not None and strip != only:
            continue
        left, right = strip * width // strips, (strip + 1) * width // strips
        for block_start, block_stop, shift in blocks:
            start, stop = max(block_start, left), min(block_stop, right)
            if start >= stop or abs(shift) >= height:
                continue
            block = prefix[:, stop] - prefix[:, start]
            if shift > 0:
                row_sums[shift:] += block[: height - shift]
            elif shift < 0:
                row_sums[: height + shift] += block[-shift:]
            else:
                row_sums += block
    return sums
