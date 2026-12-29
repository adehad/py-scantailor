"""Trace the text lines of a page, as the output stage's automatic dewarping does.

The page is reduced to 200 dpi, binarised and cleaned to find the left and right
content bounds. A ridge map built from the second derivative of the blurred
image along the text columns then marks the lines. Seeds are taken where the
middle line between the bounds crosses a ridge, and each seed is followed
towards both bounds along the ridge, looking ahead past word gaps and dead ends.
The traced lines are refined with snakes.
"""

import math
from dataclasses import dataclass, field
from functools import partial

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.core.debug_images import DebugImages
from scantailor.core.models import Dpi
from scantailor.dewarping.grid_filters import (
    directional_gradient,
    directional_sobel,
    gauss_blur,
)
from scantailor.dewarping.line_geometry import (
    Line,
    Point,
    grid_line_cells,
    line_bounded_by_rect,
    line_intersection,
    lines_within_image,
    normal_vector,
    projection_dist,
    projection_point,
    q_round,
)
from scantailor.dewarping.text_line_refiner import refine_text_lines
from scantailor.dewarping.vert_content_bounds import detect_vert_content_bounds
from scantailor.imageproc import debug_drawing as draw
from scantailor.imageproc.binarize import binarize_wolf
from scantailor.imageproc.filters import bgr_to_gray, stretch_gray_range
from scantailor.imageproc.row_bands import RowBand, map_row_strips

_WORKING_DPI = 200
"""Resolution the tracer works at."""

_KEEP_DPI_MIN = 180
"""Least resolution of a page that is left as it is."""

_KEEP_DPI_MAX = 220
"""Greatest resolution of a page that is left as it is."""

_WOLF_WINDOW = 31
_WOLF_K = 0.3
_FIRST_DERIVATIVE_SIGMA = 6.0
"""Standard deviation of the Gaussian blur of the first derivative.

It is in pixels at the working resolution.
"""

_ABS_SECOND_DERIVATIVE_SIGMA = 12.0
"""Standard deviation of the Gaussian blur of the absolute second derivative.

It is in pixels at the working resolution.
"""

_RIDGE_THRESHOLD_NUMERATOR = 15.0
"""Numerator of the least share of the strongest response that is a ridge.

The denominator is :data:`_RIDGE_THRESHOLD_DENOMINATOR`.
"""

_RIDGE_THRESHOLD_DENOMINATOR = 255.0
_CLOSING_BRICK = 21
_TRACE_STEP_DISTANCE = 10
_MAX_SAME_LINE_DISTANCE = 25
"""Greatest distance between traces that meet and follow one line of text.

It is an eighth of an inch. The tops and feet of taller letters are two ridges.
"""

_MAX_WORD_GAP = 50
"""Columns a trace crosses without a ridge before the line of text has ended.

They are a quarter of an inch.
"""

_LOOK_AHEAD = 50.0
"""Columns over which a reward ahead of a trace loses most of its weight."""

_VALLEY_WEIGHT = 20.0
"""Cost of a cell in a valley as strong as the page's strongest ridge.

The cells of that ridge earn 2, so no path to a neighbouring line pays off.
"""

_SLANT_COST = 0.1
"""Cost of a step that changes row on a ridge, where it stays below any reward."""

_GAP_SLANT_COST = 6.0
"""Cost of a step that changes row off a ridge.

17 rows cost more than the 100 a trace can collect at most, 2 a cell with
:data:`_LOOK_AHEAD`, so a heading's trace does not drop to the next line.
"""

_SNAKE_ITERATIONS = 100
_MAX_END_GAP_FRACTION = 0.3
"""Greatest distance of a line's ends from the bounds, as a share of its chord.

A line that ends further away shapes no model.
"""

_CURVATURE_ANGLE_DEG = 6.0
"""Least turn in degrees between neighbouring segments that is a bend."""

_FLOAT_EPS = 1.1920929e-07
_SQUARING_BYTES_PER_PIXEL = 8
"""Bytes per pixel of a strip's distances, squared in double precision to be rounded."""

_SEED_PURPLE = (0x6D, 0, 0x2D)
"""Upstream's colour of the mid-line seeds in the debug image, as BGR."""


@dataclass(frozen=True)
class VerticalBounds:
    """The left and right content bounds as lines running from top to bottom."""

    first: Line
    """The left bound."""
    second: Line
    """The right bound."""


@dataclass
class TextLineResult:
    """What the tracer found."""

    lines: list[NDArray[np.float64]] = field(default_factory=list)
    """Traced lines, each of shape ``(n, 2)``.

    They run from the left bound to the right one, in the input image's pixels.
    """
    short_lines: list[NDArray[np.float64]] = field(default_factory=list)
    """Lines that end too far from the bounds to shape a model, such as verse and the
    last line of a paragraph. They still tell whether a model levels the page, for which
    their traces need no refining.
    """
    vertical_bounds: VerticalBounds | None = None
    """The content bounds in the input image's pixels."""
    traced_count: int = 0
    """Lines the ridge tracing found before the filters that drop short, stray and
    doubly bent ones; :attr:`lines` holds the survivors.
    """


def trace_text_lines(
    image: NDArray[np.uint8],
    dpi: Dpi | tuple[float, float] | float = 300.0,
    content_rect: tuple[int, int, int, int] | None = None,
    dbg: DebugImages | None = None,
) -> TextLineResult:
    """Trace the text lines of a page.

    Args:
        image (numpy.ndarray of numpy.uint8):
            2-D gray, or BGR(A), page with dark text on a
            light background.
        dpi (Dpi | tuple[float, float] | float): Resolution of ``image``, as one
            value or (horizontal, vertical).
        content_rect (tuple[int, int, int, int] | None): (x, y, width, height)
            of the content in ``image`` pixels; ink outside it is ignored. None
            takes the whole image.
        dbg (DebugImages | None): Receives each step's image, at the
            tracer's working resolution.

    Returns:
        TextLineResult: The traced lines and the vertical content bounds, in
            ``image`` pixels.
    """
    dpi_h, dpi_v = whole_dpi(dpi)
    gray = np.asarray(bgr_to_gray(image) if image.ndim == 3 else image, dtype=np.uint8)
    height, width = gray.shape

    downscaled = _downscale(gray, dpi_h, dpi_v)
    if dbg is not None:
        dbg.add(downscaled, "downscaled")
    scaled_height, scaled_width = downscaled.shape
    factor_x = scaled_width / width
    factor_y = scaled_height / height

    if content_rect is None:
        content_rect = (0, 0, width, height)
    scaled_rect = _scale_rect(content_rect, factor_x, factor_y)

    ink = binarize_wolf(downscaled, _WOLF_WINDOW, k=_WOLF_K) == 0
    if dbg is not None:
        dbg.add(ink, "binarized")
    ink = _sanitize_binary_image(ink, scaled_rect)
    if dbg is not None:
        dbg.add(ink, "sanitized")
    bounds = detect_vert_content_bounds(ink, dbg)
    if dbg is not None:
        dbg.add(_visualize_vertical_bounds(ink, bounds), "vertBounds")
    del ink

    polylines, traced_count = _extract_text_lines(
        stretch_gray_range(downscaled, 0.0, 0.0), bounds, dbg
    )
    if dbg is not None:
        dbg.add(_visualize_polylines(downscaled, polylines), "traced")
    polylines = _filter_out_of_bounds_curves(polylines, bounds)
    lines: list[NDArray[np.float64]] = []
    short_lines: list[NDArray[np.float64]] = []
    for polyline in polylines:
        (lines if _reaches_bounds(polyline, bounds) else short_lines).append(polyline)
    if dbg is not None:
        dbg.add(_visualize_polylines(downscaled, lines), "filtered1")

    down = _average_unit_vector(bounds)
    down_norm = math.hypot(*down)
    down = (down[0] / down_norm, down[1] / down_norm)
    if down[1] < 0:
        down = (-down[0], -down[1])
    lines = refine_text_lines(downscaled, lines, down, _SNAKE_ITERATIONS, dbg)
    lines = [line for line in lines if _is_curvature_consistent(line)]
    if dbg is not None:
        dbg.add(_visualize_polylines(downscaled, lines), "filtered2")

    to_original = np.array([1.0 / factor_x, 1.0 / factor_y])
    return TextLineResult(
        lines=[line * to_original for line in lines],
        short_lines=[line * to_original for line in short_lines],
        vertical_bounds=VerticalBounds(
            first=_scale_line(bounds[0], to_original),
            second=_scale_line(bounds[1], to_original),
        ),
        traced_count=traced_count,
    )


def traced_pixels_per_pixel(dpi: Dpi | tuple[float, float] | float) -> float:
    """Tell how many pixels the tracer works on for each pixel of a page.

    Args:
        dpi (Dpi | tuple[float, float] | float): Resolution of the page.

    Returns:
        float: Pixels of the page as :func:`trace_text_lines` resamples it, over
            the page's own; above 1 for a page coarser than the tracer works at.
    """
    dpi_h, dpi_v = whole_dpi(dpi)
    if all(_KEEP_DPI_MIN <= value <= _KEEP_DPI_MAX for value in (dpi_h, dpi_v)):
        return 1.0
    return (_WORKING_DPI / dpi_h) * (_WORKING_DPI / dpi_v)


def whole_dpi(dpi: Dpi | tuple[float, float] | float) -> tuple[int, int]:
    """Horizontal and vertical resolution as whole numbers, as C++ holds them.

    Args:
        dpi (Dpi | tuple[float, float] | float): Resolution of the page.

    Returns:
        tuple[int, int]: Dots per inch across and down, at least 1 each.
    """
    if isinstance(dpi, tuple):
        dpi_h, dpi_v = dpi
    elif isinstance(dpi, int | float):
        dpi_h = dpi_v = float(dpi)
    else:
        dpi_h, dpi_v = float(dpi.horizontal), float(dpi.vertical)
    return max(1, round(dpi_h)), max(1, round(dpi_v))


def _downscale(gray: NDArray[np.uint8], dpi_h: int, dpi_v: int) -> NDArray[np.uint8]:
    """Resample to about 200 dpi; a resolution already near 200 is left alone."""
    height, width = gray.shape
    if all(_KEEP_DPI_MIN <= value <= _KEEP_DPI_MAX for value in (dpi_h, dpi_v)):
        return gray
    new_width = max(1, width * _WORKING_DPI // dpi_h)
    new_height = max(1, height * _WORKING_DPI // dpi_v)
    if (new_width, new_height) == (width, height):
        return gray
    shrinking = new_width <= width and new_height <= height
    resized = cv2.resize(
        gray,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR,
    )
    return np.asarray(resized, dtype=np.uint8)


def _scale_rect(
    rect: tuple[int, int, int, int], factor_x: float, factor_y: float
) -> tuple[int, int, int, int]:
    """Scale a rectangle, rounding position and size separately, like Qt does."""
    x, y, width, height = rect
    return (
        q_round(factor_x * x),
        q_round(factor_y * y),
        q_round(factor_x * width),
        q_round(factor_y * height),
    )


def _scale_line(line: Line, factors: NDArray[np.float64]) -> Line:
    (x1, y1), (x2, y2) = line
    return (
        (x1 * float(factors[0]), y1 * float(factors[1])),
        (x2 * float(factors[0]), y2 * float(factors[1])),
    )


def _seed_fill(
    seed: NDArray[np.bool_], mask: NDArray[np.bool_], connectivity: int
) -> NDArray[np.bool_]:
    """Components of ``mask`` that contain at least one ``seed`` pixel."""
    count, labels = cv2.connectedComponents(
        mask.view(np.uint8), connectivity=connectivity
    )
    tagged = np.zeros(count, dtype=bool)
    tagged[labels[seed & mask]] = True
    filled = np.zeros_like(mask)
    filled[mask] = tagged[labels[mask]]
    return filled


def _open_brick(ink: NDArray[np.bool_], width: int, height: int) -> NDArray[np.bool_]:
    """Opening by a rectangle that cannot fit by going off the image."""
    kernel = np.ones((height, width), dtype=np.uint8)
    eroded = cv2.erode(
        ink.astype(np.uint8),
        kernel,
        anchor=(width // 2, height // 2),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    # OpenCV's dilation does not mirror the kernel, so an even-sized brick needs
    # the mirrored anchor to undo the shift of the erosion.
    dilated = cv2.dilate(
        eroded, kernel, anchor=(width - 1 - width // 2, height - 1 - height // 2)
    )
    return np.asarray(dilated, dtype=bool)


def _sanitize_binary_image(
    ink: NDArray[np.bool_], content_rect: tuple[int, int, int, int]
) -> NDArray[np.bool_]:
    """Remove what would mislead the bounds detection.

    Components touching the image border go, then everything that is not at
    least part of a 2x3 or a 3x2 block of ink, then everything outside the
    content rectangle.

    Args:
        ink (numpy.ndarray of numpy.bool): True for ink.
        content_rect (tuple[int, int, int, int]): ``(x, y, width, height)`` to keep.

    Returns:
        numpy.ndarray of numpy.bool: The cleaned page.
    """
    height, width = ink.shape
    frame = np.zeros_like(ink)
    frame[0, :] = frame[-1, :] = True
    frame[:, 0] = frame[:, -1] = True
    ink = ink & ~_seed_fill(frame, ink, 8)

    seeds = _open_brick(ink, 2, 3) | _open_brick(ink, 3, 2)
    ink = _seed_fill(seeds, ink, 8)

    x, y, rect_width, rect_height = content_rect
    inside = np.zeros_like(ink)
    inside[
        max(0, y) : max(0, min(height, y + rect_height)),
        max(0, x) : max(0, min(width, x + rect_width)),
    ] = True
    return ink & inside


def _average_unit_vector(bounds: tuple[Line, Line]) -> tuple[float, float]:
    """Unit vector along the mean direction of the two bounds."""
    units = []
    for (x1, y1), (x2, y2) in bounds:
        dx, dy = x2 - x1, y2 - y1
        norm = math.hypot(dx, dy)
        units.append((dx / norm, dy / norm))
    sx = units[0][0] + units[1][0]
    sy = units[0][1] + units[1][1]
    norm = math.hypot(sx, sy)
    return sx / norm, sy / norm


def _mid_line(line1: Line, line2: Line) -> Line:
    """The line half way between two bounds, through their crossing if they cross."""
    crossing = line_intersection(line1, line2)
    if crossing is None:
        p1 = line2[0]
        p2 = projection_point(line1, p1)
        origin = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
        vector = (line2[1][0] - line2[0][0], line2[1][1] - line2[0][1])
        return (origin, (origin[0] + vector[0], origin[1] + vector[1]))
    units = []
    for (x1, y1), (x2, y2) in (line1, line2):
        norm = math.hypot(x2 - x1, y2 - y1)
        units.append(((x2 - x1) / norm, (y2 - y1) / norm))
    return (
        crossing,
        (
            crossing[0] + 0.5 * (units[0][0] + units[1][0]),
            crossing[1] + 0.5 * (units[0][1] + units[1][1]),
        ),
    )


def _squared_distance_map(ink: NDArray[np.bool_]) -> NDArray[np.int32]:
    """Squared distance of each ink pixel to the nearest background or border.

    Args:
        ink (numpy.ndarray of numpy.bool): True for ink.

    Returns:
        numpy.ndarray of numpy.int32: Squared distances, zero on the background.
    """
    padded = np.pad(ink, 1, constant_values=False).astype(np.uint8)
    distances = np.asarray(
        cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE),
        dtype=np.float32,
    )
    del padded
    squared = np.empty(ink.shape, dtype=np.int32)
    map_row_strips(
        ink.shape,
        _SQUARING_BYTES_PER_PIXEL,
        partial(_square_rows, squared, distances[1:-1, 1:-1]),
    )
    return squared


def _square_rows(
    squared: NDArray[np.int32], distances: NDArray[np.float32], strip: RowBand
) -> None:
    """Write a strip's exact distances, squared, as whole numbers."""
    # The precise mask gives exact Euclidean distances; squaring them in double
    # precision keeps the float32 rounding well below the 0.5 that rint absorbs.
    exact = np.square(distances[strip.rows], dtype=np.float64)
    squared[strip.rows] = np.rint(exact, out=exact)


def _find_mid_line_seeds(
    sedm: NDArray[np.int32], mid_line: Line
) -> list[tuple[int, int]]:
    """Cells along the middle line where the distance map peaks, then drops."""
    height, width = sedm.shape
    clipped = line_bounded_by_rect(mid_line, (0.0, 0.0, width - 1.0, height - 1.0))
    if clipped is not None:
        mid_line = clipped
    seeds = []
    previous = (0, 0)
    previous_level = 0
    direction = 1
    for x, y in grid_line_cells(mid_line):
        if not (0 <= x < width and 0 <= y < height):
            continue
        level = int(sedm[y, x])
        if (level - previous_level) * direction < 0:
            if direction > 0:
                seeds.append(previous)
            direction *= -1
        previous = (x, y)
        previous_level = level
    return seeds


def _step_rewards(
    ridge: NDArray[np.float32], on_ridge: NDArray[np.bool_]
) -> NDArray[np.float32]:
    """What a trace gains by stepping onto each cell of a column.

    Args:
        ridge (numpy.ndarray of numpy.float32): Ridge response in the column, as
            a share of the strongest one on the page.
        on_ridge (numpy.ndarray of numpy.bool): Cells that lie on a line of text.

    Returns:
        numpy.ndarray of numpy.float32: On a ridge, 1 plus the response, which
            draws a trace to the middle of the text. Off it, zero, or less in
            the valley between two lines.
    """
    valley = np.minimum(ridge, np.float32(0.0)) * np.float32(_VALLEY_WEIGHT)
    return np.where(on_ridge, ridge + np.float32(1.0), valley)


def _best_steps(
    ridge: NDArray[np.float32], ridges: NDArray[np.bool_], start: int, stop: int
) -> NDArray[np.int8]:
    """For every cell, the row change of the best step into the next column.

    The best step starts the path that collects the most reward, where a reward
    counts for less the further ahead it lies. A path into the tail of a comma
    ends after a few cells, so the path along the line of text beats it.

    Args:
        ridge (numpy.ndarray of numpy.float32): Ridge response.
        ridges (numpy.ndarray of numpy.bool): Cells that lie on a line of text.
        start (int): First column paths step from.
        stop (int): Column they run to, on either side of ``start``.

    Returns:
        numpy.ndarray of numpy.int8: -1, 0 or 1, of shape ``(width, height)`` so
            that one column of the page is contiguous. Zero in the columns that
            are not between ``start`` and ``stop``.
    """
    height, width = ridge.shape
    steps = np.zeros((width, height), dtype=np.int8)
    share = np.float32(1.0 / (float(ridge.max()) if ridge.max() > 0.0 else 1.0))
    ahead = np.full(height + 2, -np.inf, dtype=np.float32)
    ahead[1:-1] = 0.0
    keep = np.float32(1.0 - 1.0 / _LOOK_AHEAD)
    towards = 1 if stop > start else -1
    furthest = min(max(stop + towards * int(_LOOK_AHEAD), 0), width - 1)
    for x in range(furthest, start, -towards):
        on_ridge = ridges[:, x].copy()
        value = ahead[1:-1]
        value *= keep
        value += _step_rewards(ridge[:, x] * share, on_ridge)
        best = value.copy()
        value -= np.where(
            on_ridge, np.float32(_SLANT_COST), np.float32(_GAP_SLANT_COST)
        )
        for shift, slanted in ((-1, ahead[:-2]), (1, ahead[2:])):
            np.copyto(steps[x - towards], np.int8(shift), where=slanted > best)
            np.maximum(best, slanted, out=best)
        ahead[1:-1] = best
    return steps


def _trace_towards_line(
    steps: NDArray[np.int8],
    ridges: NDArray[np.bool_],
    line: Line,
    seed: tuple[int, int],
    to_right: bool,
) -> list[tuple[int, int]]:
    """Follow the best steps from a seed until the line is crossed or the text ends.

    Args:
        steps (numpy.ndarray of numpy.int8): From :func:`_best_steps`.
        ridges (numpy.ndarray of numpy.bool): Cells that lie on a line of text.
        line (Line): The content bound to reach.
        seed (tuple[int, int]): Column and row to start at.
        to_right (bool): Whether the bound lies to the right.

    Returns:
        list[tuple[int, int]]: The path as ``(x, y)``, one cell a column, from
            the seed's neighbour to the last cell on a ridge.
    """
    width, height = steps.shape
    (x1, y1), (x2, y2) = line
    step = 1 if to_right else -1
    x, y = seed
    cells: list[tuple[int, int]] = []
    last = seed
    while 0 <= x + step < width and abs(x - last[0]) <= _MAX_WORD_GAP:
        y = min(max(y + int(steps[x, y]), 0), height - 1)
        x += step
        bound_x = x1 if y1 == y2 else x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        if (x - bound_x) * step > 0:
            break
        if ridges[y, x]:
            last = (x, y)
        cells.append((x, y))
    return cells[: abs(last[0] - seed[0])]


def _separate_lines(traces: list[NDArray[np.int64]]) -> list[NDArray[np.int64]]:
    """Keep one of the traces that follow the same text, and none that swing.

    Two traces that meet run on as one. Seeds in one line of text give nearly
    the same trace twice. Seeds at the top and the foot of large letters, or in
    a picture, give traces that meet after running apart, and neither follows a
    line.

    Args:
        traces (list[numpy.ndarray of numpy.int64]): Cells ``(x, y)`` of each
            trace, one a column from left to right, ordered down the page.

    Returns:
        list[numpy.ndarray of numpy.int64]: The traces left.
    """
    groups: list[list[NDArray[np.int64]]] = []
    spreads: list[int] = []
    for trace in traces:
        distances = _distances(groups[-1][-1], trace) if groups else trace[:0, 1]
        if distances.size and distances.min() == 0:
            groups[-1].append(trace)
            spreads[-1] = max(spreads[-1], int(distances.max()))
        else:
            groups.append([trace])
            spreads.append(0)
    return [
        max(group, key=len)
        for group, spread in zip(groups, spreads, strict=True)
        if spread <= _MAX_SAME_LINE_DISTANCE
    ]


def _distances(
    first: NDArray[np.int64], second: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Rows between two traces in every column both of them cross."""
    left = max(first[0, 0], second[0, 0])
    right = min(first[-1, 0], second[-1, 0]) + 1
    if left >= right:
        return np.empty(0, dtype=np.int64)
    first_rows = first[left - first[0, 0] : right - first[0, 0], 1]
    second_rows = second[left - second[0, 0] : right - second[0, 0], 1]
    return np.abs(first_rows - second_rows)


def _thin_out(trace: NDArray[np.int64]) -> NDArray[np.float64]:
    """Every :data:`_TRACE_STEP_DISTANCE`-th cell of a trace, and its last one."""
    columns = np.arange(0, len(trace) - 1, _TRACE_STEP_DISTANCE)
    return trace[[*columns.tolist(), len(trace) - 1]].astype(np.float64)


def _ridge_response(
    stretched: NDArray[np.uint8],
    direction: tuple[float, float],
    dbg: DebugImages | None = None,
) -> NDArray[np.float32]:
    """Second derivative of the page along the text columns.

    It is taken from a blurred first derivative, and is high along the middle
    of a line of text.

    Args:
        stretched (numpy.ndarray of numpy.uint8): Gray page.
        direction (tuple[float, float]): Unit vector along the text columns.
        dbg (DebugImages | None): Receives the derivatives.

    Returns:
        numpy.ndarray of numpy.float32: The response, of the page's shape.
    """
    first = directional_gradient(stretched, direction)
    if dbg is not None:
        dbg.add(draw.signed_overlay(stretched, first), "first_dir_deriv")
    first = gauss_blur(first, _FIRST_DERIVATIVE_SIGMA, _FIRST_DERIVATIVE_SIGMA)
    if dbg is not None:
        dbg.add(draw.signed_overlay(stretched, first), "first_dir_deriv_blurred")
    ridge = directional_sobel(first, direction)
    if dbg is not None:
        dbg.add(draw.signed_overlay(stretched, ridge), "second_dir_deriv")
    return ridge


def _ridge_mask(
    ridge: NDArray[np.float32],
    stretched: NDArray[np.uint8],
    dbg: DebugImages | None = None,
) -> NDArray[np.bool_]:
    """Where the ridge response marks a line of text.

    Args:
        ridge (numpy.ndarray of numpy.float32): Response from :func:`_ridge_response`.
        stretched (numpy.ndarray of numpy.uint8): Gray page, for the debug images.
        dbg (DebugImages | None): Receives the steps.

    Returns:
        numpy.ndarray of numpy.bool: True on the ridges kept.
    """
    strongest = max(float(ridge.max()), 0.0)
    # Single precision, as the C++ code computes it: the threshold is compared
    # with single precision responses.
    threshold = np.float32(
        np.float32(strongest)
        * np.float32(_RIDGE_THRESHOLD_NUMERATOR)
        / np.float32(_RIDGE_THRESHOLD_DENOMINATOR)
    )
    initial = ridge > threshold
    if dbg is not None:
        dbg.add(initial, "initialBinarization")

    magnitude = np.abs(ridge)
    if dbg is not None:
        dbg.add(draw.signed_overlay(stretched, magnitude), "abs")
    blurred = gauss_blur(
        magnitude, _ABS_SECOND_DERIVATIVE_SIGMA, _ABS_SECOND_DERIVATIVE_SIGMA
    )
    if dbg is not None:
        dbg.add(draw.signed_overlay(stretched, blurred), "blurred")
    np.subtract(ridge, magnitude, out=magnitude)
    blurred += magnitude
    del magnitude
    if dbg is not None:
        dbg.add(draw.signed_overlay(stretched, blurred), "+= diff")
    post = blurred > threshold
    obstacles = blurred < -threshold
    del blurred
    if dbg is not None:
        dbg.add(post, "postBinarization")
        dbg.add(obstacles, "obstacles")

    closed = cv2.morphologyEx(
        initial.view(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((_CLOSING_BRICK, _CLOSING_BRICK), dtype=np.uint8),
    ).view(bool)
    np.logical_not(obstacles, out=obstacles)
    closed &= obstacles
    initial = _seed_fill(initial, closed, 4)
    if dbg is not None:
        dbg.add(initial, "initial_closed")
    post &= initial
    if dbg is not None:
        dbg.add(post, "post &&= initial")
    return post


def _extract_text_lines(
    stretched: NDArray[np.uint8],
    bounds: tuple[Line, Line],
    dbg: DebugImages | None = None,
) -> tuple[list[NDArray[np.float64]], int]:
    """Find ridges in the page and trace a line along each, from bound to bound.

    Args:
        stretched (numpy.ndarray of numpy.uint8): Gray page.
        bounds (tuple[Line, Line]): The left and the right content bound.
        dbg (DebugImages | None): Receives the steps.

    Returns:
        tuple[list[numpy.ndarray of numpy.float64], int]: The lines, left to
            right, and the number of traces they were picked from.
    """
    ridge = _ridge_response(stretched, _average_unit_vector(bounds), dbg)
    post = _ridge_mask(ridge, stretched, dbg)
    sedm = _squared_distance_map(post)
    mid_line = _mid_line(bounds[0], bounds[1])
    seeds = _find_mid_line_seeds(sedm, mid_line)
    if dbg is not None:
        dbg.add(
            _visualize_mid_line_seeds(stretched, post, bounds, mid_line, seeds),
            "seeds",
        )

    del sedm
    if not seeds:
        return [], 0
    seed_columns = [x for x, _ in seeds]
    leftmost = math.floor(min(x for x, _ in bounds[0]))
    rightmost = math.ceil(max(x for x, _ in bounds[1]))
    leftwards, rightwards = (
        [_trace_towards_line(steps, post, bound, seed, to_right) for seed in seeds]
        for steps, bound, to_right in (
            (_best_steps(ridge, post, max(seed_columns), leftmost), bounds[0], False),
            (_best_steps(ridge, post, min(seed_columns), rightmost), bounds[1], True),
        )
    )
    traces = [
        np.array([*left[::-1], seed, *right], dtype=np.int64)
        for left, seed, right in zip(leftwards, seeds, rightwards, strict=True)
    ]
    return [_thin_out(trace) for trace in _separate_lines(traces)], len(traces)


def _visualize_vertical_bounds(
    ink: NDArray[np.bool_], bounds: tuple[Line, Line]
) -> NDArray[np.uint8]:
    """Draw the left and right content bounds over the binarised page.

    Args:
        ink (numpy.ndarray of numpy.bool): True for ink.
        bounds (tuple[Line, Line]): The left and the right bound.

    Returns:
        numpy.ndarray of numpy.uint8: New ``(H, W, 3)`` BGR image.
    """
    canvas = draw.to_bgr(ink)
    drawn = canvas.copy()
    draw.draw_lines(drawn, bounds, draw.BLUE, 2.0)
    draw.blend(canvas, drawn, 0.7)
    return canvas


def _visualize_polylines(
    background: NDArray[np.uint8], polylines: list[NDArray[np.float64]]
) -> NDArray[np.uint8]:
    """Draw traced text lines over the page.

    Args:
        background (numpy.ndarray of numpy.uint8): Gray or BGR page.
        polylines (list[numpy.ndarray of numpy.float64]): ``(n, 2)`` points of
            each line.

    Returns:
        numpy.ndarray of numpy.uint8: New ``(H, W, 3)`` BGR image.
    """
    canvas = draw.to_bgr(background)
    draw.draw_polylines(canvas, polylines, draw.BLUE, 3.0)
    return canvas


def _visualize_mid_line_seeds(
    background: NDArray[np.uint8],
    ridges: NDArray[np.bool_],
    bounds: tuple[Line, Line],
    mid_line: Line,
    seeds: list[tuple[int, int]],
) -> NDArray[np.uint8]:
    """Draw the ridges, the bounds, the mid line and the seeds tracing starts from.

    Args:
        background (numpy.ndarray of numpy.uint8): Gray or BGR page.
        ridges (numpy.ndarray of numpy.bool): Ridge pixels, tinted red.
        bounds (tuple[Line, Line]): The left and the right content bound.
        mid_line (Line): The line between them that seeds are taken on.
        seeds (list[tuple[int, int]]): ``(x, y)`` of each seed.

    Returns:
        numpy.ndarray of numpy.uint8: New ``(H, W, 3)`` BGR image.
    """
    canvas = draw.to_bgr(background)
    draw.tint(canvas, ridges, draw.RED, 120 / 255)
    drawn = canvas.copy()
    draw.draw_lines(drawn, lines_within_image(bounds, drawn.shape), draw.BLUE, 5.0)
    draw.blend(canvas, drawn, 180 / 255)
    drawn = canvas.copy()
    draw.draw_lines(drawn, lines_within_image([mid_line], drawn.shape), draw.GREEN, 5.0)
    draw.blend(canvas, drawn, 180 / 255)
    draw.draw_knots(canvas, np.array(seeds, dtype=np.float64) + 0.5, _SEED_PURPLE, 7.0)
    return canvas


def _reaches_bounds(polyline: NDArray[np.float64], bounds: tuple[Line, Line]) -> bool:
    """Whether a line's ends lie near the bounds compared with its length."""
    front = (float(polyline[0, 0]), float(polyline[0, 1]))
    back = (float(polyline[-1, 0]), float(polyline[-1, 1]))
    gap = projection_dist(bounds[0], front) + projection_dist(bounds[1], back)
    chord = math.hypot(back[0] - front[0], back[1] - front[1])
    return gap <= _MAX_END_GAP_FRACTION * chord


def _is_inside_bounds(point: Point, left: Line, right: Line) -> bool:
    left_normal = normal_vector(left)
    if left_normal[0] < 0:
        left_normal = (-left_normal[0], -left_normal[1])
    left_dot = left_normal[0] * (point[0] - left[0][0]) + left_normal[1] * (
        point[1] - left[0][1]
    )
    if left_dot < 0:
        return False
    right_normal = normal_vector(right)
    if right_normal[0] > 0:
        right_normal = (-right_normal[0], -right_normal[1])
    right_dot = right_normal[0] * (point[0] - right[0][0]) + right_normal[1] * (
        point[1] - right[0][1]
    )
    return right_dot >= 0


def _filter_out_of_bounds_curves(
    polylines: list[NDArray[np.float64]], bounds: tuple[Line, Line]
) -> list[NDArray[np.float64]]:
    """Drop lines with both ends outside the bounds."""
    kept = []
    for polyline in polylines:
        front = (float(polyline[0, 0]), float(polyline[0, 1]))
        back = (float(polyline[-1, 0]), float(polyline[-1, 1]))
        if _is_inside_bounds(front, *bounds) or _is_inside_bounds(back, *bounds):
            kept.append(polyline)
    return kept


def _is_curvature_consistent(polyline: NDArray[np.float64]) -> bool:
    """False for a line that bends significantly both ways.

    Args:
        polyline (numpy.ndarray of numpy.float64): Line of shape ``(n, 2)``.

    Returns:
        bool: True when the line has no significant convexity together with a
            significant concavity. A line of fewer than two points is rejected.
    """
    count = len(polyline)
    if count <= 1:
        return False
    if count == 2:
        return True
    threshold = math.cos(math.radians(90.0 - _CURVATURE_ANGLE_DEG))
    threshold_sq = threshold * threshold

    segments = np.diff(polyline, axis=0)
    normals = np.column_stack([-segments[:-1, 1], segments[:-1, 0]])
    following = segments[1:]
    normal_sqlen = (normals**2).sum(axis=1)
    segment_sqlen = (following**2).sum(axis=1)
    product = normal_sqlen * segment_sqlen
    dot = (normals * following).sum(axis=1)
    cos_sq = np.where(
        product > _FLOAT_EPS,
        np.abs(dot) * dot / np.where(product > 0, product, 1.0),
        0.0,
    )
    significant = np.abs(cos_sq) >= threshold_sq
    return not (
        bool((significant & (cos_sq > 0)).any())
        and bool((significant & (cos_sq < 0)).any())
    )
