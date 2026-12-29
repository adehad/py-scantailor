"""Page background estimation for illumination normalisation.

Models the paper background as a smooth polynomial surface fitted to a small
version of the page after text and shadows have been suppressed morphologically.
"""

import math
from collections.abc import Callable, Iterator, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.core.debug_images import DebugImages
from scantailor.core.sheet_area import SheetArea, SheetCut
from scantailor.imageproc.polynomial_line import fit_polynomial_lines
from scantailor.imageproc.polynomial_surface import PolynomialSurface
from scantailor.imageproc.reconstruction import reconstruction

_WORKING_SIZE = 300
"""Longest side of the working image. Fitting at this size is cheap."""

_FIRST_SHRINK = 8
"""Whole factor a large page is averaged down by on its way to the working size.

OpenCV shrinks by a whole factor many times faster than by a fraction.
"""

_FIRST_SHRINK_MIN_SIDE = 512
"""Shortest side of a page that is shrunk by :data:`_FIRST_SHRINK` first.

OpenCV rounds the size it shrinks to, which can leave out half a block, too much of a
narrower page.
"""

_LETTER_REMNANT_OPENING = 20
"""Height of the vertical opening that removes letter remnants.

Chosen for :data:`_WORKING_SIZE`.
"""

_PICTURE_PIXEL_FRACTION = 0.01
"""Share of pixels that may differ from the shadow model before the page is assumed to
hold a picture rather than a shadow.
"""

_PICTURE_DIFFERENCE = 10
_LINE_OUTLIER_MARGIN = 30
"""A pixel this much darker than its fitted line is background; lighter pixels on the
line are rejected as outliers.
"""

_MIN_LINE_COVERAGE_DIVISOR = 4
"""Rows and columns with less than 1 / this of their pixels accepted are dropped."""

SURFACE_HOR_DEGREE = 8
SURFACE_VERT_DEGREE = 5

_LARGEST_BLOCK = 8
"""Most pixels along a side of the blocks the background is evaluated at.

It is evaluated at the centre of each square block and interpolated between them.
"""

_MIN_BLOCKS = 64
"""Least blocks along the shorter side.

The surface is so smooth that interpolating between this many leaves it within about a
level.
"""

_BAND_BLOCKS = 8
"""Rows of blocks interpolated and applied together.

The rows of blocks just above and below a band are interpolated twice, and more rows
do not fit in a core's L2 cache.
"""


def _fill_dark_holes(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Fill dark regions that do not touch the image border (8-connectivity)."""
    seed = np.full_like(image, 255)
    seed[0, :] = image[0, :]
    seed[-1, :] = image[-1, :]
    seed[:, 0] = image[:, 0]
    seed[:, -1] = image[:, -1]
    return reconstruction(seed, image, "erosion", 8)


def _fill_vertically(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Fill dark runs that are bounded by lighter pixels above and below.

    Each pixel becomes the larger of itself and the smaller of the running
    maximum above it and the largest value below it.
    """
    above = np.maximum.accumulate(image, axis=0)
    below = np.zeros_like(image)
    below[:-1] = np.maximum.accumulate(image[:0:-1], axis=0)[::-1]
    return np.maximum(image, np.minimum(above, below))


def _open_vertical(image: NDArray[np.uint8], height: int) -> NDArray[np.uint8]:
    """Grayscale opening with a 1 x height brick, treating outside pixels as black."""
    pad = height
    padded = np.pad(image, ((pad, pad), (0, 0)), constant_values=0)
    kernel = np.ones((height, 1), np.uint8)
    opened = cv2.morphologyEx(padded, cv2.MORPH_OPEN, kernel)
    return np.asarray(opened[pad:-pad], dtype=np.uint8)


def _suppress_text_and_shadow(
    small: NDArray[np.uint8], dbg: DebugImages | None = None
) -> NDArray[np.uint8]:
    """Remove text from a downscaled page, by the strategy that suits it.

    Hole filling followed by a vertical opening copes with shadows that touch a
    side edge. Vertical filling copes with pictures lying partly in a spine
    shadow. Hole filling is used unless a smooth shadow does not explain how
    the results differ.

    Args:
        small (NDArray[np.uint8]): Downscaled grayscale page.
        dbg (DebugImages | None): Receives both candidates, their difference,
            its smooth fit, the residual and the chosen candidate.

    Returns:
        NDArray[np.uint8]: Page with dark text suppressed.
    """
    method1 = _open_vertical(_fill_dark_holes(small), _LETTER_REMNANT_OPENING)
    method2 = _fill_vertically(small)

    # uint8 wrap-around is intended: it keeps the residual large wherever the
    # methods disagree in sign, which pushes the decision towards method2.
    diff = method2 - method1
    approximated = PolynomialSurface.fit(diff, 3, 3).render(diff.shape)
    residual = cv2.absdiff(diff, approximated)
    if dbg is not None:
        dbg.add(method1, "preproc_method1")
        dbg.add(method2, "preproc_method2")
        dbg.add(diff, "raw_diff")
        dbg.add(approximated, "approx_diff")
        dbg.add(residual, "raw_vs_approx_diff")

    unexplained = np.count_nonzero(residual > _PICTURE_DIFFERENCE)
    if unexplained < _PICTURE_PIXEL_FRACTION * residual.size:
        if dbg is not None:
            dbg.add(method1, "use_method1")
        return method1
    if dbg is not None:
        dbg.add(method2, "use_method2")
    return method2


def _without_light_surroundings(
    small: NDArray[np.uint8],
    inside: NDArray[np.uint8],
    goes_on: tuple[bool, bool, bool, bool],
) -> NDArray[np.uint8]:
    """Darken what lies outside the page to the nearest level on the page.

    Text is told from paper as a dark region with lighter pixels all around it,
    so a gray page with white on every side would count as text. Darker
    surroundings stay, since a shadow may run into the page from them.

    Args:
        small (NDArray[np.uint8]): Downscaled grayscale page. Not modified.
        inside (NDArray[np.uint8]): 1 on the page, 0 around it.
        goes_on (tuple[bool, bool, bool, bool]): Whether the sheet goes on beyond
            the top, bottom, left and right edge of ``small``.
    """
    # Shrinking blends the outermost pixel of the page with its surroundings, and
    # rounding can put the outline one pixel too far out.
    trim = 2
    framed = np.pad(inside, trim, constant_values=1)
    sides = np.s_[:trim, :], np.s_[-trim:, :], np.s_[:, :trim], np.s_[:, -trim:]
    for side, beyond in zip(sides, goes_on, strict=True):
        if beyond:
            framed[side] = 0
    trimmed = cv2.erode(framed, np.ones((2 * trim + 1, 2 * trim + 1), np.uint8))
    page = np.ascontiguousarray(trimmed[trim:-trim, trim:-trim])
    if page.all() or not page.any():
        return small
    _, labels = cv2.distanceTransformWithLabels(
        1 - page, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    on_page = page == 1
    level_of_label = np.zeros(int(labels.max()) + 1, dtype=np.uint8)
    level_of_label[labels[on_page]] = small[on_page]
    return np.where(on_page, small, np.minimum(small, level_of_label[labels]))


def _mask_outliers(
    background: NDArray[np.uint8],
    mask: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Reject pixels that sit well below a smooth fit of their column or row."""
    column_fit = fit_polynomial_lines(background, 2, axis=0).astype(np.int16)
    row_fit = fit_polynomial_lines(background, 4, axis=1).astype(np.int16)
    darker = background.astype(np.int16) + _LINE_OUTLIER_MARGIN
    return mask & ~(darker < column_fit) & ~(darker < row_fit)


def _drop_sparse_lines(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Clear rows then columns that are mostly rejected."""
    height, width = mask.shape
    result = mask.copy()
    result[result.sum(axis=1) < width // _MIN_LINE_COVERAGE_DIVISOR, :] = False
    result[:, result.sum(axis=0) < height // _MIN_LINE_COVERAGE_DIVISOR] = False
    return result


def working_size(shape: tuple[int, int]) -> tuple[int, int]:
    """Return the (width, height) at which the background of a page is estimated.

    Args:
        shape (tuple[int, int]): (height, width) of the page.
    """
    height, width = shape
    # Small pages are enlarged too: the vertical opening height is tuned for a
    # longer side of exactly _WORKING_SIZE.
    factor = _WORKING_SIZE / max(height, width)
    return max(1, round(width * factor)), max(1, round(height * factor))


def _resized(gray: NDArray[np.uint8], size: tuple[int, int]) -> NDArray[np.uint8]:
    """Resize a page, in two steps if it is large and shrinks a lot.

    Args:
        gray (NDArray[np.uint8]): The page. Not modified.
        size (tuple[int, int]): (width, height) to give it.
    """
    height, width = gray.shape
    interpolation = (
        cv2.INTER_AREA if max(size) < max(height, width) else cv2.INTER_LINEAR
    )
    shrink = 1
    if (
        max(size) * _FIRST_SHRINK < max(height, width)
        and min(height, width) >= _FIRST_SHRINK_MIN_SIDE
    ):
        shrink = _FIRST_SHRINK
        gray = np.asarray(
            cv2.resize(
                gray, None, fx=1 / shrink, fy=1 / shrink, interpolation=interpolation
            ),
            dtype=np.uint8,
        )
    # Both steps are given scales, not sizes. A page is rarely a whole number of
    # blocks, and fitting the blocks to ``size`` would stretch it.
    resized = cv2.resize(
        gray,
        None,
        fx=size[0] * shrink / width,
        fy=size[1] * shrink / height,
        interpolation=interpolation,
    )
    return np.asarray(resized[: size[1], : size[0]], dtype=np.uint8)


def estimate_background(
    gray: NDArray[np.uint8],
    area_to_consider: Sequence[tuple[float, float]] | None = None,
    dbg: DebugImages | None = None,
    goes_on: tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> tuple[PolynomialSurface, NDArray[np.uint8]]:
    """Estimate the paper background of a page as a polynomial surface.

    The page is scaled to :data:`_WORKING_SIZE` on its longer side, text and
    shadows are suppressed morphologically, outlying pixels are rejected, and a
    degree (8, 5) surface is fitted by least squares to what remains.

    Args:
        gray (NDArray[np.uint8]): 2-D grayscale page, dark ink on light paper.
            Not modified.
        area_to_consider (Sequence[tuple[float, float]] | None): Polygon of (x, y)
            vertices in ``gray`` pixel coordinates. Pixels outside it do not take
            part in the fit. None, or a polygon that covers no pixel of the
            image, uses the whole image.
        dbg (DebugImages | None): Receives the downscaled page, the text
            suppression steps and the mask of pixels the fit uses after each
            refinement; True, drawn black, takes part.
        goes_on (tuple[bool, bool, bool, bool]): Whether ``gray`` was cut from a
            sheet that goes on beyond its top, bottom, left and right edge.

    Returns:
        tuple[PolynomialSurface, NDArray[np.uint8]]: The surface, whose
        ``render(gray.shape)`` gives a uint8 image of the size of the input, and
        the downscaled page without its text that it was fitted to.

    Raises:
        ValueError: If ``gray`` is not a non-empty 2-D array.
    """
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError("gray must be a non-empty 2-D array")

    height, width = gray.shape
    small_size = working_size((height, width))
    small = _resized(gray, small_size)
    if dbg is not None:
        dbg.add(small, "downscaled")
    page = np.ones(small.shape, dtype=bool)
    if area_to_consider is not None and len(area_to_consider) > 0:
        scale = np.array([small_size[0] / width, small_size[1] / height])
        polygon = np.round(
            np.asarray(area_to_consider, dtype=np.float64) * scale
        ).astype(np.int32)
        inside = np.zeros(small.shape, dtype=np.uint8)
        cv2.fillPoly(inside, [polygon], 1)
        if inside.any():
            page = inside.astype(bool)
            small = _without_light_surroundings(small, inside, goes_on)
    background = _suppress_text_and_shadow(small, dbg)
    if dbg is not None:
        dbg.add(page, "areaToConsider")

    mask = _mask_outliers(background, page)
    if dbg is not None:
        dbg.add(mask, "mask")
    mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if dbg is not None:
        dbg.add(mask, "eroded")
    mask = _drop_sparse_lines(mask)
    if dbg is not None:
        dbg.add(mask, "lines_extended")
    surface = PolynomialSurface.fit(
        background, SURFACE_HOR_DEGREE, SURFACE_VERT_DEGREE, mask
    )
    return surface, background


_SCALE_ROUNDING_HALVES_UP = 255 * (1 + 1e-6)
"""Scale that makes ``cv2.divide`` round an exact half up.

``cv2.divide`` rounds exact halves to even; the normalised level rounds them up. Scaling
by a little over 255 lifts every exact half just above it. Any other quotient gray * 255
/ background is at least 1 / (2 * 255) away from a half, far more than the at most 255 *
1e-6 this adds, so no other result changes.
"""


def _divide_by_background(
    gray: NDArray[np.uint8],
    background: NDArray[np.uint8],
    out: NDArray[np.uint8],
) -> None:
    """Write the normalised level of every pixel into ``out``.

    The level is ``(gray * 255 + background // 2) // background``, and 255
    where ``gray`` is not below ``background``. All three arrays have one shape
    and rows OpenCV can address.
    """
    cv2.divide(gray, background, out, scale=_SCALE_ROUNDING_HALVES_UP)
    # cv2.divide gives 0 where the background is 0, and every level is at or above that.
    cv2.max(out, cv2.compare(gray, background, cv2.CMP_GE), dst=out)


def raise_above_background(
    gray: NDArray[np.uint8],
    background: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Scale each pixel so that the background becomes white.

    Computes ``round(gray * 255 / background)``; pixels within one level of the
    background, or above it, become 255.

    Args:
        gray (NDArray[np.uint8]): Image to normalise. Not modified.
        background (NDArray[np.uint8]): Background estimate of the same shape.

    Returns:
        NDArray[np.uint8]: Normalised image.
    """
    out = np.empty(gray.shape, dtype=np.uint8)
    _divide_by_background(
        np.ascontiguousarray(gray), np.ascontiguousarray(background), out
    )
    return out


type _Levels = Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]
"""Gives the background where some rows and columns of a page cross."""


def _shares_of_pixels(
    at: NDArray[np.float64], length: int, pixels: int
) -> NDArray[np.float64]:
    """Weigh the pixels of a downscaled line for linear interpolation.

    Args:
        at (NDArray[np.float64]): Places on the line at full size. One beyond
            the centre of the first or last pixel takes that pixel.
        length (int): Length of the line at full size.
        pixels (int): Length of the downscaled line.

    Returns:
        NDArray[np.float64]: A row for every place, with a weight for each pixel.
    """
    centres = np.clip((at + 0.5) * pixels / length - 0.5, 0, pixels - 1)
    return np.maximum(1 - np.abs(centres[:, None] - np.arange(pixels)), 0)


def _levels_of_page(
    gray: NDArray[np.uint8],
    outline: Sequence[tuple[float, float]] | None,
    dbg: DebugImages | None = None,
) -> tuple[_Levels, _Levels]:
    """Estimate the background of a page from the rectangle around its outline.

    What lies beyond the rectangle is left out, so that a page gets the same
    estimate whatever the size of the image around it.

    Args:
        gray (NDArray[np.uint8]): 2-D grayscale image that holds the page.
        outline (Sequence[tuple[float, float]] | None): The page's polygon; None,
            or one that lies off the image, for the whole image.
        dbg (DebugImages | None): Receives the images of the estimation.

    Returns:
        tuple[_Levels, _Levels]: The fitted surface, and the paper seen once the
            text is removed. Beyond the rectangle both go on as at its edge.
    """
    height, width = gray.shape
    area = SheetArea(gray.shape, slice(0, height), slice(0, width))
    if outline is not None and len(outline) > 0:
        around = SheetArea.around(outline, 0, gray.shape)
        if 0 not in around.shape:
            area, outline = around, around.localized(outline)
    rows_used, columns_used = area.rows, area.columns
    goes_on = (
        rows_used.start > 0,
        rows_used.stop < height,
        columns_used.start > 0,
        columns_used.stop < width,
    )
    surface, seen = estimate_background(
        gray[rows_used, columns_used], outline, dbg, goes_on
    )
    left, top = area.origin

    def fitted(
        rows: NDArray[np.float64], columns: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # A polynomial runs away beyond the pixels it was fitted to.
        return surface.levels_at(
            area.shape,
            np.clip(rows - top, 0, area.shape[0] - 1),
            np.clip(columns - left, 0, area.shape[1] - 1),
        )

    def seen_there(
        rows: NDArray[np.float64], columns: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        down, across = (
            _shares_of_pixels(at, length, pixels)
            for at, length, pixels in zip(
                (rows - top, columns - left), area.shape, seen.shape, strict=True
            )
        )
        return down @ seen @ across.T

    return fitted, seen_there


def _background_levels(
    gray: NDArray[np.uint8],
    area_to_consider: Sequence[tuple[float, float]] | None,
    dbg: DebugImages | None,
    cut: SheetCut | None,
) -> _Levels:
    """Estimate the background as :func:`normalize_illumination_gray` describes."""
    fitted, seen_there = _levels_of_page(gray, area_to_consider, dbg)
    if cut is None:
        return fitted

    left, top = cut.area.origin
    down, across = (
        small / full
        for small, full in zip(cut.small_sheet.shape, cut.area.sheet, strict=True)
    )
    if area_to_consider is not None:
        on_sheet = np.asarray(area_to_consider, dtype=np.float64) + cut.area.origin
        area_to_consider = [(x, y) for x, y in on_sheet * (across, down)]
    of_sheet, _ = _levels_of_page(cut.small_sheet, area_to_consider)

    def of_page_and_sheet(
        rows: NDArray[np.float64], columns: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        sheets = of_sheet(
            (rows + top + 0.5) * down - 0.5, (columns + left + 0.5) * across - 0.5
        )
        return np.minimum(
            fitted(rows, columns), np.maximum(sheets, seen_there(rows, columns))
        )

    return of_page_and_sheet


def _background_bands(
    levels_at: _Levels, shape: tuple[int, int]
) -> Iterator[tuple[slice, NDArray[np.uint8]]]:
    """Render a background a band at a time, interpolating between block centres.

    Args:
        levels_at (_Levels): The background.
        shape (tuple[int, int]): (height, width) of the page.

    Yields:
        tuple[slice, NDArray[np.uint8]]: Rows of the page and their background,
            which the next band overwrites.
    """
    height, width = shape
    block = min(_LARGEST_BLOCK, max(1, min(shape) // _MIN_BLOCKS))
    # One block more on every side, for the half blocks along the page's edges.
    rows, columns = (
        (np.arange(-1.0, math.ceil(size / block) + 1) + 0.5) * block - 0.5
        for size in shape
    )
    centres = levels_at(rows, columns).astype(np.float32)
    has_negatives = bool(centres.min() < 0)
    # Every band is written over the one before, so the system has to find and
    # clear memory for one band only.
    tallest = (_BAND_BLOCKS + 2) * block
    levels = np.empty((tallest, len(columns) * block), dtype=np.float32)
    background = np.empty((_BAND_BLOCKS * block, width), dtype=np.uint8)
    for first in range(0, len(rows) - 2, _BAND_BLOCKS):
        around = centres[first : first + _BAND_BLOCKS + 2]
        rendered = levels[: around.shape[0] * block]
        cv2.resize(
            around, rendered.shape[::-1], dst=rendered, interpolation=cv2.INTER_LINEAR
        )
        top = first * block
        stop = min(height, top + (around.shape[0] - 2) * block)
        inside = rendered[block : block + stop - top, block : block + width]
        if has_negatives:
            # convertScaleAbs would turn a level below 0 into a positive one.
            np.maximum(inside, 0.0, out=inside)
        band = background[: stop - top]
        cv2.convertScaleAbs(inside, dst=band)
        yield slice(top, stop), band


def normalize_illumination_gray(
    gray: NDArray[np.uint8],
    area_to_consider: Sequence[tuple[float, float]] | None = None,
    dbg: DebugImages | None = None,
    cut: SheetCut | None = None,
) -> NDArray[np.uint8]:
    """Flatten uneven lighting in a grayscale page.

    When the page was cut from a sheet, the background is estimated from the
    page and from its place on the whole sheet, and the darker one counts at
    each place. The page's own follows stains and gradients more closely. The
    sheet's knows what lies around the page, which keeps a shadow along the
    page's edge from printing as a wider black bar. It is a smooth surface that
    a scanner's dark border bends far into the page, so it never counts for
    less than the paper seen at a place once the text is removed.

    Args:
        gray (NDArray[np.uint8]): 2-D grayscale page. Not modified.
        area_to_consider (Sequence[tuple[float, float]] | None): Polygon limiting
            where the background is sampled; see :func:`estimate_background`.
        dbg (DebugImages | None): Receives the page, the estimation's images,
            the background it is divided by and the normalised page.
        cut (SheetCut | None): The sheet ``gray`` was cut from; None when
            ``gray`` is a whole sheet.

    Returns:
        NDArray[np.uint8]: New array of the same shape in which the estimated
        paper colour is mapped to 255.
    """
    if dbg is not None:
        dbg.add(gray, "toBeNormalized")
    levels_at = _background_levels(gray, area_to_consider, dbg, cut)
    if dbg is not None:
        dbg.add(
            np.vstack(
                [band.copy() for _, band in _background_bands(levels_at, gray.shape)]
            ),
            "background",
        )
    gray = np.ascontiguousarray(gray)
    out = np.empty(gray.shape, dtype=np.uint8)
    for rows, background in _background_bands(levels_at, gray.shape):
        _divide_by_background(gray[rows], background, out[rows])
    if dbg is not None:
        dbg.add(out, "normalized_illumination")
    return out
