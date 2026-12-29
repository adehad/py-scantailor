"""Binarization algorithms for converting grayscale images to binary.

All functions take grayscale images as numpy arrays and return binary images.
Binary images use 0 for black (ink, the foreground) and 255 for white (the
background).

The local methods take ``delta``, the threshold adjustment of the output
filter; a positive value turns more pixels black. How it enters the threshold
differs per method and follows ScanTailor Advanced 1.2.1: Sauvola, Wolf and Fox
add ``delta / 128`` to the local contrast term, Window shifts the local mean,
Grad shifts the local mean the gradient weights are taken against, and Bradley
adds it to the threshold. A pixel is black when its gray level is strictly below
the threshold.

Window sums are taken over the part of the window inside the image, and a
mean is ``sum * (1 / area)`` like the C++ integral image code, so thresholds
agree with it to the last bit.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

from .background_color import otsu_threshold
from .filters import gray_histogram
from .row_bands import RowBand, map_row_strips, row_bands
from .window_sums import WindowSize, covering_window, window_extent, window_sum

_GRAY_LEVELS = 256
_SAUVOLA_RANGE = 128.0
"""Divisor of the local deviation in Sauvola's formula."""

_WINDOW_COEF_SCALE = 3.0
"""Scale of the Window method's coefficient, which is stated on the Wolf scale."""

_GRAD_ROUNDING = 0.5
"""Added to the local mean before it is cut to a gray level."""

_GRAD_FLAT_PAGE_LEVEL = 127.5
"""Page-wide level of Grad when no pixel differs from its local mean."""

_STRIP_BYTES_PER_PIXEL = 64
"""Most float64 temporaries a strip of threshold maths holds per pixel."""

_STATISTICS_BYTES_PER_PIXEL = 20
"""What a band of window statistics holds per pixel.

It is the float32 gray and the float64 sums of the values and their squares.
"""

_STATISTICS_BAND_BYTES = 4 << 20
"""Bytes that one band of window statistics may hold."""

_STATISTICS_HALOS_PER_BAND = 16
"""Least height of a band, in half windows.

A band reads half a window beyond each side. At this height the rows read twice stay
about an eighth of the work.
"""

_FEWEST_STATISTICS_BANDS = 3
"""Fewest bands that window statistics are worked out in.

With fewer, a band's sums and the page's rounded statistics together take more than the
sums of the whole page.
"""


def peak_threshold(image: NDArray[np.uint8]) -> int:
    """Find a threshold value using peak detection in the histogram.

    This algorithm finds the dominant peaks from both ends of the histogram,
    then sets the threshold at 75% between the left and right peaks.
    Good for documents where foreground and background are clearly separated.

    Args:
        image: Grayscale input image.

    Returns:
        Threshold value (0-255).
    """
    # Compute histogram
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).flatten().astype(int)

    # Find right peak (starting from bright end)
    ri = 255
    right_peak = hist[ri]
    for i in range(254, -1, -1):
        if hist[i] <= right_peak:
            if float(hist[i]) < float(right_peak) * 0.66:
                break
            continue
        if hist[i] > right_peak:
            right_peak = hist[i]
            ri = i

    # Find left peak (starting from dark end)
    li = 0
    left_peak = hist[li]
    for i in range(1, 256):
        if hist[i] <= left_peak:
            if float(hist[i]) < float(left_peak) * 0.66:
                break
            continue
        if hist[i] > left_peak:
            left_peak = hist[i]
            li = i

    # Set threshold at 75% between peaks
    threshold = int(li + (ri - li) * 0.75)
    return threshold


def binarize_peak(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Binarize an image using peak threshold detection.

    Args:
        image: Grayscale input image.

    Returns:
        Binary image (0 or 255).
    """
    threshold = peak_threshold(image)
    _, binary = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
    return np.asarray(binary, dtype=np.uint8)


def mokji_threshold(
    image: NDArray[np.uint8],
    max_edge_width: int = 3,
    min_edge_magnitude: int = 20,
) -> int:
    """Global threshold from edge pixels, after Mokji and Abu-Bakar.

    Every pixel is paired with the darkest pixel within ``max_edge_width`` of
    it. Pairs whose difference reaches ``min_edge_magnitude`` are edges; the
    threshold is the mean of their midpoints. A margin of ``max_edge_width``
    pixels is skipped so that every window lies inside the image.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        max_edge_width (int): Widest edge to consider, in pixels; at least 1.
        min_edge_magnitude (int): Smallest gray-level step that counts as an
            edge; at least 1.

    Returns:
        int: Threshold; 128 when the image has no edges.

    Raises:
        ValueError: If ``max_edge_width`` or ``min_edge_magnitude`` is below 1.
    """
    if max_edge_width < 1:
        raise ValueError("max_edge_width must be >= 1")
    if min_edge_magnitude < 1:
        raise ValueError("min_edge_magnitude must be >= 1")

    window = 2 * max_edge_width + 1
    darkest = cv2.erode(image, np.ones((window, window), dtype=np.uint8))
    inner = (slice(max_edge_width, -max_edge_width),) * 2
    pairs = darkest[inner].astype(np.int64) * _GRAY_LEVELS + image[inner]
    counts = np.bincount(pairs.ravel(), minlength=_GRAY_LEVELS**2).reshape(
        _GRAY_LEVELS, _GRAY_LEVELS
    )

    dark_level, pixel_level = np.indices(counts.shape)
    is_edge = pixel_level - dark_level >= min_edge_magnitude
    edge_counts = np.where(is_edge, counts, 0)
    edge_total = int(edge_counts.sum())
    if edge_total == 0:
        return 128
    midpoint_sum = int(((dark_level + pixel_level) * edge_counts).sum())
    return int(0.5 * midpoint_sum / edge_total + 0.5)


def binarize_mokji(
    image: NDArray[np.uint8],
    max_edge_width: int = 3,
    min_edge_magnitude: int = 20,
) -> NDArray[np.uint8]:
    """Binarize an image with Mokji's edge-based global threshold.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        max_edge_width (int): See :func:`mokji_threshold`.
        min_edge_magnitude (int): See :func:`mokji_threshold`.

    Returns:
        NDArray[np.uint8]: New array, 0 for pixels below the threshold and 255
            elsewhere.
    """
    threshold = mokji_threshold(image, max_edge_width, min_edge_magnitude)
    return np.where(image < threshold, np.uint8(0), np.uint8(255))


def binarize_otsu(
    image: NDArray[np.uint8],
    adjustment: int = 0,
    bounds: tuple[int, int] = (0, _GRAY_LEVELS),
    around: int = 0,
    outside: NDArray[np.bool_] | None = None,
) -> NDArray[np.uint8]:
    """Binarize an image with Otsu's global threshold.

    The threshold minimises the intra-class variance of the histogram. It is
    shifted by ``adjustment`` and then clamped to ``bounds``; the clamp keeps a
    page whose content is all masked out from turning entirely black or white.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        adjustment (int): Added to the Otsu threshold; positive means more ink.
        bounds (tuple[int, int]): Lowest and highest threshold allowed after
            the adjustment. A pixel is black when it is below the threshold.
        around (int): Pixels of blank paper to count along with the image, for
            an image cut from a larger page.
        outside (NDArray[np.bool_] | None): True for pixels that count as blank
            paper whatever their level, such as a scanner bed beside the page.

    Returns:
        NDArray[np.uint8]: New array of the same shape, 0 for ink and 255 for
            background.
    """
    threshold = _adjusted_otsu_threshold(image, adjustment, bounds, around, outside)
    return _ink_below_level(image, threshold)


def _ink_below_level(image: NDArray[np.uint8], level: int) -> NDArray[np.uint8]:
    """Return 0 where ``image`` is below the gray ``level`` and 255 elsewhere."""
    if level <= 0:
        return np.full(image.shape, 255, dtype=np.uint8)
    # OpenCV's binary threshold is strict, so "below level" is "not above level - 1".
    _, ink = cv2.threshold(
        np.ascontiguousarray(image),
        min(level, _GRAY_LEVELS) - 1,
        255,
        cv2.THRESH_BINARY,
    )
    return np.asarray(ink, dtype=np.uint8)


def _adjusted_otsu_threshold(
    image: NDArray[np.uint8],
    adjustment: int,
    bounds: tuple[int, int],
    around: int = 0,
    outside: NDArray[np.bool_] | None = None,
) -> int:
    """Otsu threshold of ``image`` plus ``adjustment``, clamped to ``bounds``."""
    histogram = gray_histogram(image, outside)
    if blank := around + image.size - int(histogram.sum()):
        histogram[_paper_level(histogram)] += blank
    low, high = bounds
    return int(np.clip(otsu_threshold(histogram) + adjustment, low, high))


def _paper_level(histogram: NDArray[np.int64]) -> int:
    """Return the gray of the blank paper in an image with this histogram.

    It is the most common level on the light side of Otsu's threshold. A picture
    or a black block can hold the most common level of all.
    """
    lightest_ink = otsu_threshold(histogram)
    return lightest_ink + int(np.argmax(histogram[lightest_ink:]))


def binarize_sauvola(
    image: NDArray[np.uint8],
    window_size: WindowSize = 25,
    k: float = 0.2,
    delta: float = 0.0,
) -> NDArray[np.uint8]:
    """Binarize an image using Sauvola's adaptive thresholding.

    The local threshold is ``mean * (1 - k * (1 - (deviation / 128 + delta / 128)))``
    over a local window. Good for uneven illumination.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int | tuple[int, int]): Side of a square local window, or
            its ``(width, height)``, clipped at the image border. An even size
            reaches one pixel further before the centre than after.
        k (float): Sensitivity, typically 0.1 to 0.5.
        delta (float): Threshold adjustment; positive means more ink.

    Returns:
        NDArray[np.uint8]: New array, 0 for ink and 255 for background.
    """
    if image.size == 0:
        return image.copy()
    mean, deviation = _window_statistics(image, window_size)
    ink = np.empty(image.shape, dtype=np.uint8)

    def threshold(strip: RowBand) -> None:
        contrast = deviation[strip.rows] / _SAUVOLA_RANGE + delta / _SAUVOLA_RANGE
        ink[strip.rows] = _ink_below(
            image[strip.rows], mean[strip.rows] * (1.0 - k * (1.0 - contrast))
        )

    map_row_strips(image.shape, _STRIP_BYTES_PER_PIXEL, threshold)
    return ink


def binarize_wolf(
    image: NDArray[np.uint8],
    window_size: WindowSize = 25,
    k: float = 0.5,
    delta: float = 0.0,
    lower_bound: int = 1,
    upper_bound: int = 254,
) -> NDArray[np.uint8]:
    """Binarize an image using Wolf's adaptive thresholding.

    The local threshold is ``min + (mean - min) * (1 - k * a)`` where ``min`` is
    the darkest level of the whole image and
    ``a = 1 - (deviation / max_deviation + delta / 128)``. The local mean and
    deviation are held in single precision, as C++ stores them. Pixels darker
    than ``lower_bound`` are always ink and pixels brighter than ``upper_bound``
    are always background.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int | tuple[int, int]): Side of a square local window, or
            its ``(width, height)``, clipped at the image border. An even size
            reaches one pixel further before the centre than after.
        k (float): Sensitivity, typically 0.3 to 0.5.
        delta (float): Threshold adjustment; positive means more ink.
        lower_bound (int): Gray levels below this are ink whatever the threshold.
        upper_bound (int): Gray levels above this are background.

    Returns:
        NDArray[np.uint8]: New array, 0 for ink and 255 for background.
    """
    if image.size == 0:
        return image.copy()
    mean, deviation, max_deviation = _window_statistics_in_single_precision(
        image, window_size
    )
    if max_deviation <= 0.0:
        max_deviation = 1.0
    darkest = float(image.min())
    ink = np.empty(image.shape, dtype=np.uint8)

    def threshold(strip: RowBand) -> None:
        base = mean[strip.rows].astype(np.float64) - darkest
        contrast = (
            deviation[strip.rows].astype(np.float64) / max_deviation
            + delta / _SAUVOLA_RANGE
        )
        level = base * (1.0 - k * (1.0 - contrast)) + darkest
        ink[strip.rows] = _ink_within_bounds(
            image[strip.rows], level, lower_bound, upper_bound
        )

    map_row_strips(image.shape, _STRIP_BYTES_PER_PIXEL, threshold)
    return ink


def binarize_edge_div(
    image: NDArray[np.uint8],
    window_size: int = 25,
    kep: float = 0.5,
    kbd: float = 0.5,
    delta: float = 0.0,
    around: int = 0,
    outside: NDArray[np.bool_] | None = None,
) -> NDArray[np.uint8]:
    """Binarize an image using edge division preprocessing with Otsu.

    This method enhances edges by dividing each pixel by its local mean,
    then applies Otsu thresholding. The result is a combination of:
    - EdgePlus: Enhances pixels that differ from local mean
    - BlurDiv: Normalizes by the local mean to handle uneven illumination

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int): Side of the local window, clipped at the image
            border. An even size reaches one pixel further before the centre
            than after.
        kep (float): Edge enhancement weight (0-1). Higher = more edge enhancement.
        kbd (float): Blur division weight (0-1). Higher = more illumination
            normalization.
        delta (float): Added to the Otsu threshold of the normalised image
            without clamping; positive means more ink. The sum is truncated
            to an integer.
        around (int): Pixels of blank paper to count along with the image, for
            an image cut from a larger page.
        outside (NDArray[np.bool_] | None): As for :func:`binarize_otsu`.

    Returns:
        NDArray[np.uint8]: New array, 0 for ink and 255 for background.
    """
    if image.size == 0:
        return image.copy()
    normalised = _edge_normalised(image, window_size, kep, kbd)
    histogram = gray_histogram(normalised, outside)
    if blank := around + image.size - int(histogram.sum()):
        paper = _paper_level(gray_histogram(image, outside))
        flat = np.full((1, 1), paper, dtype=np.uint8)
        histogram[_edge_normalised(flat, window_size, kep, kbd)[0, 0]] += blank
    threshold = int(np.clip(int(otsu_threshold(histogram) + delta), 0, _GRAY_LEVELS))
    return _ink_below_level(normalised, threshold)


def _edge_normalised(
    image: NDArray[np.uint8], window_size: int, kep: float, kbd: float
) -> NDArray[np.uint8]:
    """Return ``image`` with its edges enhanced and its illumination evened out.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int): Side of the local window.
        kep (float): Edge enhancement weight; see :func:`binarize_edge_div`.
        kbd (float): Blur division weight; see :func:`binarize_edge_div`.

    Returns:
        NDArray[np.uint8]: New gray image of the same shape.
    """
    mean = _window_mean(image, window_size)
    normalised = np.empty(image.shape, dtype=np.uint8)

    def normalise(strip: RowBand) -> None:
        img_float = image[strip.rows].astype(np.float64)
        local_mean = mean[strip.rows]
        result = img_float

        if kep > 0.0:
            # EdgePlus transformation
            # edge = I / blur (shift = -0.5), mean value = 0.5
            edge = (result + 1) / (local_mean + 1) - 0.5
            # edgeplus = I * edge, mean value = 0.5 * mean(I)
            edgeplus = img_float * edge
            # Blend: k * edgeplus + (1 - k) * I
            result = kep * edgeplus + (1.0 - kep) * img_float

        if kbd > 0.0:
            # BlurDiv transformation
            # edgeinv = blur / I (shift = -0.5)
            edgeinv = (local_mean + 1) / (result + 1) - 0.5
            # edgenorm = edge * k + 1 * (1 - k)
            edgenorm = kbd * edgeinv + (1.0 - kbd)
            # Normalize: I / edgenorm
            result = np.where(edgenorm > 0, img_float / edgenorm, img_float)

        # npd: ok the edge division needs float
        normalised[strip.rows] = np.clip(result, 0, 255).astype(np.uint8)

    map_row_strips(image.shape, _STRIP_BYTES_PER_PIXEL, normalise)
    return normalised


def binarize_bradley(
    image: NDArray[np.uint8],
    window_size: int = 25,
    k: float = 0.15,
    delta: float = 0.0,
) -> NDArray[np.uint8]:
    """Binarize an image using Bradley's adaptive thresholding.

    The local threshold is ``mean * (1 - k)`` over a square window, plus
    ``delta``; for ``k >= 1`` it is ``delta`` alone. Simple and fast, works
    well for clean documents.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int): Side of the local window, clipped at the image
            border. An even size reaches one pixel further before the centre
            than after.
        k (float): Sensitivity (0-1). Higher values make it easier for pixels to
            be classified as ink. Typically 0.1-0.2.
        delta (float): Threshold adjustment; positive means more ink.

    Returns:
        NDArray[np.uint8]: New array, 0 for ink and 255 for background.
    """
    if image.size == 0:
        return image.copy()
    threshold = _window_mean(image, window_size)
    if k < 1.0:
        threshold *= 1.0 - k
    else:
        threshold.fill(0.0)
    threshold += delta
    return _ink_below(image, threshold)


def binarize_fox(
    image: NDArray[np.uint8],
    window_size: int = 25,
    k: float = 0.3,
    delta: float = 0.0,
    lower_bound: int = 1,
    upper_bound: int = 254,
) -> NDArray[np.uint8]:
    """Binarize an image with Fox's local threshold, Wolf with Singh's contrast.

    A Wolf variant that measures local contrast as ``d / (256 - d)`` with
    ``d = pixel - mean`` (Singh et al., 2012) instead of the window deviation.
    With ``m`` the darkest level of the image and ``c`` that contrast divided by
    its largest value over the page, the threshold is
    ``m + (mean - m) * (1 - k / 2 * (1 - (c + delta / 128)))``. Pixels darker
    than ``lower_bound`` are always ink and pixels brighter than ``upper_bound``
    are always background.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int): Side of the local window, clipped at the image
            border. An even size reaches one pixel further before the centre
            than after.
        k (float): Sensitivity, typically 0.3.
        delta (float): Threshold adjustment; positive means more ink.
        lower_bound (int): Gray levels below this are ink whatever the threshold.
        upper_bound (int): Gray levels above this are background.

    Returns:
        NDArray[np.uint8]: New array, 0 for ink and 255 for background.

    Raises:
        ValueError: If ``window_size`` is below 1.
    """
    _require_window(window_size)
    if image.size == 0:
        return image.copy()
    mean = _window_mean(image, window_size)
    deviation = np.empty(image.shape, dtype=np.float64)

    def measure(strip: RowBand) -> float:
        difference = image[strip.rows] - mean[strip.rows]
        deviation[strip.rows] = difference / (_GRAY_LEVELS - difference)
        return float(deviation[strip.rows].max())

    max_deviation = max(
        *map_row_strips(image.shape, _STRIP_BYTES_PER_PIXEL, measure), 0.0
    )
    if max_deviation <= 0.0:
        max_deviation = 1.0
    darkest = float(image.min())
    ink = np.empty(image.shape, dtype=np.uint8)

    def threshold(strip: RowBand) -> None:
        base = mean[strip.rows] - darkest
        contrast = deviation[strip.rows] / max_deviation
        level = base * (1.0 - k * 0.5 * (1.0 - (contrast + delta / _SAUVOLA_RANGE)))
        ink[strip.rows] = _ink_within_bounds(
            image[strip.rows], level + darkest, lower_bound, upper_bound
        )

    map_row_strips(image.shape, _STRIP_BYTES_PER_PIXEL, threshold)
    return ink


def binarize_window(
    image: NDArray[np.uint8],
    window_size: int = 25,
    k: float = 0.33,
    delta: float = 0.0,
    lower_bound: int = 1,
    upper_bound: int = 254,
) -> NDArray[np.uint8]:
    """Binarize an image with the dynamic window method of Bataineh et al.

    With ``mean`` and ``deviation`` of the local window, ``mean_full`` the
    integer mean of the whole page and ``dmin`` and ``dmax`` the extremes of the
    deviation over the page, the threshold is ``mean * (1 - 3 * k * md / kd)``
    where ``md = (mean + 1 - delta) / (mean_full + deviation + 1)``,
    ``kd = 1 + kdm * kds``, ``kdm = (2 * mean_full + 1) / (deviation + 1)`` and
    ``kds = (deviation - dmin) / (dmax - dmin)``, or 1 on a page of uniform
    deviation. Pixels darker than ``lower_bound`` are always ink and pixels
    brighter than ``upper_bound`` are always background.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int): Side of the local window, clipped at the image
            border. An even size reaches one pixel further before the centre
            than after.
        k (float): Sensitivity, on the Wolf scale; typically 0.3.
        delta (float): Threshold adjustment; positive means more ink.
        lower_bound (int): Gray levels below this are ink whatever the threshold.
        upper_bound (int): Gray levels above this are background.

    Returns:
        NDArray[np.uint8]: New array, 0 for ink and 255 for background.

    Raises:
        ValueError: If ``window_size`` is below 1.
    """
    _require_window(window_size)
    if image.size == 0:
        return image.copy()
    mean, deviation = _window_statistics(image, window_size)
    # Summed exactly: a 32-bit sum wraps on pages beyond about 16 megapixels.
    mean_full = float(int(image.sum(dtype=np.uint64)) // image.size)
    deviation_min = float(deviation.min())
    deviation_range = float(deviation.max()) - deviation_min

    ink = np.empty(image.shape, dtype=np.uint8)

    def threshold(strip: RowBand) -> None:
        strip_mean = mean[strip.rows]
        strip_deviation = deviation[strip.rows]
        md = (strip_mean + 1.0 - delta) / (mean_full + strip_deviation + 1.0)
        kdm = (mean_full + mean_full + 1.0) / (strip_deviation + 1.0)
        if deviation_range > 0.0:
            kds = (strip_deviation - deviation_min) / deviation_range
        else:
            kds = np.ones_like(strip_deviation)
        kd = 1.0 + kdm * kds
        level = strip_mean * (1.0 - k * _WINDOW_COEF_SCALE * md / kd)
        ink[strip.rows] = _ink_within_bounds(
            image[strip.rows], level, lower_bound, upper_bound
        )

    map_row_strips(image.shape, _STRIP_BYTES_PER_PIXEL, threshold)
    return ink


def binarize_grad(
    image: NDArray[np.uint8],
    window_size: int = 25,
    k: float = 0.3,
    delta: float = 0.0,
    lower_bound: int = 1,
    upper_bound: int = 254,
) -> NDArray[np.uint8]:
    """Binarize an image with the gradient-snip threshold.

    The local mean, shifted by ``delta`` and held as a whole gray level, is
    weighted with ``g = |pixel - local mean|``. The page-wide level
    ``mean_g = sum(pixel * g) / sum(g)`` sits where the contrast is, and the
    threshold blends it with the local mean:
    ``mean_g * (1 - k) + local_mean * k``. Pixels darker than ``lower_bound``
    are always ink and pixels brighter than ``upper_bound`` are always
    background.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int): Side of the local window, clipped at the image
            border. An even size reaches one pixel further before the centre
            than after.
        k (float): Weight of the local mean against the page-wide level,
            typically 0.3.
        delta (float): Shift of the local mean; positive means more ink.
        lower_bound (int): Gray levels below this are ink whatever the threshold.
        upper_bound (int): Gray levels above this are background.

    Returns:
        NDArray[np.uint8]: New array, 0 for ink and 255 for background.

    Raises:
        ValueError: If ``window_size`` is below 1.
    """
    _require_window(window_size)
    if image.size == 0:
        return image.copy()
    local_mean, page_level = _grad_levels(image, window_size, delta)
    ink = np.empty(image.shape, dtype=np.uint8)

    def threshold(strip: RowBand) -> None:
        level = page_level * (1.0 - k) + local_mean[strip.rows] * k
        ink[strip.rows] = _ink_within_bounds(
            image[strip.rows], level, lower_bound, upper_bound
        )

    map_row_strips(image.shape, _STRIP_BYTES_PER_PIXEL, threshold)
    return ink


def _grad_levels(
    image: NDArray[np.uint8], window_size: int, delta: float
) -> tuple[NDArray[np.uint8], float]:
    """Local mean as a gray level, and the page level its gradient weights give.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int): Side of the local window.
        delta (float): Shift of the local mean.

    Returns:
        tuple[NDArray[np.uint8], float]: The shifted local mean of every pixel,
            and ``sum(pixel * g) / sum(g)`` with ``g = |pixel - local mean|``,
            or :data:`_GRAD_FLAT_PAGE_LEVEL` when ``g`` is zero everywhere.
    """
    mean = _window_mean(image, window_size)
    local_mean = np.empty(image.shape, dtype=np.uint8)

    def weigh(strip: RowBand) -> tuple[int, int]:
        shifted = mean[strip.rows] + _GRAD_ROUNDING + delta
        # The cast to an integer level truncates toward zero.
        # npd: ok a strip of the mean, already float64
        local_mean[strip.rows] = np.floor(np.clip(shifted, 0.0, 255.0)).astype(np.uint8)
        pixels = image[strip.rows].astype(np.int64)
        gradient = np.abs(local_mean[strip.rows] - pixels)
        return (
            int(gradient.sum(dtype=np.int64)),
            int((gradient * pixels).sum(dtype=np.int64)),
        )

    totals = map_row_strips(image.shape, _STRIP_BYTES_PER_PIXEL, weigh)
    gradient_total = sum(gradient for gradient, _ in totals)
    if gradient_total == 0:
        return local_mean, _GRAD_FLAT_PAGE_LEVEL
    return local_mean, sum(weighted for _, weighted in totals) / gradient_total


def _require_window(window_size: int) -> None:
    """Raise ValueError for a window with no pixels."""
    if window_size < 1:
        raise ValueError("window_size must be >= 1")


def _ink_within_bounds(
    image: NDArray[np.uint8],
    threshold: NDArray[np.floating],
    lower_bound: int,
    upper_bound: int,
) -> NDArray[np.uint8]:
    """Ink below ``lower_bound``, or at most ``upper_bound`` and below ``threshold``."""
    return _black_where(
        (image < lower_bound) | ((image <= upper_bound) & (image < threshold))
    )


def _ink_below(
    image: NDArray[np.uint8],
    threshold: NDArray[np.floating],
) -> NDArray[np.uint8]:
    """Return 0 where ``image`` is strictly below ``threshold`` and 255 elsewhere."""
    return _black_where(image < threshold)


def _black_where(ink: NDArray[np.bool_]) -> NDArray[np.uint8]:
    """Return 0 where ``ink`` is set and 255 elsewhere."""
    # A set flag is the byte 1, and 0 - 1 wraps to 255 in uint8.
    return ink.view(np.uint8) - np.uint8(1)


def _window_statistics(
    image: NDArray[np.uint8], window_size: WindowSize
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean and standard deviation over a window clipped at the image border.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int | tuple[int, int]): Window side, or ``(width,
            height)``, in pixels.

    Returns:
        tuple[NDArray[np.float64], NDArray[np.float64]]: New arrays of the
            image's shape, the mean and the deviation.
    """
    rows = image.shape[0]
    return _window_statistics_of_rows(image, window_size, RowBand(0, rows, 0, rows))


def _window_statistics_of_rows(
    image: NDArray[np.uint8], window_size: WindowSize, band: RowBand
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean and standard deviation over a window, for the rows of one band.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int | tuple[int, int]): Window side, or ``(width,
            height)``, in pixels.
        band (RowBand): Rows wanted, and the rows read for them: half a window
            beyond each side, or up to the image's border.

    Returns:
        tuple[NDArray[np.float64], NDArray[np.float64]]: The mean and the
            deviation of the band's rows.
    """
    gray = image[band.padded]
    mean = window_sum(gray, window_size)[band.inside]
    deviation = window_sum(gray, window_size, squared=True)[band.inside]
    row_extent, column_extent = _window_extents(image.shape, window_size)
    row_extent = row_extent[band.rows]

    def from_sums(strip: RowBand) -> None:
        reciprocal = 1.0 / np.multiply.outer(row_extent[strip.rows], column_extent)
        strip_mean = mean[strip.rows]
        strip_mean *= reciprocal
        variance = deviation[strip.rows]
        variance *= reciprocal
        variance -= strip_mean * strip_mean
        np.sqrt(np.abs(variance, out=variance), out=variance)

    map_row_strips(mean.shape, _STRIP_BYTES_PER_PIXEL, from_sums)
    return mean, deviation


def _window_statistics_in_single_precision(
    image: NDArray[np.uint8], window_size: WindowSize
) -> tuple[NDArray[np.float32], NDArray[np.float32], float]:
    """Mean and standard deviation over a window, rounded to single precision.

    Both are worked out in double precision, a band of rows at a time where
    the window is small against the page, so that the page holds them at four
    bytes a pixel each and one band's sums besides.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int | tuple[int, int]): Window side, or ``(width,
            height)``, in pixels.

    Returns:
        tuple[NDArray[np.float32], NDArray[np.float32], float]: New arrays of
            the image's shape, the mean and the deviation, and the largest
            deviation before it was rounded.
    """
    # One band after another: OpenCV already spreads a box filter over its
    # threads, and bands side by side would each hold their sums.
    bands = row_bands(
        image.shape[0],
        covering_window(image.shape, window_size)[1] // 2,
        image.shape[1] * _STATISTICS_BYTES_PER_PIXEL,
        band_bytes=_STATISTICS_BAND_BYTES,
        min_halos=_STATISTICS_HALOS_PER_BAND,
    )
    if len(bands) < _FEWEST_STATISTICS_BANDS:
        # The sums are the page's size, so the rounded copies wait for them.
        exact_mean, exact_deviation = _window_statistics(image, window_size)
        largest = float(exact_deviation.max())
        mean = exact_mean.astype(np.float32)
        del exact_mean
        return mean, exact_deviation.astype(np.float32), largest
    mean = np.empty(image.shape, dtype=np.float32)
    deviation = np.empty(image.shape, dtype=np.float32)
    largest = 0.0
    for band in bands:
        mean[band.rows], exact_deviation = _window_statistics_of_rows(
            image, window_size, band
        )
        deviation[band.rows] = exact_deviation
        largest = max(largest, float(exact_deviation.max()))
    return mean, deviation, largest


def _window_mean(
    image: NDArray[np.uint8], window_size: WindowSize
) -> NDArray[np.float64]:
    """Mean over a window clipped at the image border; a new array."""
    mean = window_sum(image, window_size)
    row_extent, column_extent = _window_extents(image.shape, window_size)

    def from_sums(strip: RowBand) -> None:
        mean[strip.rows] *= 1.0 / np.multiply.outer(
            row_extent[strip.rows], column_extent
        )

    map_row_strips(image.shape, _STRIP_BYTES_PER_PIXEL, from_sums)
    return mean


def _window_extents(
    shape: tuple[int, ...], window_size: WindowSize
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Rows and columns of the image that the window around each one covers.

    Args:
        shape (tuple[int, ...]): Image shape; rows first, then columns.
        window_size (int | tuple[int, int]): Window side, or ``(width,
            height)``, in pixels.

    Returns:
        tuple[NDArray[np.float64], NDArray[np.float64]]: Per row and per
            column; their outer product is the window's pixel count.
    """
    window_width, window_height = covering_window(shape, window_size)
    return (
        window_extent(shape[0], window_height),
        window_extent(shape[1], window_width),
    )
