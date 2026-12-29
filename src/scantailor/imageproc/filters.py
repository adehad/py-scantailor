"""Image filtering operations.

Provides common image filters including blur, edge detection,
and noise reduction.
"""

from collections.abc import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.imageproc.row_bands import (
    RowBand,
    map_row_bands,
    map_row_strips,
    row_bands,
)
from scantailor.imageproc.window_sums import (
    WindowSize,
    covering_window,
    running_window_sums,
    window_extent,
    window_shape,
    window_sum,
)

_VARIANCE_EPSILON = 1e-6
_TRUNCATION_GUARD = 1e-6
"""Added before truncating to 8 bits.

A value that is an integer up to floating-point error (99.99999999999999) then does not
drop to the level below.
"""

_LUMA_R = 11
"""Luma weight of red, in units of one :data:`_LUMA_SCALE`-th."""

_LUMA_G = 16
"""Luma weight of green, in units of one :data:`_LUMA_SCALE`-th."""

_LUMA_B = 5
"""Luma weight of blue, in units of one :data:`_LUMA_SCALE`-th."""

_LUMA_SCALE = 32
_GRAY_BYTES_PER_PIXEL = 4
"""Bytes per pixel of a strip, for the split channels."""

_GRAY_STRIP_BYTES = 256 << 10
"""Bytes of a strip; at most twice this is held, which fits in a core's L2 cache."""

_WIENER_BYTES_PER_PIXEL = 50
"""Bytes of temporaries per pixel of a band.

They are the float64 pixels, mean, variance, gain, filtered values and one product, and
two masks.
"""

_WIENER_BAND_BYTES = 16 << 20
"""Bytes of a band of the Wiener filter.

A band of 16 MiB is some 160 rows of a page 2000 pixels wide, which keeps the window's
rows that a band reads twice under a tenth of it.
"""

_WIENER_TALLEST_BAND_BYTES = 64 << 20
"""Most bytes a band of the Wiener filter may take.

A band is at least eight half windows tall. Where that takes it past this, the window's
sums run down the page instead and the bands read no rows twice.
"""

_BRIGHTNESS_BYTES_PER_PIXEL = 4
"""Bytes per pixel of a strip, for the int16 shift and one channel's sum."""

_SAVGOL_BAND_BYTES = 1 << 20
"""Bytes of the one smoothed band that every calling thread holds."""


def shift_levels(
    image: NDArray[np.uint8], shift: int | tuple[int, ...], region: NDArray[np.bool_]
) -> None:
    """Add to the levels inside a region, in place, stopping at 0 and 255.

    Args:
        image (NDArray[np.uint8]): (H, W) or (H, W, C) image to modify;
            C-contiguous.
        shift (int | tuple[int, ...]): Levels to add to every channel, or to each
            one in turn; none may differ in sign.
        region (NDArray[np.bool_]): True for the pixels to change; (H, W).
    """
    levels = np.resize(np.array(shift, np.float64), 4)
    # Unsigned steps keep OpenCV in 8-bit arithmetic.
    operation = cv2.subtract if levels.min() < 0 else cv2.add
    # A 4 x 1 gray image has the shape of an OpenCV scalar and needs the dtype.
    operation(
        image,
        np.abs(levels),
        dst=image,
        mask=region.view(np.uint8),
        dtype=cv2.CV_8U,
    )


def gaussian_blur(
    image: NDArray[np.uint8],
    kernel_size: int = 5,
    sigma: float = 0.0,
) -> NDArray[np.uint8]:
    """Apply Gaussian blur to an image.

    Args:
        image: Input image (grayscale or color).
        kernel_size: Size of the Gaussian kernel (must be odd and positive).
        sigma: Gaussian kernel standard deviation. If 0, computed from kernel_size.

    Returns:
        Blurred image.
    """
    # Ensure kernel_size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    if kernel_size < 1:
        kernel_size = 1

    result = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    return np.asarray(result, dtype=image.dtype)


def sobel(
    image: NDArray[np.uint8],
    dx: int = 1,
    dy: int = 0,
    kernel_size: int = 3,
) -> NDArray[np.float64]:
    """Apply Sobel edge detection filter.

    Computes the image derivative using the Sobel operator.

    Args:
        image: Input grayscale image.
        dx: Order of the derivative in x direction.
        dy: Order of the derivative in y direction.
        kernel_size: Size of the extended Sobel kernel (1, 3, 5, or 7).

    Returns:
        Filtered image as float64 (can contain negative values).
    """
    result = cv2.Sobel(image, cv2.CV_64F, dx, dy, ksize=kernel_size)
    return np.asarray(result, dtype=np.float64)


def sobel_magnitude(
    image: NDArray[np.uint8],
    kernel_size: int = 3,
) -> NDArray[np.float64]:
    """Compute Sobel edge magnitude (gradient magnitude).

    Args:
        image: Input grayscale image.
        kernel_size: Size of the extended Sobel kernel (1, 3, 5, or 7).

    Returns:
        Gradient magnitude image as float64.
    """
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=kernel_size)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=kernel_size)
    magnitude = np.sqrt(gx**2 + gy**2)
    return magnitude


def bgr_to_gray(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Convert BGR(A) to gray with integer weights 11/16/5 over 32, as ``qGray``.

    Each pixel is ``(11 R + 16 G + 5 B) // 32``.

    Args:
        image (NDArray[np.uint8]): 2-D gray or (H, W, 3|4) BGR(A) image.

    Returns:
        NDArray[np.uint8]: 2-D gray image. Aliases ``image`` for gray input.
    """
    if image.ndim == 2:
        return image
    return qgray(image)


def qgray(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Gray of a BGR(A) uint8 image: ``(11 R + 16 G + 5 B) // 32`` per pixel.

    Args:
        image (NDArray[np.uint8]): (H, W, 3|4) BGR(A) image; alpha is ignored.
            Any strides; read-only views are fine.

    Returns:
        NDArray[np.uint8]: (H, W) gray image, new.
    """
    if image.size == 0:
        # cv2.split gives no planes for an empty image.
        return np.zeros(image.shape[:2], dtype=np.uint8)
    rows, columns, channels = image.shape
    gray = np.empty((rows, columns), dtype=np.uint8)
    # One thread, because band threads call this too.
    strips = row_bands(
        rows, 0, columns * _GRAY_BYTES_PER_PIXEL, band_bytes=_GRAY_STRIP_BYTES
    )
    tallest = max(strip.stop - strip.first for strip in strips)
    planes = np.empty((channels, tallest, columns), dtype=np.uint8)
    # Green counts for half, so the other two are averaged first and all of it
    # stays in 8 bits. OpenCV rounds to nearest. The weights are whole parts of
    # 16 and of 2, so taking off a little under a half rounds down instead.
    half = _LUMA_SCALE // 2
    for strip in strips:
        blue, green, red, *_ = split = list(planes[:, : strip.stop - strip.first])
        cv2.split(image[strip.rows], split)
        cv2.addWeighted(blue, _LUMA_B / half, red, _LUMA_R / half, -7.5 / half, blue)
        cv2.addWeighted(
            blue, 0.5, green, _LUMA_G / _LUMA_SCALE, -0.25, gray[strip.rows]
        )
    return gray


def wiener_filter(
    image: NDArray[np.uint8],
    window_size: WindowSize = 5,
    noise_sigma: float = 0.0,
) -> NDArray[np.uint8]:
    """Adaptive Wiener filter over a window that is clipped at the image border.

    Each pixel moves towards its local mean by the share of the local variance
    that exceeds the noise variance. Flat areas (variance at most 1e-6) are
    left alone.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int | tuple[int, int]): Window as one side or (width, height).
        noise_sigma (float): Noise standard deviation in gray levels.

    Returns:
        NDArray[np.uint8]: New filtered image of the same shape.

    Raises:
        ValueError: If the window is empty or ``noise_sigma`` is negative.
    """
    window_shape(window_size)
    if noise_sigma < 0:
        msg = "noise_sigma must not be negative"
        raise ValueError(msg)
    if image.size == 0:
        return image.copy()

    window = covering_window(image.shape, window_size)
    noise_variance = noise_sigma * noise_sigma
    result = np.empty_like(image)
    if _needs_tall_wiener_bands(image.shape, window):
        for rows, filtered in _wiener_down_the_page(image, window, noise_variance):
            result[rows.rows] = filtered
        return result

    def band(rows: RowBand) -> None:
        result[rows.rows] = _wiener_band(
            image[rows.padded], rows, image.shape, window, noise_variance
        )

    map_row_bands(
        image.shape[0],
        window[1] // 2,
        image.shape[1] * _WIENER_BYTES_PER_PIXEL,
        band,
        band_bytes=_WIENER_BAND_BYTES,
    )
    return result


def _needs_tall_wiener_bands(shape: tuple[int, ...], window: tuple[int, int]) -> bool:
    """Whether the window forces bands past :data:`_WIENER_TALLEST_BAND_BYTES`."""
    row_bytes = shape[1] * _WIENER_BYTES_PER_PIXEL
    bands = row_bands(
        shape[0], window[1] // 2, row_bytes, band_bytes=_WIENER_BAND_BYTES
    )
    tallest = max(band.bottom - band.top for band in bands)
    return tallest * row_bytes > _WIENER_TALLEST_BAND_BYTES


def _wiener_down_the_page(
    gray: NDArray[np.uint8], window: tuple[int, int], noise_variance: float
) -> Iterator[tuple[RowBand, NDArray[np.uint8]]]:
    """Wiener filter a gray image from the top down, for a window of any height.

    Args:
        gray (NDArray[np.uint8]): 2-D gray image. Not modified.
        window (tuple[int, int]): Window (width, height).
        noise_variance (float): Noise variance in squared gray levels.

    Yields:
        tuple[RowBand, NDArray[np.uint8]]: Each band and its filtered rows.
    """
    row_bytes = gray.shape[1] * _WIENER_BYTES_PER_PIXEL
    bands = row_bands(gray.shape[0], 0, row_bytes, band_bytes=_WIENER_BAND_BYTES)
    for band, sums, squares in zip(
        bands,
        running_window_sums(gray, window, bands),
        running_window_sums(gray, window, bands, squared=True),
        strict=True,
    ):
        area = _window_area(gray.shape, window, band)
        yield band, _wiener_rows(gray[band.rows], sums, squares, area, noise_variance)


def _window_area(
    shape: tuple[int, ...], window: tuple[int, int], rows: RowBand
) -> NDArray[np.float64]:
    """Pixels of the image in the window around each pixel of a band."""
    width, height = window
    return window_extent(shape[0], height)[rows.rows, None] * window_extent(
        shape[1], width
    )


def _wiener_band(
    padded_gray: NDArray[np.uint8],
    rows: RowBand,
    shape: tuple[int, ...],
    window: tuple[int, int],
    noise_variance: float,
) -> NDArray[np.uint8]:
    """Wiener filter the rows of one band of a gray image.

    Box sums of whole numbers are exact, so a band that reads half a window
    beyond each side gives the whole image's values.

    Args:
        padded_gray (NDArray[np.uint8]): The band's rows with their halo,
            ``rows.padded`` of the image.
        rows (RowBand): The band.
        shape (tuple[int, ...]): Shape of the whole image, rows first.
        window (tuple[int, int]): Window (width, height).
        noise_variance (float): Noise variance in squared gray levels.

    Returns:
        NDArray[np.uint8]: The filtered rows ``rows.rows``.
    """
    return _wiener_rows(
        padded_gray[rows.inside],
        window_sum(padded_gray, window)[rows.inside],
        window_sum(padded_gray, window, squared=True)[rows.inside],
        _window_area(shape, window, rows),
        noise_variance,
    )


def _wiener_rows(
    gray: NDArray[np.uint8],
    sums: NDArray[np.float64],
    squares: NDArray[np.float64],
    area: NDArray[np.float64],
    noise_variance: float,
) -> NDArray[np.uint8]:
    """Wiener filter rows whose window sums are known.

    Args:
        gray (NDArray[np.uint8]): The rows. Not modified.
        sums (NDArray[np.float64]): Sum of the gray levels in each pixel's
            window. Overwritten.
        squares (NDArray[np.float64]): Sum of their squares. Overwritten.
        area (NDArray[np.float64]): Pixels in each window.
        noise_variance (float): Noise variance in squared gray levels.

    Returns:
        NDArray[np.uint8]: The filtered rows.
    """
    pixels = gray.astype(np.float64)
    mean, variance = sums, squares
    mean /= area
    variance /= area
    variance -= mean * mean
    flat = variance <= _VARIANCE_EPSILON
    gain = variance - noise_variance
    np.maximum(gain, 0.0, out=gain)
    variance[flat] = 1.0
    gain /= variance
    filtered = pixels - mean
    filtered *= gain
    filtered += mean
    filtered += _TRUNCATION_GUARD
    np.clip(filtered, 0.0, 255.0, out=filtered)
    np.copyto(filtered, pixels, where=flat)
    return filtered.astype(np.uint8)  # npd: ok the Wiener gain needs float64


def wiener_color_filter(
    image: NDArray[np.uint8],
    window_size: WindowSize = 5,
    coef: float = 0.0,
    brightness: NDArray[np.uint8] | None = None,
) -> NDArray[np.uint8]:
    """Denoise the brightness of a gray or colour image and keep its hues.

    The brightness is Wiener filtered and every colour channel is rescaled by
    the ratio of filtered to original brightness.

    Args:
        image (NDArray[np.uint8]): 2-D gray or (H, W, 3|4) BGR(A) image. Not
            modified; an alpha channel is passed through.
        window_size (int | tuple[int, int]): Window as one side or (width, height).
        coef (float): Noise strength from 0 to 1 (sigma is 255 * coef). Zero or
            less filters nothing.
        brightness (NDArray[np.uint8] | None): Luma to give the image first, as
            :func:`replace_brightness` does, a band at a time, so that no page at
            that brightness is held; None filters the image as it is.

    Returns:
        NDArray[np.uint8]: New image of the same shape.
    """
    window_shape(window_size)
    if image.size == 0:
        return image.copy()
    if coef <= 0.0:
        if brightness is None:
            return image.copy()
        return replace_brightness(image, brightness)

    window = covering_window(image.shape, window_size)
    noise_sigma = 255.0 * coef
    noise_variance = noise_sigma * noise_sigma
    result = image.copy()

    def lit(rows: slice) -> NDArray[np.uint8]:
        if brightness is None:
            return image[rows]
        return _rows_at_brightness(image[rows], brightness[rows])

    def rescale(
        rows: RowBand,
        pixels: NDArray[np.uint8],
        gray: NDArray[np.uint8],
        filtered: NDArray[np.uint8],
    ) -> None:
        after = filtered.astype(np.float32)
        before = gray.astype(np.float32)
        scale = (after + 1.0) / (before + 1.0)
        delta = after - before * scale
        if image.ndim == 2:
            result[rows.rows] = _apply_scale(pixels, scale, delta)
        else:
            result[rows.rows, :, :3] = _apply_scale(
                pixels[..., :3], scale[..., None], delta[..., None]
            )

    if _needs_tall_wiener_bands(image.shape, window):
        page_gray = np.empty(image.shape[:2], dtype=np.uint8)

        def fill(strip: RowBand) -> None:
            page_gray[strip.rows] = bgr_to_gray(lit(strip.rows))

        map_row_strips(image.shape, _BRIGHTNESS_BYTES_PER_PIXEL, fill)
        for rows, filtered in _wiener_down_the_page(page_gray, window, noise_variance):
            rescale(rows, lit(rows.rows), page_gray[rows.rows], filtered)
        return result

    def band(rows: RowBand) -> None:
        pixels = lit(rows.padded)
        gray = bgr_to_gray(pixels)
        filtered = _wiener_band(gray, rows, image.shape, window, noise_variance)
        rescale(rows, pixels[rows.inside], gray[rows.inside], filtered)

    map_row_bands(
        image.shape[0],
        window[1] // 2,
        image.shape[1] * _WIENER_BYTES_PER_PIXEL,
        band,
        band_bytes=_WIENER_BAND_BYTES,
    )
    return result


def replace_brightness(
    image: NDArray[np.uint8],
    brightness: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Give an image a new luma while keeping its colour differences.

    Each channel ``c`` becomes ``clip(c + b - round(S / 32), 0, 255)``, with
    ``S = 5 B + 16 G + 11 R`` and halves rounded down, which is
    ``c + b - ((S + 15) >> 5)``. The arithmetic stays in int16: S is at most
    8160 and the unclipped value lies between -255 and 510.

    Args:
        image (NDArray[np.uint8]): 2-D gray or BGR(A) image. Not modified.
        brightness (NDArray[np.uint8]): Target luma, same height and width.

    Returns:
        NDArray[np.uint8]: New image; for gray input a copy of the brightness.
            An alpha channel is carried over unchanged.
    """
    if image.ndim == 2:
        return brightness.copy()
    result = image.copy()

    def replace(strip: RowBand) -> None:
        _write_at_brightness(
            image[strip.rows], brightness[strip.rows], result[strip.rows]
        )

    map_row_strips(image.shape, _BRIGHTNESS_BYTES_PER_PIXEL, replace)
    return result


def _rows_at_brightness(
    pixels: NDArray[np.uint8], brightness: NDArray[np.uint8]
) -> NDArray[np.uint8]:
    """:func:`replace_brightness` of a few rows, without a copy for gray rows."""
    if pixels.ndim == 2:
        return brightness
    lit = pixels.copy()
    _write_at_brightness(pixels, brightness, lit)
    return lit


def _write_at_brightness(
    pixels: NDArray[np.uint8],
    brightness: NDArray[np.uint8],
    out: NDArray[np.uint8],
) -> None:
    """Write the colour channels of BGR(A) rows at a new luma into ``out``."""
    shift = pixels[..., 0].astype(np.int16)
    shift *= _LUMA_B
    term = np.empty_like(shift)
    np.multiply(pixels[..., 1], _LUMA_G, out=term, dtype=np.int16)
    shift += term
    np.multiply(pixels[..., 2], _LUMA_R, out=term, dtype=np.int16)
    shift += term
    shift += 15
    shift >>= 5
    np.subtract(brightness, shift, out=shift, dtype=np.int16)
    for channel in range(3):
        np.add(pixels[..., channel], shift, out=term, dtype=np.int16)
        np.clip(term, 0, 255, out=term)
        out[..., channel] = term


def _apply_scale(
    channels: NDArray[np.uint8],
    scale: NDArray[np.float32],
    delta: NDArray[np.float32],
) -> NDArray[np.uint8]:
    """Return ``channels * scale + delta`` clipped to 0..255 and rounded."""
    value = channels.astype(np.float32)
    value *= scale
    value += delta
    np.clip(value, 0.0, 255.0, out=value)
    value += 0.5
    return value.astype(np.uint8)  # npd: ok the per-pixel scale is fractional


def _savgol_hat_matrix(window: int, degree: int) -> NDArray[np.float64]:
    """Least-squares polynomial fit operator for one window.

    Args:
        window (int): Number of samples.
        degree (int): Polynomial degree; below ``window``.

    Returns:
        NDArray[np.float64]: (window, window) matrix whose row ``o`` holds the
            weights that evaluate the fitted polynomial at sample ``o``.
    """
    positions = np.linspace(-1.0, 1.0, window) if window > 1 else np.zeros(1)
    design = np.vander(positions, degree + 1, increasing=True)
    return np.asarray(design @ np.linalg.pinv(design), dtype=np.float64)


_HISTOGRAM_CHUNK_PIXELS = 1 << 23
"""Most pixels counted into a histogram at a time.

OpenCV counts into float32, which holds whole numbers exactly up to 2**24.
"""

_HISTOGRAM_LEVELS = 256


def gray_histogram(
    image: NDArray[np.uint8], outside: NDArray[np.bool_] | None = None
) -> NDArray[np.int64]:
    """Count the pixels at each gray level.

    Args:
        image (NDArray[np.uint8]): Gray image, or any array of 8-bit values.
        outside (NDArray[np.bool_] | None): Mask of the pixels to leave out; None
            counts them all.

    Returns:
        NDArray[np.int64]: 256 counts that add up to the pixels counted.
    """
    if image.dtype != np.uint8 or image.ndim != 2 or image.size == 0:
        values = image.ravel() if outside is None else image[~outside]
        return np.bincount(values, minlength=_HISTOGRAM_LEVELS).astype(np.int64)
    contiguous = np.ascontiguousarray(image)
    rows = max(1, _HISTOGRAM_CHUNK_PIXELS // contiguous.shape[1])
    counts = np.zeros(_HISTOGRAM_LEVELS, dtype=np.int64)
    for first in range(0, contiguous.shape[0], rows):
        band = slice(first, first + rows)
        counted = None if outside is None else (~outside[band]).view(np.uint8)
        histogram = cv2.calcHist(
            [contiguous[band]], [0], counted, [_HISTOGRAM_LEVELS], [0, 256]
        )
        counts += histogram.ravel().astype(np.int64)
    return counts


def _correlate_along(
    data: NDArray[np.float32],
    weights: NDArray[np.float32],
    axis: int,
) -> NDArray[np.float32]:
    """Correlate every line along ``axis`` with ``weights``, mirroring at the ends.

    Sums run in float64 and are rounded once to float32; float32 sums move the
    last bits and flip the final rounding of a few pixels per page.
    """
    taps = weights.astype(np.float64)
    one_tap = np.ones(1, dtype=np.float64)
    along_x, along_y = (taps, one_tap) if axis == 1 else (one_tap, taps)
    result = cv2.sepFilter2D(
        data.astype(np.float64),
        cv2.CV_64F,
        along_x,
        along_y,
        borderType=cv2.BORDER_REFLECT,
    )
    return np.asarray(result, dtype=np.float32)


def _savgol_axis(
    data: NDArray[np.float32],
    window: int,
    degree: int,
    axis: int,
) -> NDArray[np.float32]:
    """Savitzky-Golay smooth along one axis.

    Positions within half a window of either end use the first or last full
    window with the evaluation point moved, so nothing outside the image is read.
    """
    length = data.shape[axis]
    hat = _savgol_hat_matrix(window, degree)
    left = window // 2
    right = window - left - 1

    result = _correlate_along(data, hat[left].astype(np.float32), axis)
    source = np.moveaxis(data, axis, 0)
    target = np.moveaxis(result, axis, 0)
    target[:left] = np.tensordot(hat[:left], source[:window], axes=(1, 0))
    if right:
        target[length - right :] = np.tensordot(
            hat[window - right :], source[length - window :], axes=(1, 0)
        )
    return result


def savgol_filter_2d(
    image: NDArray[np.uint8],
    window_size: WindowSize = 5,
    hor_degree: int = 2,
    vert_degree: int = 2,
) -> NDArray[np.uint8]:
    """Smooth a gray image by local least-squares polynomial fitting.

    Each pixel becomes the value of the polynomial that best fits its window.
    The fit is separable, so it runs as one pass per axis. Near the border the
    window stays inside the image and the polynomial is evaluated off centre.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        window_size (int | tuple[int, int]): Window as one side or (width, height).
        hor_degree (int): Polynomial degree along x; below the window width.
        vert_degree (int): Polynomial degree along y; below the window height.

    Returns:
        NDArray[np.uint8]: New smoothed image. An image smaller than the window
            in either direction is returned unchanged (as a copy).

    Raises:
        ValueError: If a degree is negative or not below its window side.
    """
    width, height = window_shape(window_size)
    if hor_degree < 0 or vert_degree < 0:
        msg = "polynomial degree must not be negative"
        raise ValueError(msg)
    if hor_degree >= width or vert_degree >= height:
        msg = "polynomial degree must be below the window size"
        raise ValueError(msg)
    if width > image.shape[1] or height > image.shape[0]:
        return image.copy()

    top, left = height // 2, width // 2
    bottom, right = height - top - 1, width - left - 1
    rows, columns = image.shape

    def smooth(block: NDArray[np.uint8]) -> NDArray[np.uint8]:
        along_x = _savgol_axis(block.astype(np.float32), width, hor_degree, axis=1)
        return _round_to_gray(_savgol_axis(along_x, height, vert_degree, axis=0))

    result = np.empty_like(image)
    _smooth_full_windows(
        image,
        _savgol_taps(width, hor_degree),
        _savgol_taps(height, vert_degree),
        result[top : rows - bottom, left : columns - right],
    )
    result[:top] = smooth(image[:height])[:top]
    result[rows - bottom :] = smooth(image[rows - height :])[top + 1 :]
    result[:, :left] = smooth(image[:, :width])[:, :left]
    result[:, columns - right :] = smooth(image[:, columns - width :])[:, left + 1 :]
    return result


def _savgol_taps(window: int, degree: int) -> NDArray[np.float32]:
    """Weights that evaluate the fitted polynomial at the window's centre."""
    return _savgol_hat_matrix(window, degree)[window // 2].astype(np.float32)


def _round_to_gray(values: NDArray[np.float32]) -> NDArray[np.uint8]:
    """Round to the nearest gray level, halves up, and clip to 0..255."""
    return np.clip(np.floor(values + 0.5), 0, 255).astype(np.uint8)


def _smooth_full_windows(
    image: NDArray[np.uint8],
    hor_taps: NDArray[np.float32],
    vert_taps: NDArray[np.float32],
    result: NDArray[np.uint8],
) -> None:
    """Correlate every window that lies inside the image with the taps.

    OpenCV sums in float32 and rounds, so a sum next to a half can come out a
    level off, and not on the same pixels on every CPU.

    Args:
        image (NDArray[np.uint8]): 2-D gray image, at least one window large.
        hor_taps (NDArray[np.float32]): Weights along x.
        vert_taps (NDArray[np.float32]): Weights along y.
        result (NDArray[np.uint8]): Receives one gray level per window position.
    """
    height, width = vert_taps.size, hor_taps.size
    top, left = height // 2, width // 2

    def band(positions: RowBand) -> None:
        block = image[positions.first : positions.stop + height - 1]
        smoothed = cv2.sepFilter2D(block, cv2.CV_8U, hor_taps, vert_taps)
        result[positions.rows] = smoothed[
            top : top + positions.stop - positions.first,
            left : left + result.shape[1],
        ]

    # A band is of window positions, so the rows it reads extend past its end only.
    map_row_bands(
        result.shape[0],
        height - 1,
        image.shape[1],
        band,
        band_bytes=_SAVGOL_BAND_BYTES,
    )


def stretch_gray_range(
    image: NDArray[np.uint8],
    black_clip: float,
    white_clip: float,
) -> NDArray[np.uint8]:
    """Stretch the used gray range to 0..255, optionally clipping the tails.

    Args:
        image (NDArray[np.uint8]): 2-D gray image. Not modified.
        black_clip (float): Fraction of pixels (below 1.0) clipped to black, or
            an absolute gray level when at least 1.0.
        white_clip (float): Fraction of pixels (below 1.0) clipped to white, or
            an absolute gray level when at least 1.0.

    Returns:
        NDArray[np.uint8]: New stretched image.
    """
    if image.size == 0:
        return image.copy()
    hist = gray_histogram(image)
    count = image.size
    if black_clip >= 1.0:
        low = int(black_clip + 0.5)
    else:
        low = _tail_level(hist, int(black_clip * count + 0.5))
    if white_clip >= 1.0:
        high = int(white_clip + 0.5)
    else:
        high = 255 - _tail_level(hist[::-1], int(white_clip * count + 0.5))

    levels = np.arange(256)
    if low >= high:
        mapping = np.where(levels <= (low + high) // 2, np.uint8(0), np.uint8(255))
    else:
        span = high - low
        mapping = (255 * (np.clip(levels, low, high) - low) + span // 2) // span
    return np.asarray(cv2.LUT(image, mapping.astype(np.uint8)), dtype=np.uint8)


def _tail_level(hist: NDArray[np.int64], clip_pixels: int) -> int:
    """Index of the first histogram bin that remains after clipping the tail.

    Args:
        hist (NDArray[np.int64]): Histogram read from the end being clipped.
        clip_pixels (int): Number of pixels to discard from that end.

    Returns:
        int: Bin index; one past the last bin when everything is clipped.
    """
    survivors = np.flatnonzero(np.cumsum(hist) > clip_pixels)
    return int(survivors[0]) if survivors.size else len(hist)
