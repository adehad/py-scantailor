"""Float-grid filters shared by the text line and page edge tracers.

The blur is a true Gaussian from OpenCV. The C++ code uses a recursive
approximation of it, which differs from a true Gaussian by up to about 0.15% of
the value range, and the ridge and gradient maps built on it follow suit.
"""

import math

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.imageproc.row_bands import RowBand, map_row_bands

SOBEL_GRAY_SCALE = 1.0 / (255.0 * 8.0)
"""Scale that keeps partial derivatives of an 8-bit image inside [-1, 1].

Sobel responses are eight times the gradient.
"""

_KERNEL_RADIUS_SIGMAS = 5.0
"""Standard deviations the Gaussian kernel reaches to each side."""

_SOBEL_BYTES_PER_PIXEL = 12
"""Temporaries per pixel of a band while its Sobel responses are combined."""

_SOBEL_BAND_BYTES = 2 << 20
"""Bytes of temporaries one band may hold while its Sobel responses are combined.

The 3 x 3 kernel reads one row beyond a band.
"""


def sobel_xy(
    grid: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Sobel gradient of a grid, eight times the true derivative, edges replicated.

    Args:
        grid (NDArray[np.float32]): 2-D float32 grid.

    Returns:
        tuple[NDArray[np.float32], NDArray[np.float32]]: Derivatives with
            respect to x (right minus left) and y (down minus up).
    """
    grad_x = cv2.Sobel(grid, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    grad_y = cv2.Sobel(grid, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    return (
        np.asarray(grad_x, dtype=np.float32),
        np.asarray(grad_y, dtype=np.float32),
    )


def directional_gradient(
    gray: NDArray[np.uint8], direction: tuple[float, float]
) -> NDArray[np.float32]:
    """Derivative of an 8-bit image along a direction, in the range [-1, 1].

    Args:
        gray (NDArray[np.uint8]): 2-D gray image.
        direction (tuple[float, float]): Unit vector ``(dx, dy)``.

    Returns:
        NDArray[np.float32]: ``sobel_x * dx + sobel_y * dy`` of the image
            scaled by :data:`SOBEL_GRAY_SCALE`.
    """
    return _sobel_along(gray, direction, np.float32(SOBEL_GRAY_SCALE))


def directional_sobel(
    grid: NDArray[np.float32], direction: tuple[float, float]
) -> NDArray[np.float32]:
    """Sobel response of a grid along a direction, eight times its derivative.

    Args:
        grid (NDArray[np.float32]): 2-D float32 grid.
        direction (tuple[float, float]): Unit vector ``(dx, dy)``.

    Returns:
        NDArray[np.float32]: ``sobel_x * dx + sobel_y * dy`` of the grid.
    """
    return _sobel_along(grid, direction, None)


def _sobel_along(
    grid: NDArray[np.uint8] | NDArray[np.float32],
    direction: tuple[float, float],
    scale: np.float32 | None,
) -> NDArray[np.float32]:
    """Combine the two Sobel responses of a grid, a band of rows at a time.

    Args:
        grid (NDArray[np.uint8] | NDArray[np.float32]): 2-D grid.
        direction (tuple[float, float]): Unit vector ``(dx, dy)``.
        scale (np.float32 | None): Factor the grid is converted to float32 and
            multiplied by first; None for a float32 grid taken as it is.

    Returns:
        NDArray[np.float32]: ``sobel_x * dx + sobel_y * dy``.
    """
    along = np.empty(grid.shape, dtype=np.float32)
    weight_x, weight_y = np.float32(direction[0]), np.float32(direction[1])

    def combine(band: RowBand) -> None:
        block = np.asarray(grid[band.padded], dtype=np.float32)
        if scale is not None:
            block = np.asarray(block * scale, dtype=np.float32)
        grad_x, grad_y = sobel_xy(block)
        grad_x *= weight_x
        grad_y *= weight_y
        grad_x += grad_y
        along[band.rows] = grad_x[band.inside]

    map_row_bands(
        grid.shape[0],
        1,
        grid.shape[1] * _SOBEL_BYTES_PER_PIXEL,
        combine,
        band_bytes=_SOBEL_BAND_BYTES,
    )
    return along


def gauss_blur(
    grid: NDArray[np.float32], sigma_h: float, sigma_v: float
) -> NDArray[np.float32]:
    """Gaussian blur with edges replicated.

    Args:
        grid (NDArray[np.float32]): 2-D float32 grid.
        sigma_h (float): Standard deviation along x, in pixels.
        sigma_v (float): Standard deviation along y, in pixels.

    Returns:
        NDArray[np.float32]: The blurred grid.
    """
    kernel_w = 2 * math.ceil(_KERNEL_RADIUS_SIGMAS * sigma_h) + 1
    kernel_h = 2 * math.ceil(_KERNEL_RADIUS_SIGMAS * sigma_v) + 1
    blurred = cv2.GaussianBlur(
        grid,
        (kernel_w, kernel_h),
        sigmaX=sigma_h,
        sigmaY=sigma_v,
        borderType=cv2.BORDER_REPLICATE,
    )
    return np.asarray(blurred, dtype=np.float32)
