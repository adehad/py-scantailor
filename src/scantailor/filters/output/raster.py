"""Polygon rasterisation and filling shared by the output generator modules."""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.imageproc.filters import shift_levels
from scantailor.imageproc.packed_mask import PackedMask

_MIN_POLYGON_VERTICES = 3
_WHITE = 255

Polygon = Sequence[tuple[float, float]]


def polygon_mask(
    shape: tuple[int, int],
    polygon: Sequence[tuple[float, float]] | NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Rasterise a polygon given as (x, y) vertices.

    Args:
        shape (tuple[int, int]): (height, width) of the mask.
        polygon (Sequence[tuple[float, float]] | NDArray[np.float64]): Vertices
            in pixel coordinates, as pairs or an (N, 2) array.

    Returns:
        NDArray[np.bool_]: True inside the polygon. Fewer than three vertices
            enclose nothing, so the whole mask is True (no polygon).
    """
    if len(polygon) < _MIN_POLYGON_VERTICES:
        return np.ones(shape, dtype=bool)
    mask = np.zeros(shape, dtype=np.uint8)
    vertices = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
    cv2.fillPoly(mask, [vertices], 1)
    # The bytes are 0 and 1, which is what a boolean array holds.
    return mask.view(np.bool_)


@dataclass(frozen=True)
class PolygonArea:
    """The pixels that lie inside every one of some polygons.

    It holds the polygons, not their pixels: a mask of a page takes a byte per
    pixel, so one is drawn where a step needs it and dropped after.

    Attributes:
        shape: (height, width) of the image the polygons lie on.
        polygons: The polygons as (x, y) vertices in pixel coordinates, each as
            pairs or an (N, 2) array.
    """

    shape: tuple[int, int]
    polygons: tuple[Polygon | NDArray[np.float64], ...]


type Area = PolygonArea | PackedMask
"""Part of an image: polygons to draw, or a mask that is already drawn."""


def draw_area(area: Area) -> NDArray[np.bool_]:
    """Return the mask of an area, True inside.

    Args:
        area (PolygonArea | PackedMask): The area.

    Returns:
        NDArray[np.bool_]: A new mask.
    """
    if isinstance(area, PackedMask):
        return area.unpacked()
    if not area.polygons:
        return np.ones(area.shape, dtype=np.bool_)
    first, *others = area.polygons
    mask = polygon_mask(area.shape, first)
    for polygon in others:
        mask &= polygon_mask(area.shape, polygon)
    return mask


def draw_outside(area: Area) -> NDArray[np.bool_]:
    """Return the mask of everything but an area, True outside.

    Args:
        area (PolygonArea | PackedMask): The area.

    Returns:
        NDArray[np.bool_]: A new mask.
    """
    mask = draw_area(area)
    return np.logical_not(mask, out=mask)


def encloses_no_pixel(
    polygon: Sequence[tuple[float, float]] | NDArray[np.float64],
) -> bool:
    """Tell whether a polygon is too small to cover a pixel.

    Its bounding box, rounded to whole pixels as upstream rounds the content
    area, is empty. Fewer than three vertices is no polygon at all, which
    ``polygon_mask`` takes for the whole image, so it is not too small.

    Args:
        polygon (Sequence[tuple[float, float]] | NDArray[np.float64]): Vertices
            in pixel coordinates, as pairs or an (N, 2) array.

    Returns:
        bool: True when the polygon covers no pixel.
    """
    if len(polygon) < _MIN_POLYGON_VERTICES:
        return False
    width, height = np.ptp(np.asarray(polygon, dtype=np.float64), axis=0)
    return round(width) == 0 or round(height) == 0


def fill_masked(
    image: NDArray[np.uint8],
    mask: NDArray[np.bool_],
    color: int | tuple[int, ...],
) -> NDArray[np.uint8]:
    """Return a copy of an image with the masked pixels set to a colour.

    Args:
        image (NDArray[np.uint8]): 2-D gray or (H, W, 3|4) image. Not modified.
        mask (NDArray[np.bool_]): True for the pixels to set; (H, W).
        color (int | tuple[int, ...]): A gray level, or one value per channel.

    Returns:
        NDArray[np.uint8]: The filled copy.
    """
    result = image.copy()
    paint_masked(result, mask, color)
    return result


def paint_masked(
    image: NDArray[np.uint8],
    mask: NDArray[np.bool_],
    color: int | tuple[int, ...],
) -> None:
    """Set the masked pixels of an image to a colour, in place.

    Args:
        image (NDArray[np.uint8]): 2-D gray or (H, W, 3|4) image to write to.
        mask (NDArray[np.bool_]): True for the pixels to set; (H, W).
        color (int | tuple[int, ...]): A gray level, or one value per channel.
    """
    # Levels stop at 0 and 255, so white needs no black under it.
    if np.any(np.not_equal(color, _WHITE)):
        shift_levels(image, -_WHITE, mask)
    shift_levels(image, color, mask)
