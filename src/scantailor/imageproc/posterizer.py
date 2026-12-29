"""Colour reduction: split RGB space into a grid and keep one colour per cell."""

import cv2
import numpy as np
from numpy.typing import NDArray

from .row_bands import RowBand, map_row_strips

_MIN_LEVEL = 2
_MAX_LEVEL = 255
_BLACK = 0x000000
_WHITE = 0xFFFFFF
_RGB_SHIFTS = (16, 8, 0)
"""Bits that red, green and blue are shifted by in a packed colour or cell."""

_REPAINT_BYTES_PER_PIXEL = 16
"""Temporaries per pixel of a strip that is repainted.

They are its cells, their places among the occupied cells and the packed colours looked
up.
"""

_CHUNK_PIXELS = 1 << 20
"""Pixels packed at a time, 4 MB of uint32.

When colours are counted, smaller chunks spend more on merging their colours into those
already found, and larger ones hold more colours of a photograph at once, at some 40
bytes each.
"""

_NOISE_SHARE = 0.0005
"""Share of the pixels each end of the range may drop as sensor noise.

It is counted cumulatively, not per level, since scanned ink is spread thinly over
dozens of levels and no single dark level would reach it.
"""

_GRAY_LIMIT = 0.1
"""Saturation times value below which a colour is gray.

It is scaled by how strong the colour is.
"""

_GRAY_KNEE = 0.28
_BLACK_LIGHTNESS = 0.5
_WHITE_LIGHTNESS = 0.8


def posterize(
    image: NDArray[np.uint8],
    level: int,
    *,
    normalize: bool = False,
    force_black_and_white: bool = False,
    normalize_black_level: int = 0,
    normalize_white_level: int = 255,
) -> NDArray[np.uint8]:
    """Reduce an image to a few colours.

    Every channel range is cut into ``level`` equal cells, so RGB space becomes
    a grid. The most frequent colour of each occupied cell replaces all colours
    in it. A channel value of 255 lands in a cell of its own, so one channel can
    take up to ``level + 1`` distinct values.

    Args:
        image (NDArray[np.uint8]): 2-D gray or (H, W, 3|4) BGR(A) image. Not
            modified; an alpha channel is passed through.
        level (int): Cells per channel, from 2 to 255. 255 with no other option
            returns an unchanged copy.
        normalize (bool): Stretch the colour range to the full range before
            grouping, and write the stretched colours. Pure black and pure white
            stay as they are.
        force_black_and_white (bool): Turn grayish representative colours that are
            dark into black and those that are light into white.
        normalize_black_level (int): Level counted for pure black pixels when
            finding the range to stretch.
        normalize_white_level (int): Level counted for pure white pixels when
            finding the range to stretch; usually the page background level.

    Returns:
        NDArray[np.uint8]: New image of the same shape.

    Raises:
        ValueError: If ``level`` is outside 2..255.
    """
    if not _MIN_LEVEL <= level <= _MAX_LEVEL:
        msg = f"level must be between {_MIN_LEVEL} and {_MAX_LEVEL}, got {level}"
        raise ValueError(msg)
    if level == _MAX_LEVEL and not normalize and not force_black_and_white:
        return image.copy()

    if image.size == 0:
        return image.copy()

    colours, counts = _count_colours(image)
    stretch = _stretch_table(
        colours,
        counts,
        image.shape[0] * image.shape[1],
        normalize_black_level,
        normalize_white_level,
    )
    cell_of_level = (stretch / (255.0 / level)).astype(np.int32)
    cell_tables = tuple(cell_of_level << shift for shift in _RGB_SHIFTS)
    cells = cell_tables[0][colours >> 16]
    cells |= cell_tables[1][(colours >> 8) & 0xFF]
    cells |= cell_tables[2][colours & 0xFF]

    # Within each cell the most frequent colour wins; ties go to the lowest colour.
    order = np.lexsort((-counts, cells))
    sorted_cells = cells[order]
    first_in_cell = np.ones(len(order), dtype=bool)
    first_in_cell[1:] = sorted_cells[1:] != sorted_cells[:-1]
    occupied = sorted_cells[first_in_cell]
    winners = np.stack(_rgb_of(colours[order[first_in_cell]]), axis=1).astype(np.uint8)
    del order, sorted_cells, first_in_cell, cells, colours, counts

    stretched = stretch[winners]
    new_palette = stretched if normalize else winners
    if force_black_and_white:
        is_gray = _is_gray(stretched)
        lightness = _gray_lightness(stretched)
        to_black = is_gray & (lightness <= _BLACK_LIGHTNESS)
        to_white = is_gray & (lightness >= _WHITE_LIGHTNESS) & ~to_black
        new_palette = new_palette.copy()
        new_palette[to_black] = 0
        new_palette[to_white] = 255
    return _repainted(image, cell_tables, occupied, new_palette)


def _count_colours(
    image: NDArray[np.uint8],
) -> tuple[NDArray[np.uint32], NDArray[np.int64]]:
    """Find the distinct colours of an image and how many pixels have each.

    Args:
        image (NDArray[np.uint8]): 2-D gray or (H, W, 3|4) BGR(A) image.

    Returns:
        tuple[NDArray[np.uint32], NDArray[np.int64]]: The colours packed as
            0xRRGGBB in ascending order, and the pixel count of each.
    """
    colours = np.empty(0, dtype=np.uint32)
    counts = np.empty(0, dtype=np.int64)
    rows_per_chunk = max(1, _CHUNK_PIXELS // image.shape[1])
    for top in range(0, image.shape[0], rows_per_chunk):
        found, found_counts = _sorted_colour_counts(image[top : top + rows_per_chunk])
        place = np.searchsorted(colours, found)
        known = np.zeros(len(found), dtype=bool)
        inside = place < len(colours)
        known[inside] = colours[place[inside]] == found[inside]
        counts[place[known]] += found_counts[known]
        new_place = place[~known]
        new_colours = found[~known]
        new_counts = found_counts[~known]
        del found, found_counts, place, inside
        colours = np.insert(colours, new_place, new_colours)
        counts = np.insert(counts, new_place, new_counts)
    return colours, counts


def _sorted_colour_counts(
    image: NDArray[np.uint8],
) -> tuple[NDArray[np.uint32], NDArray[np.int64]]:
    """Distinct packed colours of a few rows, ascending, and their pixel counts."""
    red, green, blue = _channels(image)
    packed = red.astype(np.uint32).ravel()
    packed <<= 8
    packed |= green.ravel()
    packed <<= 8
    packed |= blue.ravel()
    # np.unique would sort a second copy of the packed pixels.
    packed.sort()
    is_first = np.empty(len(packed), dtype=bool)
    is_first[0] = True
    np.not_equal(packed[1:], packed[:-1], out=is_first[1:])
    first = np.flatnonzero(is_first)
    colours = packed[first]
    pixel_count = len(packed)
    del packed, is_first
    counts = np.empty(len(first), dtype=np.int64)
    np.subtract(first[1:], first[:-1], out=counts[:-1])
    counts[-1] = pixel_count - first[-1]
    return colours, counts


def _channels(
    image: NDArray[np.uint8],
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    """Red, green and blue of a gray or BGR(A) image, as views."""
    if image.ndim == 2:
        return image, image, image
    return image[..., 2], image[..., 1], image[..., 0]


def _rgb_of(
    colours: NDArray[np.integer],
) -> tuple[NDArray[np.integer], NDArray[np.integer], NDArray[np.integer]]:
    """Red, green and blue of colours packed as 0xRRGGBB."""
    return (colours >> 16) & 0xFF, (colours >> 8) & 0xFF, colours & 0xFF


def _repainted(
    image: NDArray[np.uint8],
    cell_tables: tuple[NDArray[np.int32], ...],
    occupied: NDArray[np.int32],
    palette: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Give every pixel the colour of its grid cell.

    Args:
        image (NDArray[np.uint8]): 2-D gray or (H, W, 3|4) BGR(A) image.
        cell_tables (tuple[NDArray[np.int32], ...]): Per channel, red first,
            the shifted cell number of each of the 256 levels.
        occupied (NDArray[np.int32]): The cells the image uses, ascending.
        palette (NDArray[np.uint8]): (n, 3) RGB colour of each occupied cell.

    Returns:
        NDArray[np.uint8]: New image of the same shape; an alpha channel is
            copied from ``image``.
    """
    result = image.copy()
    # Four bytes a colour, blue first, so that one flat lookup paints a pixel.
    bgrx = np.zeros((len(palette), 4), dtype=np.uint8)
    bgrx[:, :3] = palette[:, ::-1]
    packed_palette = bgrx.view(np.uint32).ravel()
    # Blue alone for a gray image; an alpha channel is left as copied.
    painted_channels = [0, 0] if image.ndim == 2 else [0, 0, 1, 1, 2, 2]

    def repaint(strip: RowBand) -> None:
        red, green, blue = _channels(image[strip.rows])
        cells = np.asarray(cv2.LUT(red, cell_tables[0]))
        np.bitwise_or(cells, cv2.LUT(green, cell_tables[1]), out=cells)
        np.bitwise_or(cells, cv2.LUT(blue, cell_tables[2]), out=cells)
        painted = packed_palette[np.searchsorted(occupied, cells)]
        bgrx_pixels = painted.view(np.uint8).reshape(*cells.shape, 4)
        cv2.mixChannels([bgrx_pixels], [result[strip.rows]], painted_channels)

    map_row_strips(image.shape, _REPAINT_BYTES_PER_PIXEL, repaint)
    return result


def _stretch_table(
    colours: NDArray[np.uint32],
    counts: NDArray[np.int64],
    pixel_count: int,
    black_level: int,
    white_level: int,
) -> NDArray[np.uint8]:
    """Stretch the channel range left after dropping a noise share at each end.

    Pure black and pure white pixels count towards the range at the levels given
    for them. The stretch maps level 0 to 0 and 255 to 255, so those two colours
    stay as they are.

    Args:
        colours (NDArray[np.uint32]): Distinct colours packed as 0xRRGGBB,
            ascending.
        counts (NDArray[np.int64]): Pixels of each colour.
        pixel_count (int): Pixels in the image.
        black_level (int): Level at which pure black pixels count.
        white_level (int): Level at which pure white pixels count.

    Returns:
        NDArray[np.uint8]: (256,) stretched level of every channel level.
    """
    black = int(counts[0]) if colours[0] == _BLACK else 0
    white = int(counts[-1]) if colours[-1] == _WHITE else 0
    weights = counts.astype(np.float64)
    histogram = np.stack(
        [
            np.bincount((colours >> shift) & 0xFF, weights=weights, minlength=256)
            for shift in _RGB_SHIFTS
        ]
    )
    histogram[:, 0] -= black
    histogram[:, 255] -= white
    histogram[:, black_level] += black
    histogram[:, white_level] += white
    share = histogram / pixel_count
    at_or_below = np.cumsum(share, axis=1)
    at_or_above = np.cumsum(share[:, ::-1], axis=1)[:, ::-1]
    low = int(np.flatnonzero((at_or_below >= _NOISE_SHARE).any(axis=0))[0])
    high = int(np.flatnonzero((at_or_above >= _NOISE_SHARE).any(axis=0))[-1])

    levels = np.arange(256, dtype=np.int64)
    if high <= low:
        return levels.astype(np.uint8)
    stretched = np.floor((levels - low) / (high - low) * 255 + 0.5)
    return np.clip(stretched, 0, 255).astype(np.uint8)  # npd: ok 256 levels


def to_indexed(
    image: NDArray[np.uint8], max_colours: int
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]] | None:
    """Split an image into its colours and a per-pixel index into them.

    Args:
        image (NDArray[np.uint8]): 2-D grey or (H, W, 3) BGR image.
        max_colours (int): Most colours the palette may hold, at most 256 so
            that every index fits a byte.

    Returns:
        tuple[NDArray[np.uint8], NDArray[np.uint8]] | None: The palette, grey
        levels of shape (n,) or RGB rows of shape (n, 3), sorted, and an (H, W)
        uint8 index image; None when the image has more than ``max_colours``
        colours.
    """
    if image.ndim == 2:
        levels = np.flatnonzero(np.bincount(image.ravel(), minlength=256))
        if len(levels) > max_colours:
            return None
        lookup = np.zeros(256, dtype=np.uint8)
        lookup[levels] = np.arange(len(levels), dtype=np.uint8)
        return levels.astype(np.uint8), lookup[image]
    # A photo page has thousands of colours, so a strided sample rejects it
    # before the whole page is packed.
    pixels = image.reshape(-1, 3)
    colours = np.unique(_packed_rgb(pixels[::97]))
    if len(colours) > max_colours:
        return None
    # Chunks bound the temporary arrays to a few megabytes, and the colour count
    # is checked after each one, so a page the sample let through stops early.
    indices = np.empty(len(pixels), dtype=np.uint8)
    for start in range(0, len(pixels), _CHUNK_PIXELS):
        packed = _packed_rgb(pixels[start : start + _CHUNK_PIXELS])
        found = np.searchsorted(colours, packed)
        unseen = colours[np.minimum(found, len(colours) - 1)] != packed
        if unseen.any():
            grown = np.union1d(colours, packed[unseen])
            if len(grown) > max_colours:
                return None
            # The chunks already indexed point into the old palette.
            renumber = np.searchsorted(grown, colours).astype(np.uint8)
            indices[:start] = renumber[indices[:start]]
            colours = grown
            found = np.searchsorted(colours, packed)
        indices[start : start + _CHUNK_PIXELS] = found
    indices = indices.reshape(image.shape[:2])
    rgb = np.stack(_rgb_of(colours), axis=1)
    return rgb.astype(np.uint8), indices


def _packed_rgb(bgr: NDArray[np.uint8]) -> NDArray[np.integer]:
    """Pack each BGR pixel into one integer.

    Args:
        bgr (NDArray[np.uint8]): Pixels of shape (..., 3), blue first.

    Returns:
        NDArray[np.integer]: uint32 values 0xRRGGBB, of the shape of ``bgr``
        without its last axis.
    """
    return (
        (bgr[..., 2].astype(np.uint32) << 16)
        | (bgr[..., 1].astype(np.uint32) << 8)
        | bgr[..., 0]
    )


def _hsv_saturation_value(rgb: NDArray[np.uint8]) -> tuple[NDArray, NDArray]:
    """HSV saturation and value, both from 0 to 1."""
    peak = rgb.max(axis=1).astype(np.float64)
    low = rgb.min(axis=1).astype(np.float64)
    saturation = np.divide(peak - low, peak, out=np.zeros_like(peak), where=peak > 0)
    return saturation, peak / 255.0


def _is_gray(rgb: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """True for colours with too little saturation or brightness to read as a hue."""
    saturation, value = _hsv_saturation_value(rgb)
    strength = np.maximum(
        0.0, (np.maximum(saturation, value) - _GRAY_KNEE) / (1 - _GRAY_KNEE)
    )
    return saturation * value < _GRAY_LIMIT * (strength + 1)


def _gray_lightness(rgb: NDArray[np.uint8]) -> NDArray[np.float64]:
    """HSL lightness of the gray level of each colour (11/16/5 luma), 0 to 1."""
    luma = (rgb @ np.array((11, 16, 5), dtype=np.int32)) // 32
    return luma / 255.0
