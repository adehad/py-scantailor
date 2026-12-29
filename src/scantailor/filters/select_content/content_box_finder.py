"""Content box detection on a 150 dpi gray page.

The page is binarised and the shadows along its edges are split off as garbage.
What is left is grouped into blocks of content separated by whitespace, text
lines are recognised among the blocks, and the box is finally trimmed from each
side while the area cut off is closer to garbage than to the remaining content.

All images in this module are boolean arrays where True is ink ("black").
Rectangles have inclusive right and bottom edges.
"""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import partial

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.core.debug_images import DebugImages
from scantailor.imageproc import debug_drawing as draw
from scantailor.imageproc.binarize import binarize_wolf
from scantailor.imageproc.binary_morphology import (
    all_in_windows,
    any_in_windows,
    extended,
    seed_fill,
    touching_border,
)
from scantailor.imageproc.despeckle import despeckle
from scantailor.imageproc.row_bands import RowBand, map_row_bands

from .flood import limited_flood
from .max_whitespace import WhitespaceRect, WhitespaceSearch
from .squeezed import blocks_of, longest_block_side

PROCESSING_DPI = 150
"""Resolution at which a page is searched for its content."""

_WOLF_WINDOW = 51
_WOLF_LOWER_BOUND = 50
_WOLF_COEF = 0.3

_HORIZONTAL_SHADOW_SEED = (200, 14)
_VERTICAL_SHADOW_SEED = (14, 300)
_GARBAGE_SEGMENT_LENGTH = 200

_MIN_PICTURE_THICKNESS = 150
"""Least thickness of a picture, an inch at the working resolution.

The shadow of a gutter or of a page edge is a strip.
"""

_MAX_PICTURE_ASPECT = 4
"""Greatest length of a picture, in thicknesses."""

_MAX_PICTURE_LEVEL = 0.5
"""The middle gray level of a dark picture, as a share of that of the paper."""

_NORMAL_DESPECKLE_LEVEL = 2.0

_MAX_HORIZONTAL_BLOCKS = 80
_MAX_VERTICAL_BLOCKS = 40
_MAX_EXTRA_BLOCKS = 10
_EXTRA_MIN_SIZE = 4
_BLOCK_TRIM_FRACTION = 5

_MIN_TEXT_HEIGHT = 6
_MIN_FILL_FACTOR = 0.22
_MAX_FILL_FACTOR = 0.65
_MIN_ASPECT = 0.6
_UEPS_PER_ASPECT = 0.4

_MAX_REMOVED_TO_KEPT_AREA = 0.3
_MIN_REMOVED_SIDE = 6
_MAX_EDGE_THICKNESS = min(_HORIZONTAL_SHADOW_SEED[1], _VERTICAL_SHADOW_SEED[0])
"""Thickness below which a dark strip is only the edge of the paper.

The edge leaves a strip as long as the page, but too thin to seed a shadow. Beside a
lone page number its area says nothing about what would be lost.
"""

_MIN_PRINT_CLEARANCE = 50
"""How far print such as a page number stays clear of the edges and of all garbage.

It is a third of an inch. Shadows and dirt lie beside the page edges, and the dirt
further in is a speck, shorter than :data:`_MIN_PRINT_LENGTH`.
"""

_MIN_PRINT_LENGTH = 15
"""Length a block of print must have, a tenth of an inch."""

_MIN_LINE_CLEARANCE = 15
"""Clearance that is enough for a pair of marks shaped like letters, side by side."""

_MIN_LETTER_HEIGHT = 8
"""Least height of a letter, that of digits of 6 point type.

The shape of a smaller mark says little.
"""

_MAX_STROKE_THICKNESS = 0.42
"""Greatest thickness of a letter's strokes, as a share of its height.

A speck is as thick as it is wide.
"""

_MIN_STROKE_LENGTH = 1.4
"""Least length of a letter's strokes together, in lengths of its longer side.

It is measured along an outline that counts its corners. An upright stroke is shorter.
"""

_MIN_SLANTED_LENGTH = 1.03
"""Least length of a letter's strokes without the corners, in the same unit.

A slanted scratch is as long as its longer side.
"""

_MAX_JOIN_WIDTH = 8
"""Most columns in which small letters that run together meet.

The rim of a punch hole has as little ink in more columns.
"""

_MAX_JOIN_INK = 5
"""Most ink pixels in each of the columns of :data:`_MAX_JOIN_WIDTH`."""

_MAX_LETTER_GAP = 50
"""Most columns between marks that are side by side, a third of an inch."""

_LETTERS_AT_ONCE = 32
"""Letters compared with all other marks at a time, which bounds the memory."""

_MIN_PRINT_FILL = 0.1
"""Least share of its blocks that print fills.

Print is solid ink. A pencil stroke, a faint stamp or paper texture leaves scattered
pixels that fill less.
"""

_MIN_TEXT_INFLUENCE = 0.2
_MAX_TEXT_INFLUENCE = 1.0
_TEXT_INFLUENCE_PIXELS = 5000
_INFINITE_DISTANCE = 65536.0
"""Distance reported when there is nothing to measure the distance to."""

_PEAK_BYTES_PER_PIXEL = 10
"""Temporaries per pixel of a band while peaks of the distance are sought."""

_PEAK_BAND_BYTES = 2 << 20
"""What one band may hold of these temporaries.

A 3 x 3 maximum reads one row beyond a band.
"""

_MIN_CONTENT_SIDE = 8
_MAX_NARROW_ASPECT = 4
"""Greatest height of a narrow box that may be a lone glyph, in widths.

A box narrower than :data:`_MIN_CONTENT_SIDE` may hold a page number "1", which is about
twice as tall as it is wide. Past this ratio it is a stroke of a rule or a page edge.
"""

_MAX_THIN_ASPECT = 20
_THIN_CONTENT_WIDTH = 30

_TRANSLUCENT_GRAY = ((0, 0, 0), 50)
"""Colour and opacity of the shade over the garbage in upstream's debug drawings.

As in the constants below it is BGR, with an alpha of 0 to 255.
"""

_KEPT_GREEN = ((0x57, 0xDF, 0x5F), 50)
_REMOVED_RED = ((0x1E, 0x20, 0xFF), 50)
_CONTENT_BLUE = (255, 0, 0)
_PEAK_YELLOW = (0, 255, 255)
_TEXT_GREEN = (0x62, 0xDD, 0x64)
_CONTENT_SHADE = ((0, 0, 0), 0xE0)


@dataclass(frozen=True)
class Rect:
    """Pixel rectangle with inclusive edges."""

    left: int
    """First column."""
    top: int
    """First row."""
    right: int
    """Last column."""
    bottom: int
    """Last row."""

    @property
    def width(self) -> int:
        """Return the number of columns."""
        return self.right - self.left + 1

    @property
    def height(self) -> int:
        """Return the number of rows."""
        return self.bottom - self.top + 1

    @property
    def is_empty(self) -> bool:
        """Return True when the rectangle covers no pixel."""
        return self.right < self.left or self.bottom < self.top

    @property
    def area(self) -> int:
        """Return the number of pixels covered, 0 for an empty rectangle."""
        return 0 if self.is_empty else self.width * self.height

    def window(self) -> tuple[slice, slice]:
        """Return the (rows, columns) slices selecting this rectangle."""
        return slice(self.top, self.bottom + 1), slice(self.left, self.right + 1)


_EMPTY = Rect(0, 0, -1, -1)


def find_content_rect(
    gray: NDArray[np.uint8],
    page_rect: Rect | None = None,
    dbg: DebugImages | None = None,
) -> Rect | None:
    """Find the content of a page scanned at 150 dpi.

    Args:
        gray (numpy.ndarray of numpy.uint8): 2-D gray image, dark ink on a light page.
            Not modified.
        page_rect (scantailor.filters.select_content.content_box_finder.Rect | None):
            Area of the page; everything outside it is
            treated as shadow.
        dbg (DebugImages | None): Receives each step's mask and the trimming
            decisions, under upstream's labels.

    Returns:
        scantailor.filters.select_content.content_box_finder.Rect | None:
            Box around the content in pixels of ``gray`` with one pixel
            of slack on every side, or None when no content was found.
    """
    if dbg is not None:
        dbg.add(gray, "gray150")
    ink = _binarize(gray)
    if dbg is not None:
        dbg.add(ink, "bw150")
    if page_rect is not None:
        outside = np.ones_like(ink)
        outside[page_rect.window()] = False
        ink |= outside
        del outside
    if dbg is not None:
        dbg.add(ink, "page_mask_applied")
    if not ink.any():
        return None

    garbage = _find_shadows(ink, gray, dbg)
    content = ink & ~garbage
    del ink
    if dbg is not None:
        dbg.add(content, "content")
    despeckled = _despeckle(content, dbg)
    if dbg is not None:
        dbg.add(despeckled, "despeckled")

    blocks = _content_blocks(content, despeckled, dbg)
    del despeckled
    blocks = _remove_blocks_touching_borders(blocks)
    if dbg is not None:
        dbg.add(blocks, "except_bordering")
    text_mask = _estimate_text_mask(content, blocks, dbg)
    if dbg is not None:
        dbg.add(_text_mask_visualized(content, text_mask), "textMask")
    text = text_mask & content

    rect = _bounding_box(blocks)
    vertical_garbage, horizontal_garbage = _segment_garbage(garbage)
    if dbg is not None:
        dbg.add(horizontal_garbage, "initial_hor_garbage")
        dbg.add(vertical_garbage, "initial_vert_garbage")
    garbage_by_axis = (
        _Garbage(horizontal_garbage, True),
        _Garbage(vertical_garbage, False),
    )
    rect = _trim_until_stable(content, blocks, text, rect, garbage_by_axis, dbg)
    if rect.is_empty:
        return None
    return Rect(rect.left - 1, rect.top - 1, rect.right + 1, rect.bottom + 1)


def _binarize(gray: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Return the ink of a page; pixels darker than the lower bound are always ink."""
    black_on_white = binarize_wolf(
        gray, _WOLF_WINDOW, k=_WOLF_COEF, lower_bound=_WOLF_LOWER_BOUND
    )
    return black_on_white == 0


def _open(
    image: NDArray[np.bool_],
    size: tuple[int, int],
    surroundings_are_ink: bool,
) -> NDArray[np.bool_]:
    """Open the ink by a (width, height) brick as OpenCV's ``MORPH_OPEN`` does.

    A brick counts when its anchor, the pixel at half its width and height, is
    inside the image, and it is drawn back around the same anchor. So along an
    even side the opened ink lies one pixel to the right of, or below, the
    bricks that fit.

    Args:
        image (numpy.ndarray of numpy.bool): Ink mask.
        size (tuple[int, int]): Brick width and height.
        surroundings_are_ink (bool): Whether pixels outside the image count as
            ink. When True, ink touching the border is not eaten away by it.

    Returns:
        numpy.ndarray of numpy.bool: New mask.
    """
    opened = image
    for in_windows, outside in (
        (all_in_windows, surroundings_are_ink),
        (any_in_windows, False),
    ):
        for axis, length in ((1, size[0]), (0, size[1])):
            before = length // 2
            around = extended(opened, before, length - 1 - before, axis, outside)
            opened = in_windows(around, length, axis)
    return opened


def _find_shadows(
    ink: NDArray[np.bool_],
    gray: NDArray[np.uint8],
    dbg: DebugImages | None = None,
) -> NDArray[np.bool_]:
    """Return the long dark structures of a page, which are not content."""
    horizontal_seeds = _open(ink, _HORIZONTAL_SHADOW_SEED, True)
    vertical_seeds = _open(ink, _VERTICAL_SHADOW_SEED, True)
    seeds = horizontal_seeds | vertical_seeds
    if dbg is None and not seeds.any():
        return np.zeros_like(ink)
    dilated = cv2.dilate(ink.view(np.uint8), np.ones((3, 3), np.uint8)).view(bool)
    reached = seed_fill(seeds, dilated)
    shadows = reached & ink
    if dbg is not None:
        dbg.add(horizontal_seeds, "horShadowsSeed")
        dbg.add(vertical_seeds, "verShadowsSeed")
        dbg.add(seeds, "shadowsSeed")
        dbg.add(dilated, "dilated")
        dbg.add(reached, "shadowsDilated")
        dbg.add(shadows, "shadows")
    filtered = _filter_shadows(shadows, ink, gray, dbg)
    if dbg is not None:
        dbg.add(filtered, "filtered_shadows")
    return filtered


def _filter_shadows(
    shadows: NDArray[np.bool_],
    ink: NDArray[np.bool_],
    gray: NDArray[np.uint8],
    dbg: DebugImages | None = None,
) -> NDArray[np.bool_]:
    """Give back shadows that are really pictures or white letters on black.

    Shadows touching the border of the page are genuine and always kept.
    """
    touching = touching_border(shadows)
    inner = shadows & ~touching
    if dbg is not None:
        dbg.add(inner, "non_border_shadows")
    if inner.any():
        inverse = ~inner
        outside = touching_border(inverse)
        solid = ~outside | inner
        if dbg is not None:
            dbg.add(solid, "shadows_no_holes")
        text = _estimate_text_mask(inverse, solid, dbg)
        misclassified = seed_fill(text | _pictures(solid, ink, gray), inner)
        if dbg is not None:
            dbg.add(misclassified, "misclassified_shadows")
        inner &= ~misclassified
    return inner | touching


def _pictures(
    solid: NDArray[np.bool_], ink: NDArray[np.bool_], gray: NDArray[np.uint8]
) -> NDArray[np.bool_]:
    """Mark the dark pictures, such as a photo of a night scene.

    A picture is thick, where a shadow is a strip, and most of it is dark, where
    an outline drawn around part of a page has paper inside.

    Args:
        solid (numpy.ndarray of numpy.bool): Marks away from the border, with
            their holes filled.
        ink (numpy.ndarray of numpy.bool): Ink of the whole page.
        gray (numpy.ndarray of numpy.uint8): The page.

    Returns:
        numpy.ndarray of numpy.bool: Mask of the marks that are pictures.
    """
    pictures = np.zeros_like(solid)
    thick = [(box, own) for box, own in blocks_of(solid) if _is_thick(own)]
    if thick:
        paper = np.median(gray[~ink])
        for box, own in thick:
            if np.median(gray[box][own]) < _MAX_PICTURE_LEVEL * paper:
                pictures[box] |= own
    return pictures


def _is_thick(mark: NDArray[np.bool_]) -> bool:
    """Check that a circle as wide as a picture must be fits inside a mark."""
    narrow, long = sorted(mark.shape)
    needed = max(_MIN_PICTURE_THICKNESS, long / _MAX_PICTURE_ASPECT)
    if narrow < needed:
        return False
    return 2.0 * float(_distance_to_zero(np.pad(mark, 1)).max()) >= needed


def _despeckle(
    content: NDArray[np.bool_], dbg: DebugImages | None = None
) -> NDArray[np.bool_]:
    """Remove the small components that are not near substantial ones."""
    black_on_white = (~content).view(np.uint8)
    black_on_white *= 255
    cleaned = despeckle(black_on_white, PROCESSING_DPI, _NORMAL_DESPECKLE_LEVEL, dbg)
    return cleaned == 0


def _content_blocks(
    content: NDArray[np.bool_],
    despeckled: NDArray[np.bool_],
    dbg: DebugImages | None = None,
) -> NDArray[np.bool_]:
    """Group content into blocks by cutting out the largest whitespace rectangles.

    Args:
        content (numpy.ndarray of numpy.bool): Ink without shadows.
        despeckled (numpy.ndarray of numpy.bool): ``content`` without small specks.
        dbg (DebugImages | None): Receives the blocks after each cut and trim.

    Returns:
        numpy.ndarray of numpy.bool: Mask of the blocks, each trimmed to its ink.
    """
    height, width = content.shape
    area_threshold = min(width, height)
    blocks = np.ones_like(content)

    _cut_wide_and_tall_whitespace(blocks, despeckled, area_threshold)
    if dbg is not None:
        dbg.add(blocks, "contentBlocks")
    blocks = _trim_blocks_to_content(despeckled, blocks)
    if dbg is not None:
        dbg.add(blocks, "initial_trimming")

    extra = WhitespaceSearch(content | ~blocks, 1, 1, _EXTRA_MIN_SIZE, _EXTRA_MIN_SIZE)
    _cut_whitespace(blocks, extra, _MAX_EXTRA_BLOCKS, area_threshold, None)
    if dbg is not None:
        dbg.add(blocks, "more_whitespace")
    blocks = _trim_blocks_to_content(despeckled, blocks)
    if dbg is not None:
        dbg.add(blocks, "more_trimming")
    return blocks


def _cut_wide_and_tall_whitespace(
    blocks: NDArray[np.bool_], despeckled: NDArray[np.bool_], area_threshold: int
) -> None:
    """Clear the largest wide, then the largest tall, whitespace from ``blocks``.

    Args:
        blocks (numpy.ndarray of numpy.bool): Block mask; modified.
        despeckled (numpy.ndarray of numpy.bool): Ink the rectangles must avoid.
        area_threshold (int): Rectangles with a smaller area end each search.
    """
    wide = WhitespaceSearch(despeckled, 2, 1)
    tall = wide.with_powers(1, 2)
    _cut_whitespace(blocks, wide, _MAX_HORIZONTAL_BLOCKS, area_threshold, "height")
    _cut_whitespace(blocks, tall, _MAX_VERTICAL_BLOCKS, area_threshold, "width")


def _cut_whitespace(
    blocks: NDArray[np.bool_],
    search: WhitespaceSearch,
    max_count: int,
    area_threshold: int,
    shrink: str | None,
) -> None:
    """Clear the largest whitespace rectangles from ``blocks`` in place.

    Args:
        blocks (numpy.ndarray of numpy.bool): Block mask; modified.
        search (WhitespaceSearch): Search over the ink the rectangles must
            avoid, with the quality exponents and minimum size; each cut is
            blocked in it.
        max_count (int): Most rectangles to cut.
        area_threshold (int): Rectangles with a smaller area end the search.
        shrink (str | None): "height" or "width" shrinks the obstacle added
            after each cut by a fifth of that dimension on both sides, so later
            rectangles may overlap it. None adds the whole rectangle.
    """
    for _ in range(max_count):
        found = search.largest()
        if found is None or found.area < area_threshold:
            return
        blocks[
            found.top : found.top + found.height, found.left : found.left + found.width
        ] = False
        _block_found(search, found, shrink)


def _block_found(
    search: WhitespaceSearch,
    found: WhitespaceRect,
    shrink: str | None,
) -> None:
    """Block a found rectangle, optionally shrunk along one axis, in the search."""
    top, left = found.top, found.left
    bottom = found.top + found.height
    right = found.left + found.width
    if shrink == "height":
        margin = found.height // _BLOCK_TRIM_FRACTION
        top, bottom = top + margin, bottom - margin
    elif shrink == "width":
        margin = found.width // _BLOCK_TRIM_FRACTION
        left, right = left + margin, right - margin
    search.block(top, left, bottom, right)


def _trim_blocks_to_content(
    content: NDArray[np.bool_],
    blocks: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Shrink every block to the bounding box of the content inside it.

    Blocks are the 4-connected parts of ``blocks``. A block keeps only its own
    pixels inside the box, even where another block reaches into it.
    """
    kept = np.zeros_like(blocks)
    for box, block in blocks_of(blocks):
        ink = content[box] & block
        left, top, width, height = cv2.boundingRect(ink.view(np.uint8))
        around_ink = slice(top, top + height), slice(left, left + width)
        kept[box][around_ink] |= block[around_ink]
    return kept


def _remove_blocks_touching_borders(blocks: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Remove the parts of blocks that lie close to the border and connect to it.

    A plain flood from the border could remove too much, so the flood spreads
    only a quarter of the smaller image side.
    """
    height, width = blocks.shape
    reach = min(width, height) // 4
    if reach < 2:
        return blocks
    return blocks & ~limited_flood(blocks, reach - 1)


def _bounding_box(mask: NDArray[np.bool_]) -> Rect:
    """Return the bounding box of the True pixels, or an empty rectangle."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return _EMPTY
    cols = np.flatnonzero(mask.any(axis=0))
    return Rect(int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1]))


def _distance_to_ink(
    ink: NDArray[np.bool_],
    left: bool = False,
    right: bool = False,
    top: bool = False,
    bottom: bool = False,
) -> NDArray[np.float32]:
    """Distance from every pixel to the nearest ink pixel or selected border.

    The selected borders lie one pixel outside the image.

    Returns:
        numpy.ndarray of numpy.float32: Distances; a large constant when there
            is nothing to measure to.
    """
    padded = np.zeros((ink.shape[0] + 2, ink.shape[1] + 2), dtype=bool)
    padded[1:-1, 1:-1] = ink
    padded[0, :] = top
    padded[-1, :] = bottom
    padded[:, 0] |= left
    padded[:, -1] |= right
    if not padded.any():
        return np.full(ink.shape, _INFINITE_DISTANCE, dtype=np.float32)
    return _distance_to_zero(~padded)[1:-1, 1:-1]


def _distance_to_zero(mask: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Distance from every True pixel to the nearest False one, within 2 percent."""
    distance = cv2.distanceTransform(mask.view(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
    return np.asarray(distance, dtype=np.float32)


def _ultimate_eroded_points(content: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return the peaks of the distance from every pixel to the nearest ink.

    A peak is a plateau of equal distance, connected through its 8 neighbours,
    that has no higher neighbour.
    """
    squared = _squared_distance_to_ink(content)
    if squared is None:
        return np.zeros_like(content)
    rows, columns = squared.shape
    candidates = np.zeros(squared.shape, dtype=bool)
    map_row_bands(
        rows,
        1,
        columns * _PEAK_BYTES_PER_PIXEL,
        partial(_mark_local_maxima, candidates, squared),
        band_bytes=_PEAK_BAND_BYTES,
    )
    candidates[0, :] = candidates[-1, :] = candidates[:, 0] = candidates[:, -1] = False
    # Solid ink is a plateau of distance 0 that its own edge always makes a
    # ridge, and no other plateau touches it.
    candidates &= squared > 0
    on_ridge = np.zeros(squared.shape, dtype=bool)
    map_row_bands(
        rows,
        1,
        columns * _PEAK_BYTES_PER_PIXEL,
        partial(_mark_ridges, on_ridge, candidates, squared),
        band_bytes=_PEAK_BAND_BYTES,
    )
    del squared
    count, labels = cv2.connectedComponents(candidates.view(np.uint8), connectivity=8)
    ridge = np.zeros(count, dtype=bool)
    ridge[labels[on_ridge]] = True
    # Candidates are few, and looking up every pixel's plateau costs more
    # than finding the plateaus did.
    at = np.flatnonzero(candidates)
    candidates.ravel()[at] = ~ridge[labels.ravel()[at]]
    return candidates[1:-1, 1:-1]


def _squared_distance_to_ink(content: NDArray[np.bool_]) -> NDArray[np.float32] | None:
    """Square the distance from every pixel to the nearest ink, as whole numbers.

    Returns:
        NDArray[np.float32] | None: The squares, with a border of ink one pixel
            wide around the page; None for a page without ink.
    """
    padded = np.zeros((content.shape[0] + 2, content.shape[1] + 2), dtype=bool)
    padded[1:-1, 1:-1] = content
    if not padded.any():
        return None
    np.logical_not(padded, out=padded)
    squared = _distance_to_zero(padded)
    np.square(squared, out=squared)
    return np.rint(squared, out=squared)


def _mark_local_maxima(
    maxima: NDArray[np.bool_], values: NDArray[np.float32], band: RowBand
) -> None:
    """Mark in a band of ``maxima`` the values no 8-neighbour exceeds."""
    block = values[band.padded]
    highest_around = cv2.dilate(block, np.ones((3, 3), np.uint8))
    maxima[band.rows] = (block == highest_around)[band.inside]


def _mark_ridges(
    on_ridge: NDArray[np.bool_],
    candidates: NDArray[np.bool_],
    squared: NDArray[np.float32],
    band: RowBand,
) -> None:
    """Mark in a band the candidates beside an equal-valued non-candidate.

    Such a candidate sits on a ridge, not a peak. Candidates must lie above 0:
    a 0 stands in their place among the others, which never equals one.
    """
    block = squared[band.padded]
    candidate = candidates[band.padded]
    others = np.multiply(block, ~candidate, dtype=np.float32)
    highest_other = cv2.dilate(others, np.ones((3, 3), np.uint8))
    on_ridge[band.rows] = (candidate & (highest_other == block))[band.inside]


def _split_text_lines(rows: NDArray[np.int64]) -> list[tuple[int, int]]:
    """Split a row histogram at its deep, balanced valleys.

    Args:
        rows (numpy.ndarray of numpy.int64): Ink pixels per row of a block.

    Returns:
        list[tuple[int, int]]: Inclusive row ranges, each at least as tall as the
            shortest text line.
    """
    splittable = [(0, len(rows) - 1)]
    ranges: list[tuple[int, int]] = []
    while splittable:
        first, last = splittable.pop()
        if last - first < _MIN_TEXT_HEIGHT - 1:
            continue
        segment = rows[first : last + 1]
        valley = _best_valley(segment)
        if valley is None:
            ranges.append((first, last))
        else:
            splittable.append((first, first + valley - 1))
            splittable.append((first + valley + 1, last))
    return ranges


def _best_valley(segment: NDArray[np.int64]) -> int | None:
    """Return the index of the best split row inside a histogram segment."""
    inner = segment[1:-1]
    peak_before = np.maximum.accumulate(segment)[:-2]
    peak_after = np.maximum.accumulate(segment[::-1])[::-1][2:]
    shoulder_before = peak_before - inner
    shoulder_after = peak_after - inner
    deep = inner * 3.5 <= 0.5 * (peak_before + peak_after)
    balanced = np.minimum(shoulder_before, shoulder_after) * 20 >= np.maximum(
        shoulder_before, shoulder_after
    )
    valid = deep & (shoulder_before > 0) & (shoulder_after > 0) & balanced
    if not valid.any():
        return None
    magnitude = np.where(valid, shoulder_before + shoulder_after, -1)
    return int(np.argmax(magnitude)) + 1


def _estimate_text_mask(
    content: NDArray[np.bool_],
    blocks: NDArray[np.bool_],
    dbg: DebugImages | None = None,
) -> NDArray[np.bool_]:
    """Mark the parts of blocks that look like lines of text.

    A text line is a run of rows with a moderate fill factor, as wide as it is
    tall at least, and with enough ultimate eroded points to tell it from a
    slightly skewed straight line.

    Args:
        content (numpy.ndarray of numpy.bool): Ink.
        blocks (numpy.ndarray of numpy.bool): Candidate blocks.
        dbg (DebugImages | None): Receives the ultimate eroded points drawn
            over the content and the blocks.

    Returns:
        numpy.ndarray of numpy.bool: Mask of the block rows that are text.
    """
    lines = list(_possible_text_lines(content, blocks))
    if dbg is None and not lines:
        return np.zeros_like(blocks)
    peaks = _ultimate_eroded_points(content)
    if dbg is not None:
        dbg.add(_peaks_visualized(content, blocks, peaks), "ueps")
    text = np.zeros_like(blocks)
    for window, own in lines:
        if _has_enough_peaks(blocks[window], peaks[window]):
            text[window] |= own
    return text


def _possible_text_lines(
    content: NDArray[np.bool_], blocks: NDArray[np.bool_]
) -> Iterator[tuple[tuple[slice, slice], NDArray[np.bool_]]]:
    """Yield the lines of blocks that are as full and as wide as text.

    Args:
        content (numpy.ndarray of numpy.bool): Ink.
        blocks (numpy.ndarray of numpy.bool): Candidate blocks.

    Yields:
        tuple[tuple[slice, slice], numpy.ndarray of numpy.bool]: The rows and
            columns of a line, and which pixels there are its block's own.
    """
    for (rows, columns), block in blocks_of(blocks):
        ink_rows = _pixels_per_row(content[rows, columns] & block)
        if not ink_rows.any():
            continue
        block_rows = _pixels_per_row(block)
        for first, last in _split_text_lines(ink_rows):
            line = _text_line(ink_rows, block_rows, first, last)
            if line is not None:
                top, bottom = line[0], line[1] + 1
                window = slice(rows.start + top, rows.start + bottom), columns
                # A view would keep the whole block.
                yield window, block[top:bottom].copy()


def _pixels_per_row(mask: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Count the marked pixels on each row of a mask."""
    counts = cv2.reduce(mask.view(np.uint8), 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S)
    return counts.ravel().astype(np.int64)


def _text_line(
    ink_rows: NDArray[np.int64],
    block_rows: NDArray[np.int64],
    first: int,
    last: int,
) -> tuple[int, int] | None:
    """Grow a text line from the ink centre of a row range, or reject the range.

    Returns:
        tuple[int, int] | None: First and last row of the line, or None.
    """
    weights = ink_rows[first : last + 1]
    total = int(weights.sum())
    if total == 0:
        return None
    weighted = int((weights * np.arange(first, last + 1)).sum())
    center = (weighted + total // 2) // total
    top = center - _MIN_TEXT_HEIGHT // 2
    bottom = top + _MIN_TEXT_HEIGHT - 1
    if top < first or bottom > last:
        return None

    black = int(ink_rows[top : bottom + 1].sum())
    whole = int(block_rows[top : bottom + 1].sum())
    widest = int(block_rows[top : bottom + 1].max())
    if not _MIN_FILL_FACTOR * whole <= black <= _MAX_FILL_FACTOR * whole:
        return None

    while (top > first or bottom < last) and abs(
        (center - top) - (bottom - center)
    ) <= 1:
        new_top = top - 1 if top > first else top
        new_bottom = bottom + 1 if bottom < last else bottom
        black += int(ink_rows[new_top] + ink_rows[new_bottom])
        whole += int(block_rows[new_top] + block_rows[new_bottom])
        if black < whole * _MIN_FILL_FACTOR:
            break
        widest = max(widest, int(block_rows[new_top]), int(block_rows[new_bottom]))
        top, bottom = new_top, new_bottom

    if black > whole * _MAX_FILL_FACTOR:
        return None
    if widest < (bottom - top + 1) * _MIN_ASPECT:
        return None
    return top, bottom


def _has_enough_peaks(
    line_blocks: NDArray[np.bool_],
    line_peaks: NDArray[np.bool_],
) -> bool:
    """Check that a line has as many separate peaks as its width calls for."""
    height, width = line_blocks.shape
    needed = int(_UEPS_PER_ASPECT * width / height)
    if needed == 0:
        return True
    found, _ = cv2.connectedComponents(
        (line_blocks & line_peaks).view(np.uint8), connectivity=4
    )
    return found - 1 >= needed


def _segment_garbage(
    garbage: NDArray[np.bool_],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Split garbage into the parts attached to vertical and horizontal edges.

    Long straight runs of garbage seed each class and the rest of a connected
    piece of garbage joins the nearest seed. Seeds of both kinds, and pixels
    exactly as far from both kinds, count as horizontal. Garbage that touches
    no seed belongs to both classes.

    Returns:
        tuple[numpy.ndarray of numpy.bool, numpy.ndarray of numpy.bool]:
            Vertical and horizontal
            garbage.
    """
    if not garbage.any():
        return np.zeros_like(garbage), np.zeros_like(garbage)
    horizontal = _open(garbage, (_GARBAGE_SEGMENT_LENGTH, 1), False)
    horizontal[0, :] |= garbage[0, :]
    horizontal[-1, :] |= garbage[-1, :]
    vertical = _open(garbage, (1, _GARBAGE_SEGMENT_LENGTH), False)
    vertical[:, 0] |= garbage[:, 0]
    vertical[:, -1] |= garbage[:, -1]

    reached = seed_fill(vertical | horizontal, garbage)

    vertical &= ~horizontal
    # Every seed is reached, so the box around the reached garbage holds them all.
    box = _bounding_box(reached).window()
    in_box = _distance_to_seeds(vertical[box]) < _distance_to_seeds(horizontal[box])
    nearer_vertical = np.zeros_like(garbage)
    nearer_vertical[box] = in_box
    unconnected = garbage & ~reached
    return (
        (reached & nearer_vertical) | unconnected,
        (reached & ~nearer_vertical) | unconnected,
    )


def _distance_to_seeds(seeds: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Distance from every pixel to the nearest seed, inf if there is none."""
    if not seeds.any():
        return np.full(seeds.shape, np.inf, dtype=np.float32)
    return _distance_to_zero(~seeds)


class _Garbage:
    """Garbage along one axis, and the distance of pixels to it."""

    def __init__(self, image: NDArray[np.bool_], horizontal_edges: bool) -> None:
        self.image = image.copy()
        """Boolean mask of the garbage pixels."""
        self._horizontal_edges = horizontal_edges

    def add(self, content: NDArray[np.bool_], rect: Rect) -> None:
        """Add the content inside ``rect`` to the garbage."""
        window = rect.window()
        self.image[window] |= content[window]

    def distances(self, area: Rect, reach: int | None = None) -> NDArray[np.float32]:
        """Measure from the pixels of an area to the garbage or the edges it is on.

        No pixel is further from the garbage than from the nearer of those two
        edges, and the measure never rates a pixel nearer than the rows or
        columns between them. Garbage further from ``area`` than that edge is
        therefore never the nearest, and only the page up to there is measured.

        Args:
            area (Rect): Pixels asked about.
            reach (int | None): When given, only distances below it are
                measured, and the others are only known to be at least it.

        Returns:
            numpy.ndarray of numpy.float32: Distances, of the shape of ``area``.
                They equal those measured on the whole page up to rounding.
        """
        rows, columns = self.image.shape
        across = self._horizontal_edges
        furthest = (
            min(area.bottom + 1, rows - area.top)
            if across
            else min(area.right + 1, columns - area.left)
        )
        if reach is not None:
            furthest = min(furthest, reach)
        top, left = max(area.top - furthest, 0), max(area.left - furthest, 0)
        bottom = min(area.bottom + furthest, rows - 1)
        right = min(area.right + furthest, columns - 1)
        near = _distance_to_ink(
            self.image[top : bottom + 1, left : right + 1],
            left=not across and left == 0,
            right=not across and right == columns - 1,
            top=across and top == 0,
            bottom=across and bottom == rows - 1,
        )
        return near[
            area.top - top : area.bottom + 1 - top,
            area.left - left : area.right + 1 - left,
        ]


def _trim_until_stable(
    content: NDArray[np.bool_],
    blocks: NDArray[np.bool_],
    text: NDArray[np.bool_],
    rect: Rect,
    garbage: tuple[_Garbage, _Garbage],
    dbg: DebugImages | None = None,
) -> Rect:
    """Trim each side in turn until no side changes any more.

    Args:
        content (numpy.ndarray of numpy.bool): Ink without shadows.
        blocks (numpy.ndarray of numpy.bool): Content blocks.
        text (numpy.ndarray of numpy.bool): Ink that belongs to text lines.
        rect (scantailor.filters.select_content.content_box_finder.Rect):
            Starting rectangle.
        garbage (tuple[_Garbage, _Garbage]): Horizontal and vertical garbage;
            grows while trimming.
        dbg (DebugImages | None): Receives a drawing of every trimming decision.

    Returns:
        scantailor.filters.select_content.content_box_finder.Rect:
            Trimmed rectangle, empty when nothing credible remains.
    """
    sides = {"left", "right", "top", "bottom"}
    # Trimming one side makes the others, except the opposite one, worth a retry.
    retry_after = {
        "left": ("left", "top", "bottom"),
        "right": ("right", "top", "bottom"),
        "top": ("top", "left", "right"),
        "bottom": ("bottom", "left", "right"),
    }
    while sides and not rect.is_empty:
        for side in ("left", "right", "top", "bottom"):
            if side not in sides:
                continue
            sides.discard(side)
            trimmed = _trim_side(side, content, blocks, text, rect, garbage, dbg)
            if trimmed.is_empty:
                return _EMPTY
            if trimmed != rect:
                sides.update(retry_after[side])
            rect = trimmed
        if _is_line_or_speck(rect):
            return _EMPTY
    return rect


def _is_line_or_speck(rect: Rect) -> bool:
    """Check whether a trimmed box is too small or too thin to be content.

    Both sides under :data:`_MIN_CONTENT_SIDE` make a speck. One side under it makes
    a line once the other is more than :data:`_MAX_NARROW_ASPECT` times as long, and
    a box under :data:`_THIN_CONTENT_WIDTH` wide is a vertical line once it is more
    than :data:`_MAX_THIN_ASPECT` times as tall.

    Args:
        rect (Rect): The box left after trimming, in 150 dpi pixels.

    Returns:
        bool: True when the box should be dropped and the page left without
        content.
    """
    narrow, long = sorted((rect.width, rect.height))
    if long < _MIN_CONTENT_SIDE:
        return True
    if narrow < _MIN_CONTENT_SIDE and long > narrow * _MAX_NARROW_ASPECT:
        return True
    return (
        rect.width < _THIN_CONTENT_WIDTH and rect.height > rect.width * _MAX_THIN_ASPECT
    )


def _trim_side(
    side: str,
    content: NDArray[np.bool_],
    blocks: NDArray[np.bool_],
    text: NDArray[np.bool_],
    area: Rect,
    garbage: tuple[_Garbage, _Garbage],
    dbg: DebugImages | None = None,
) -> Rect:
    """Cut whitespace and garbage-like blocks off one side of ``area``.

    Each run of blocks followed by whitespace is a candidate for removal. When
    the candidate is kept, trimming may still be retried past it.

    Args:
        side (str): "left", "right", "top" or "bottom".
        content (numpy.ndarray of numpy.bool): Ink without shadows.
        blocks (numpy.ndarray of numpy.bool): Content blocks.
        text (numpy.ndarray of numpy.bool): Ink that belongs to text lines.
        area (scantailor.filters.select_content.content_box_finder.Rect):
            Rectangle to trim.
        garbage (tuple[_Garbage, _Garbage]): Horizontal and vertical garbage. The
            kind lying along ``side`` grows by what is cut off.
        dbg (DebugImages | None): Receives a drawing of every trimming decision.

    Returns:
        scantailor.filters.select_content.content_box_finder.Rect:
            The reduced rectangle, or ``area`` when nothing could be removed.
    """
    by_columns = side in ("left", "right")
    horizontal_garbage, vertical_garbage = garbage
    along_first = (vertical_garbage, horizontal_garbage) if by_columns else garbage
    forward = side in ("left", "top")
    histogram = blocks[area.window()].sum(axis=0 if by_columns else 1)
    origin = area.left if by_columns else area.top
    size = len(histogram)

    start = 0 if forward else size - 1
    while 0 <= start < size:
        if forward:
            gap = _first_index(histogram[start:] == 0, start, size)
            after = _first_index(histogram[gap:] != 0, gap, size)
        else:
            gap = _last_index(histogram[: start + 1] == 0)
            after = _last_index(histogram[: gap + 1] != 0) if gap >= 0 else -1
        kept, removed = _split_area(area, side, origin + after, origin + gap)
        if kept.is_empty:
            return area
        if removed.is_empty:
            return kept
        result, retry = _trim(
            content, blocks, text, area, kept, removed, along_first, dbg
        )
        if not retry:
            return result
        start = after
    return area


def _first_index(condition: NDArray[np.bool_], offset: int, default: int) -> int:
    """Return the offset of the first True, or ``default`` when there is none."""
    hits = np.flatnonzero(condition)
    return offset + int(hits[0]) if hits.size else default


def _last_index(condition: NDArray[np.bool_]) -> int:
    """Return the index of the last True, or -1 when there is none."""
    hits = np.flatnonzero(condition)
    return int(hits[-1]) if hits.size else -1


def _split_area(
    area: Rect, side: str, kept_edge: int, gap_edge: int
) -> tuple[Rect, Rect]:
    """Split ``area`` at a whitespace gap into the part kept and the part removed.

    Args:
        area (scantailor.filters.select_content.content_box_finder.Rect):
            Rectangle to split.
        side (str): Side being trimmed.
        kept_edge (int): First kept row or column for left and top, last kept
            for right and bottom.
        gap_edge (int): First whitespace row or column for left and top, last
            whitespace for right and bottom.
    """
    if side == "left":
        return replace(area, left=kept_edge), replace(area, right=gap_edge - 1)
    if side == "right":
        return replace(area, right=kept_edge), replace(area, left=gap_edge + 1)
    if side == "top":
        return replace(area, top=kept_edge), replace(area, bottom=gap_edge - 1)
    return replace(area, bottom=kept_edge), replace(area, top=gap_edge + 1)


def _relative(part: slice, whole: slice) -> slice:
    """Express ``part`` of an axis relative to the start of ``whole``."""
    return slice(part.start - whole.start, part.stop - whole.start)


def _trim(
    content: NDArray[np.bool_],
    blocks: NDArray[np.bool_],
    text: NDArray[np.bool_],
    area: Rect,
    kept: Rect,
    removed: Rect,
    garbage: tuple[_Garbage, _Garbage],
    dbg: DebugImages | None = None,
) -> tuple[Rect, bool]:
    """Decide whether ``removed`` is garbage, by comparing distances.

    Pixels of removed blocks are weighed by their distance to the garbage and to
    the content that would remain; text in the removed area, and cuts across the
    short direction, shift the weights towards keeping it. Print standing clear
    of all garbage is kept however far it is from the remaining content.

    Args:
        content (numpy.ndarray of numpy.bool): Ink without shadows.
        blocks (numpy.ndarray of numpy.bool): Content blocks.
        text (numpy.ndarray of numpy.bool): Ink that belongs to text lines.
        area (scantailor.filters.select_content.content_box_finder.Rect):
            Rectangle being trimmed.
        kept (scantailor.filters.select_content.content_box_finder.Rect):
            Part of ``area`` that would remain.
        removed (scantailor.filters.select_content.content_box_finder.Rect):
            Part of ``area`` that would be cut off.
        garbage (tuple[_Garbage, _Garbage]): Garbage along the side being
            trimmed, which grows by ``removed`` when it is cut off, then the
            garbage along the other two sides.
        dbg (DebugImages | None): Receives a drawing of the decision.

    Returns:
        tuple[scantailor.filters.select_content.content_box_finder.Rect, bool]:
            The rectangle after the decision and whether trimming
            may be retried further in.
    """
    removed_window = removed.window()
    in_blocks = blocks[removed_window]
    ink = content[removed_window] & in_blocks
    too_much = removed.area > _MAX_REMOVED_TO_KEPT_AREA * kept.area
    if (
        too_much
        and removed.width >= _MIN_REMOVED_SIDE
        and removed.height >= _MIN_REMOVED_SIDE
        and not _is_edge_strip(ink)
    ):
        if dbg is not None:
            dbg.add(
                _trim_visualized(blocks, area, (removed, kept), ()), "trim_too_much"
            )
        return area, False

    if _is_print(ink, in_blocks, removed, garbage):
        if dbg is not None:
            dbg.add(_trim_visualized(blocks, area, (removed, kept), ()), "not_trimmed")
        return area, False

    along = garbage[0]
    vertical_cut = kept.top == area.top and kept.bottom == area.bottom
    bias = 0.5 if vertical_cut else 0.65
    text_pixels = int(text[removed_window].sum())
    if text_pixels == 0:
        bias = 0.4 if vertical_cut else 0.5
    else:
        total = int(content[removed_window].sum())
        total += int(along.image[removed_window].sum()) + 1
        influence = _MAX_TEXT_INFLUENCE
        if text_pixels < _TEXT_INFLUENCE_PIXELS:
            influence = _MIN_TEXT_INFLUENCE + (
                _MAX_TEXT_INFLUENCE - _MIN_TEXT_INFLUENCE
            ) * np.log(text_pixels) / np.log(_TEXT_INFLUENCE_PIXELS)
        bias += (1.0 - bias) * influence * text_pixels / total
        bias = min(max(bias, 0.0), 1.0)

    # Only ``area`` is measured: the remaining ink and the pixels asked about
    # both lie inside it, and a distance to ink does not depend on the rest.
    area_rows, area_columns = area.window()
    remaining = np.zeros((area.height, area.width), dtype=bool)
    kept_rows, kept_columns = kept.window()
    remaining[
        _relative(kept_rows, area_rows), _relative(kept_columns, area_columns)
    ] = content[kept_rows, kept_columns] & blocks[kept_rows, kept_columns]
    to_others = _distance_to_ink(remaining)

    to_garbage_sum = float(along.distances(removed)[in_blocks].sum())
    removed_rows, removed_columns = removed_window
    to_others_removed = to_others[
        _relative(removed_rows, area_rows), _relative(removed_columns, area_columns)
    ]
    to_others_sum = float(to_others_removed[in_blocks].sum())
    if to_garbage_sum * bias < to_others_sum * (1.0 - bias):
        along.add(content, removed)
        if dbg is not None:
            dbg.add(_trim_visualized(blocks, area, (kept,), (removed,)), "trimmed")
        return kept, False
    if dbg is not None:
        dbg.add(_trim_visualized(blocks, area, (removed, kept), ()), "not_trimmed")
    return area, bias < 0.85


def _is_edge_strip(ink: NDArray[np.bool_]) -> bool:
    """Check whether ink to be cut off is as long, thin and solid as a paper edge.

    Args:
        ink (numpy.ndarray of numpy.bool): Ink in the whole area to be cut off.

    Returns:
        bool: True when it is.
    """
    thickness, length = sorted(ink.shape)
    return (
        thickness < _MAX_EDGE_THICKNESS
        and length >= _GARBAGE_SEGMENT_LENGTH
        and int(np.count_nonzero(ink)) > _MAX_FILL_FACTOR * ink.size
    )


def _is_print(
    ink: NDArray[np.bool_],
    in_blocks: NDArray[np.bool_],
    removed: Rect,
    garbage: tuple[_Garbage, _Garbage],
) -> bool:
    """Check whether the blocks about to be cut off are print inside the margins.

    Args:
        ink (numpy.ndarray of numpy.bool): Ink of those blocks inside ``removed``.
        in_blocks (numpy.ndarray of numpy.bool): Block pixels inside ``removed``.
        removed (scantailor.filters.select_content.content_box_finder.Rect):
            Area that would be cut off.
        garbage (tuple[_Garbage, _Garbage]): Garbage of both kinds, which
            together measure to all four page edges.

    Returns:
        bool: True when the blocks hold solid ink and either are a line of
        letters or, further from all garbage and page edges, a long mark or a
        letter.
    """
    if np.count_nonzero(ink) < _MIN_PRINT_FILL * np.count_nonzero(in_blocks):
        return False
    clearance = min(
        float(kind.distances(removed, _MIN_PRINT_CLEARANCE)[in_blocks].min())
        for kind in garbage
    )
    if clearance < _MIN_LINE_CLEARANCE:
        return False
    if clearance < _MIN_PRINT_CLEARANCE:
        return _is_line_of_letters(ink)
    long_enough = longest_block_side(in_blocks) >= _MIN_PRINT_LENGTH
    return long_enough or bool(_find_letters(ink)[1].any())


def _is_line_of_letters(ink: NDArray[np.bool_]) -> bool:
    """Check for two letters side by side.

    Args:
        ink (numpy.ndarray of numpy.bool): The marks.

    Returns:
        bool: True when two letters, or a letter and a stroke such as an l, share
        half of their rows. Letters that touch count as two.
    """
    # Cutting the joins breaks up thin digits, so whole marks are tried first.
    joins = np.count_nonzero(ink, axis=0) <= _MAX_JOIN_INK
    return _has_neighbouring_letters(ink, _MAX_LETTER_GAP) or _has_neighbouring_letters(
        ink & ~joins, _MAX_JOIN_WIDTH
    )


def _has_neighbouring_letters(ink: NDArray[np.bool_], max_gap: int) -> bool:
    """Check for two separate marks side by side that look like letters.

    Args:
        ink (numpy.ndarray of numpy.bool): The marks.
        max_gap (int): Most columns between them.

    Returns:
        bool: True when there are two, and one of them is more than a stroke.
    """
    boxes, is_letter = _find_letters(ink)
    letters = boxes[is_letter]
    return any(
        _is_any_side_by_side(letters[first : first + _LETTERS_AT_ONCE], boxes, max_gap)
        for first in range(0, len(letters), _LETTERS_AT_ONCE)
    )


def _is_any_side_by_side(
    some: NDArray[np.int32],
    others: NDArray[np.int32],
    max_gap: int,
) -> bool:
    """Check whether a box of one group and a box of the other stand side by side.

    Args:
        some (numpy.ndarray of numpy.int32): Left, top, width and height of each
            box of a group.
        others (numpy.ndarray of numpy.int32): The same for the other group, which
            may hold the same boxes.
        max_gap (int): Most columns between the two boxes.

    Returns:
        bool: True when two boxes share half of the rows of the taller one and
        have at most ``max_gap`` columns between them.
    """
    left, top, width, height = some.T[:, :, np.newaxis]
    other_left, other_top, other_width, other_height = others.T
    gap = np.maximum(left, other_left)
    gap -= np.minimum(left + width, other_left + other_width)
    shared = np.minimum(top + height, other_top + other_height)
    shared -= np.maximum(top, other_top)
    beside = (gap >= 0) & (gap <= max_gap)
    beside &= 2 * shared >= np.maximum(height, other_height)
    return bool(beside.any())


def _find_letters(
    ink: NDArray[np.bool_],
) -> tuple[NDArray[np.int32], NDArray[np.bool_]]:
    """Find the marks as tall as a letter that are drawn with thin strokes.

    A stroke has two sides, so half of the pixels along the outline of a mark
    are the length of its strokes, and its ink over that length their thickness.

    Args:
        ink (numpy.ndarray of numpy.bool): Ink around the marks.

    Returns:
        tuple[numpy.ndarray of numpy.int32, numpy.ndarray of numpy.bool]: Left,
        top, width and height of each mark, and whether it is a letter and not
        a single stroke.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.view(np.uint8))
    labels, stats = (table.astype(np.int32, copy=False) for table in (labels, stats))
    boxes, area = stats[1:, :4], stats[1:, cv2.CC_STAT_AREA]
    height, longer = boxes[:, cv2.CC_STAT_HEIGHT], boxes[:, 2:].max(axis=1)
    with_corners, without_corners = (
        (area - _count_inside(ink, labels, count, shape)[1:]) / 2
        for shape in (cv2.MORPH_RECT, cv2.MORPH_CROSS)
    )
    thin = area < _MAX_STROKE_THICKNESS * height * without_corners
    thin &= height >= _MIN_LETTER_HEIGHT
    is_letter = with_corners >= _MIN_STROKE_LENGTH * longer
    is_letter &= without_corners >= _MIN_SLANTED_LENGTH * longer
    return boxes[thin], is_letter[thin]


def _count_inside(
    ink: NDArray[np.bool_], labels: NDArray[np.int32], count: int, shape: int
) -> NDArray[np.int64]:
    """Count the pixels of each mark that have only ink around them.

    Args:
        ink (numpy.ndarray of numpy.bool): Ink around the marks.
        labels (numpy.ndarray of numpy.int32): Number of the mark at each pixel.
        count (int): How many numbers there are.
        shape (int): ``cv2.MORPH_RECT`` to look at all eight neighbours, or
            ``cv2.MORPH_CROSS`` to leave out those at the corners.

    Returns:
        numpy.ndarray of numpy.int64: The count for each number.
    """
    inside = cv2.erode(
        ink.view(np.uint8),
        cv2.getStructuringElement(shape, (3, 3)),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.bincount(labels[inside.view(bool)], minlength=count)


def _shade(
    canvas: NDArray[np.uint8],
    where: NDArray[np.bool_] | tuple[slice, slice],
    color: tuple[tuple[int, int, int], int],
) -> None:
    """Blend one of upstream's translucent colours over part of a canvas."""
    bgr, alpha = color
    draw.tint(canvas, where, bgr, alpha / 255.0)


def _trim_visualized(
    blocks: NDArray[np.bool_],
    area: Rect,
    kept: tuple[Rect, ...],
    removed: tuple[Rect, ...],
) -> NDArray[np.uint8]:
    """Draw a trimming decision over the blocks, as upstream does.

    What lies outside ``area`` was rejected earlier and is grayed; ``kept``
    rectangles are tinted green and ``removed`` ones red.
    """
    canvas = draw.to_bgr(blocks)
    outside = np.ones(blocks.shape, dtype=bool)
    outside[area.window()] = False
    _shade(canvas, outside, _TRANSLUCENT_GRAY)
    for rect in kept:
        if not rect.is_empty:
            _shade(canvas, rect.window(), _KEPT_GREEN)
    for rect in removed:
        if not rect.is_empty:
            _shade(canvas, rect.window(), _REMOVED_RED)
    return canvas


def _peaks_visualized(
    content: NDArray[np.bool_],
    blocks: NDArray[np.bool_],
    peaks: NDArray[np.bool_],
) -> NDArray[np.uint8]:
    """Draw content in blue and the peaks inside blocks in yellow over the blocks."""
    canvas = draw.to_bgr(blocks)
    canvas[content] = _CONTENT_BLUE
    canvas[peaks & blocks] = _PEAK_YELLOW
    return canvas


def _text_mask_visualized(
    content: NDArray[np.bool_], text_mask: NDArray[np.bool_]
) -> NDArray[np.uint8]:
    """Draw the text mask light green on white, the content shaded dark over it."""
    canvas = np.full((*content.shape, 3), 255, dtype=np.uint8)
    canvas[text_mask] = _TEXT_GREEN
    _shade(canvas, content, _CONTENT_SHADE)
    return canvas
