"""Largest obstacle-free rectangle of a bilevel image."""

import copy
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .squeezed import Squeezed, squeeze

# Rows of a rectangle table: one column per rectangle, far edges exclusive.
_TOP, _LEFT, _BOTTOM, _RIGHT = range(4)
# Quality of a removed rectangle; real qualities are never negative.
_GONE = -1
# Largest side that fits a quarter of a 64-bit sort key.
_MAX_KEY_SIDE = np.iinfo(np.uint16).max
# Waiting rectangles taken at a time. Any number gives the same result, and only the
# cost moves: a block looks at every rectangle taken, and a taking at every block.
# This one costs the fewest instructions on scans of books.
_TAKEN_AT_A_TIME = 1024


class WhitespaceRect(NamedTuple):
    """An obstacle-free rectangle.

    Attributes:
        left (int): Column of the left edge.
        top (int): Row of the top edge.
        width (int): Number of columns.
        height (int): Number of rows.
    """

    left: int
    top: int
    width: int
    height: int

    @property
    def area(self) -> int:
        """Return the number of pixels covered."""
        return self.width * self.height


def _rectangle_edges(squeezed: Squeezed) -> NDArray[np.signedinteger]:
    """Find the largest rectangle each free pixel bounds from below.

    That rectangle is as high as the free run above the pixel and as wide as
    every row of the run allows, so its left edge is the largest "first free
    column" over the rows of the run, and likewise for the right edge. Each
    row follows from the one above with one maximum and one mask over all
    three edges at once: the maximum carries the run down and narrows it to
    the free span of the row, and the mask clears the edges on obstacles, so
    that a new run starts below them. Edges are stored so that both steps act
    the same way on every edge.

    A row that repeats the one above bounds the same rectangles, and so does a
    column that repeats its neighbour, so only the squeezed mask is walked.

    Args:
        squeezed (Squeezed): The obstacles, True where a rectangle may not reach.

    Returns:
        NDArray[np.signedinteger]: Array of shape (rows, 3, cols) of the
            squeezed mask holding, per pixel, the number of rows from the top
            edge to the bottom of the image, the left column, and the number of
            columns from the right edge to the right of the image, all counted
            on the full mask. Obstacles hold 0 in every channel.
    """
    obstacles = squeezed.mask
    rows, cols = obstacles.shape
    full_rows, full_cols = squeezed.row_edges[-1], squeezed.column_edges[-1]
    longest = max(full_rows, full_cols)
    dtype = np.int16 if longest < np.iinfo(np.int16).max else np.int32
    from_top = (full_rows - squeezed.row_edges[:-1]).astype(dtype)
    # Column after each column of the squeezed mask, and the columns from it on.
    after = squeezed.column_edges[1:].astype(dtype)
    from_on = (full_cols - squeezed.column_edges[:-1]).astype(dtype)
    edges = np.empty((rows, 3, cols), dtype=dtype)
    # A run that starts on a row has its top there.
    edges[:, 0] = from_top[:, None]
    # First free column of the row segment of every pixel.
    np.multiply(obstacles, after, out=edges[:, 1])
    np.maximum.accumulate(edges[:, 1], axis=1, out=edges[:, 1])
    # Columns right of the row segment, counted from the right.
    np.multiply(obstacles, from_on, out=edges[:, 2])
    from_right = edges[:, 2, ::-1]
    np.maximum.accumulate(from_right, axis=1, out=from_right)
    # (rows, 1, cols): every bit set where a pixel is free, none on obstacles.
    free = obstacles[:, None].astype(dtype)
    free -= dtype(1)
    above = np.zeros((3, cols), dtype=dtype)
    for row, free_in_row in zip(edges, free, strict=True):
        np.maximum(above, row, out=row)
        np.bitwise_and(row, free_in_row, out=row)
        above = row
    return edges


def _each_once(rectangles: NDArray[np.int32]) -> NDArray[np.int32]:
    """Drop the repeats from a rectangle table.

    A search over a page of small marks otherwise holds many times more
    rectangles than the page has, and every block multiplies them again.

    Args:
        rectangles (NDArray[np.int32]): Rectangle table.

    Returns:
        NDArray[np.int32]: The distinct rectangles, sorted by right, bottom,
            left and top side.
    """
    if rectangles.max(initial=0) > _MAX_KEY_SIDE:
        return np.unique(rectangles[::-1], axis=1)[::-1]
    # One integer per rectangle sorts and compares faster than four sides. On a
    # little-endian machine the right side is its highest part.
    sides = np.ascontiguousarray(rectangles.T, dtype=np.uint16)
    keys = np.sort(sides.view(np.uint64).ravel())
    first = np.ones(keys.size, dtype=bool)
    first[1:] = keys[1:] != keys[:-1]
    distinct = keys[first].view(np.uint16).reshape(-1, len(rectangles))
    return distinct.T.astype(np.int32, order="C")


def _maximal_rectangles(obstacles: NDArray[np.bool_]) -> NDArray[np.int32]:
    """List every maximal obstacle-free rectangle once.

    Args:
        obstacles (NDArray[np.bool_]): 2-D mask, True where a rectangle may not reach.

    Returns:
        NDArray[np.int32]: Rectangle table, one column of top, left, bottom
            and right per rectangle.
    """
    return _each_once(_named_rectangles(obstacles))


def _named_rectangles(obstacles: NDArray[np.bool_]) -> NDArray[np.int32]:
    """List every maximal obstacle-free rectangle, some more than once.

    The rectangle a free pixel bounds from below cannot grow up, left or
    right. It is maximal when it cannot grow down either: when the pixel below
    is an obstacle or bounds a rectangle of other columns. A run of pixels of
    equal height names one rectangle, so only the first pixel of each run
    counts. A rectangle is still named once by every stretch of its bottom
    edge that lies between higher runs.

    Args:
        obstacles (NDArray[np.bool_]): 2-D mask, True where a rectangle may not reach.

    Returns:
        NDArray[np.int32]: Rectangle table, one column of top, left, bottom
            and right per rectangle.
    """
    squeezed = squeeze(obstacles)
    obstacles = squeezed.mask
    cols = obstacles.shape[1]
    edges = _rectangle_edges(squeezed)
    from_top, left, after_right = edges[:, 0], edges[:, 1], edges[:, 2]
    named_here = ~obstacles
    named_here[:, 1:] &= from_top[:, 1:] != from_top[:, :-1]
    named_here[:-1] &= (
        obstacles[1:] | (left[1:] != left[:-1]) | (after_right[1:] != after_right[:-1])
    )
    at = np.flatnonzero(named_here)
    row = at // cols
    # Where the first edge of each pixel lies in ``edges``; the other two follow
    # it ``cols`` further each.
    at += 2 * cols * row
    table = np.empty((4, at.size), dtype=np.int32)
    table[_TOP] = squeezed.row_edges[-1] - edges.take(at)
    at += cols
    table[_LEFT] = edges.take(at)
    at += cols
    table[_RIGHT] = squeezed.column_edges[-1] - edges.take(at)
    table[_BOTTOM] = squeezed.row_edges[row + 1]
    return table


def _parts_beside(
    rectangles: NDArray[np.int32], top: int, left: int, bottom: int, right: int
) -> NDArray[np.int32]:
    """Cut the parts above, below, left and right of a block out of rectangles.

    A rectangle inside one of them that misses the block lies wholly on one
    side of the block, so the four parts hold every maximal rectangle the
    block leaves behind.

    Args:
        rectangles (NDArray[np.int32]): Rectangle table; every one overlaps the block.
        top (int): First row of the block.
        left (int): First column of the block.
        bottom (int): One past the last row of the block.
        right (int): One past the last column of the block.

    Returns:
        NDArray[np.int32]: Rectangle table of the parts that are not empty,
            each part once: rectangles that differ only inside the block
            leave the same parts.
    """
    above, below, before, after = (rectangles.copy() for _ in range(4))
    np.minimum(above[_BOTTOM], top, out=above[_BOTTOM])
    np.maximum(below[_TOP], bottom, out=below[_TOP])
    np.minimum(before[_RIGHT], left, out=before[_RIGHT])
    np.maximum(after[_LEFT], right, out=after[_LEFT])
    parts = np.concatenate([above, below, before, after], axis=1)
    kept = (parts[_TOP] < parts[_BOTTOM]) & (parts[_LEFT] < parts[_RIGHT])
    return _each_once(parts[:, kept])


class WhitespaceSearch:
    """Repeated largest-whitespace queries on an image that gains obstacles.

    The image is scanned once for every maximal obstacle-free rectangle. A
    block replaces the rectangles it overlaps by their parts beside it, and a
    part never rates above its rectangle. So a block only reaches the best
    rectangles; the others wait, and meet it with every block since when the
    best one no longer beats them. Results are identical to a fresh scan of
    the updated image.

    Args:
        obstacles (numpy.ndarray of numpy.bool):
            2-D mask, True where a rectangle may not
            reach. Not modified.
        width_power (int): Exponent of the width in the quality, at least 1.
        height_power (int): Exponent of the height in the quality, at least 1.
        min_width (int): Narrowest rectangle to report.
        min_height (int): Lowest rectangle to report.

    Raises:
        ValueError: If the quality of the whole image does not fit 64 bits, here
            or in ``with_powers``.
    """

    def __init__(
        self,
        obstacles: NDArray[np.bool_],
        width_power: int = 1,
        height_power: int = 1,
        min_width: int = 1,
        min_height: int = 1,
    ) -> None:
        """List the maximal rectangles of the image."""
        self._powers = (width_power, height_power)
        self._minimum = (max(1, min_width), max(1, min_height))
        self._shape = obstacles.shape
        if obstacles.size == 0:
            found = np.zeros((4, 0), dtype=np.int32)
        else:
            found = _maximal_rectangles(np.asarray(obstacles, dtype=bool))
        self._maximal = found
        self._queue(found)

    def with_powers(self, width_power: int, height_power: int) -> WhitespaceSearch:
        """Start a second search of the same image with other quality exponents.

        The new search sees the image as it was given to the constructor,
        without the blocks made on this one since, and keeps the minimum size.
        It reuses the scan, so it costs much less than a new instance.

        Args:
            width_power (int): Exponent of the width in the quality, at least 1.
            height_power (int): Exponent of the height in the quality, at least 1.

        Returns:
            WhitespaceSearch: An independent search; blocks on either one do not
                reach the other.
        """
        search = copy.copy(self)
        search._powers = (width_power, height_power)
        search._queue(self._maximal)
        return search

    def _queue(self, rectangles: NDArray[np.int32]) -> None:
        """Make the rectangles of the unblocked image wait."""
        rows, cols = self._shape
        if cols ** self._powers[0] * rows ** self._powers[1] > np.iinfo(np.int64).max:
            msg = f"Exponents {self._powers} are too large for {cols} x {rows} pixels"
            raise ValueError(msg)
        self._waiting, quality = self._rate(rectangles)
        # Columns of the rectangles still waiting, the best last.
        self._best_last = np.argsort(quality)
        self._waiting_quality = quality[self._best_last]
        self._blocks: list[tuple[int, int, int, int]] = []
        self._store(self._waiting[:, :0], self._waiting_quality[:0])

    def _rate(
        self, rectangles: NDArray[np.int32]
    ) -> tuple[NDArray[np.int32], NDArray[np.int64]]:
        """Keep the rectangles that reach the minimum size, with their qualities.

        Args:
            rectangles (NDArray[np.int32]): Rectangle table.

        Returns:
            tuple[NDArray[np.int32], NDArray[np.int64]]: The rectangles kept,
                which is the table given when it loses none, and their qualities.
        """
        width = rectangles[_RIGHT] - rectangles[_LEFT]
        height = rectangles[_BOTTOM] - rectangles[_TOP]
        quality = (
            width.astype(np.int64) ** self._powers[0]
            * height.astype(np.int64) ** self._powers[1]
        )
        kept = (width >= self._minimum[0]) & (height >= self._minimum[1])
        if kept.all():
            return rectangles, quality
        # A boolean index on the second axis costs three times as much.
        return rectangles.compress(kept, axis=1), quality.compress(kept)

    def largest(self) -> WhitespaceRect | None:
        """Return the best rectangle now, or None when none reaches the minimum.

        Among equal qualities the rectangle whose bottom edge is highest wins,
        then the one ending furthest left, then the taller one: the order in
        which a monotone stack of column heights, run along each row from the
        top, meets them.
        """
        best = self._quality[: self._used].max(initial=_GONE)
        # One that rates the same may win the tie, so it is taken as well.
        while self._waiting_quality.size and self._waiting_quality[-1] >= best:
            best = max(best, self._take_waiting())
        if best == _GONE:
            return None
        quality = self._quality[: self._used]
        tied = self._found[:, np.flatnonzero(quality == best)]
        top, left, bottom, right = (
            int(edge)
            for edge in tied[
                :, np.lexsort((tied[_TOP], tied[_RIGHT], tied[_BOTTOM]))[0]
            ]
        )
        return WhitespaceRect(left, top, right - left, bottom - top)

    def _take_waiting(self) -> np.int64:
        """Bring the best waiting rectangles up to date and add them to the others.

        Returns:
            numpy.int64: Best quality among those added, ``_GONE`` when none is left.
        """
        taken = self._waiting[:, self._best_last[-_TAKEN_AT_A_TIME:]]
        self._best_last = self._best_last[:-_TAKEN_AT_A_TIME]
        self._waiting_quality = self._waiting_quality[:-_TAKEN_AT_A_TIME]
        if self._blocks:
            blocks = np.array(self._blocks, dtype=np.int32).T
            met = (
                (taken[_TOP, :, None] < blocks[_BOTTOM])
                & (taken[_BOTTOM, :, None] > blocks[_TOP])
                & (taken[_LEFT, :, None] < blocks[_RIGHT])
                & (taken[_RIGHT, :, None] > blocks[_LEFT])
            ).any(axis=0)
            # Parts lie inside their rectangle, so no other block reaches them.
            for index in np.flatnonzero(met).tolist():
                top, left, bottom, right = self._blocks[index]
                hit = _overlapping(taken, top, left, bottom, right)
                taken = np.concatenate(
                    [
                        taken[:, ~hit],
                        _parts_beside(taken[:, hit], top, left, bottom, right),
                    ],
                    axis=1,
                )
        taken, quality = self._rate(taken)
        self._append(taken, quality)
        return quality.max(initial=_GONE)

    def block(self, top: int, left: int, bottom: int, right: int) -> None:
        """Make rows ``top:bottom`` and columns ``left:right`` an obstacle.

        Args:
            top (int): First row.
            left (int): First column.
            bottom (int): One past the last row.
            right (int): One past the last column.
        """
        rows, cols = self._shape
        top, left = max(top, 0), max(left, 0)
        bottom, right = min(bottom, rows), min(right, cols)
        self._blocks.append((top, left, bottom, right))
        found = self._found[:, : self._used]
        hit = np.flatnonzero(
            _overlapping(found, top, left, bottom, right)
            & (self._quality[: self._used] != _GONE)
        )
        if hit.size == 0:
            return
        parts, quality = self._rate(
            _parts_beside(found[:, hit], top, left, bottom, right)
        )
        self._quality[hit] = _GONE
        self._append(parts, quality)

    def _store(self, rectangles: NDArray[np.int32], quality: NDArray[np.int64]) -> None:
        """Hold rectangles in tables with a quarter as much room again to add more.

        Args:
            rectangles (NDArray[np.int32]): Rectangle table.
            quality (NDArray[np.int64]): Their qualities.
        """
        capacity = quality.size + quality.size // 4 + 64
        self._found = np.zeros((4, capacity), dtype=np.int32)
        self._found[:, : quality.size] = rectangles
        self._quality = np.full(capacity, _GONE, dtype=np.int64)
        self._quality[: quality.size] = quality
        self._used = quality.size

    def _append(
        self, rectangles: NDArray[np.int32], quality: NDArray[np.int64]
    ) -> None:
        """Add rectangles after the others, dropping removed ones when room runs out.

        Removed rectangles stay in place with a quality that never wins, so a
        block does not copy the whole table each time.

        Args:
            rectangles (NDArray[np.int32]): Rectangle table to add.
            quality (NDArray[np.int64]): Their qualities.
        """
        end = self._used + quality.size
        if end > self._quality.size:
            used = slice(0, self._used)
            kept = self._quality[used] != _GONE
            self._store(
                np.concatenate([self._found[:, used][:, kept], rectangles], axis=1),
                np.concatenate([self._quality[used][kept], quality]),
            )
            return
        self._found[:, self._used : end] = rectangles
        self._quality[self._used : end] = quality
        self._used = end


def _overlapping(
    rectangles: NDArray[np.int32], top: int, left: int, bottom: int, right: int
) -> NDArray[np.bool_]:
    """Tell which rectangles of a table share a pixel with a block."""
    return (
        (rectangles[_TOP] < bottom)
        & (rectangles[_BOTTOM] > top)
        & (rectangles[_LEFT] < right)
        & (rectangles[_RIGHT] > left)
    )


def largest_whitespace(
    obstacles: NDArray[np.bool_],
    width_power: int = 1,
    height_power: int = 1,
    min_width: int = 1,
    min_height: int = 1,
) -> WhitespaceRect | None:
    """Find the obstacle-free rectangle of highest quality.

    The quality of a rectangle is ``width ** width_power * height ** height_power``,
    so ``(1, 1)`` prefers area, ``(2, 1)`` wide rectangles and ``(1, 2)`` tall ones.

    Args:
        obstacles (numpy.ndarray of numpy.bool):
            2-D mask, True where a rectangle may not
            reach. Not modified.
        width_power (int): Exponent of the width in the quality, at least 1.
        height_power (int): Exponent of the height in the quality, at least 1.
        min_width (int): Narrowest rectangle to report.
        min_height (int): Lowest rectangle to report.

    Returns:
        WhitespaceRect | None: The best rectangle, or None when no obstacle-free
            rectangle reaches the minimum size.
    """
    return WhitespaceSearch(
        obstacles, width_power, height_power, min_width, min_height
    ).largest()
