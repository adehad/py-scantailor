"""Masks held without the rows and columns that repeat the one before.

Whitespace and blocks of content are a few rectangles, so most rows of their
masks equal the row above and most columns the column to the left. Whatever
only asks which pixels touch, such as connected components or maximal
rectangles, gives the same answer on the squeezed mask, for a fraction of the
pixels.
"""

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Squeezed:
    """A mask with each run of equal rows, and of equal columns, held once.

    Attributes:
        mask (numpy.ndarray of numpy.bool): One row for each run of equal rows
            and one column for each run of equal columns.
        row_edges (numpy.ndarray of numpy.int64): First row of each run, then
            the number of rows of the full mask.
        column_edges (numpy.ndarray of numpy.int64): First column of each run,
            then the number of columns of the full mask.
    """

    mask: NDArray[np.bool_]
    row_edges: NDArray[np.intp]
    column_edges: NDArray[np.intp]

    @cached_property
    def row_of(self) -> NDArray[np.intp]:
        """Row of ``mask`` that holds each row of the full mask."""
        return np.repeat(np.arange(len(self.mask)), np.diff(self.row_edges))

    @cached_property
    def column_of(self) -> NDArray[np.intp]:
        """Column of ``mask`` that holds each column of the full mask."""
        return np.repeat(np.arange(self.mask.shape[1]), np.diff(self.column_edges))


def squeeze(mask: NDArray[np.bool_]) -> Squeezed:
    """Drop every row and column of a mask that equals the one before it.

    Args:
        mask (numpy.ndarray of numpy.bool): 2-D mask with at least one pixel. Not
            modified.

    Returns:
        Squeezed: The rows and columns left, and where each began.
    """
    rows, columns = mask.shape
    first_rows = _run_starts((mask[1:] != mask[:-1]).any(axis=1))
    wide = mask[first_rows]
    first_columns = _run_starts((wide[:, 1:] != wide[:, :-1]).any(axis=0))
    return Squeezed(
        np.ascontiguousarray(wide[:, first_columns]),
        np.append(first_rows, rows),
        np.append(first_columns, columns),
    )


def _run_starts(differs_from_previous: NDArray[np.bool_]) -> NDArray[np.intp]:
    """Return index 0 and every index whose line differs from the one before."""
    return np.concatenate([[0], np.flatnonzero(differs_from_previous) + 1])


class Blocks:
    """The 4-connected blocks of a mask, numbered from 1 as OpenCV numbers them.

    Attributes:
        count (int): Number of blocks, plus one for the background.
        boxes (numpy.ndarray of numpy.int64): Left, top, width and height of
            each block in pixels, one row per number; row 0 is unused.
    """

    def __init__(self, mask: NDArray[np.bool_]) -> None:
        """Label the blocks of ``mask``, which has at least one pixel."""
        self._squeezed = squeeze(mask)
        # The statistics alone cost 40 instructions a pixel of a full page.
        self.count, labels, stats, _ = cv2.connectedComponentsWithStats(
            self._squeezed.mask.view(np.uint8), connectivity=4
        )
        self._labels: NDArray[np.int32] = np.asarray(labels, dtype=np.int32)
        # A mask without background gives the background no box.
        stats[0] = 0
        self._rows = stats[:, [cv2.CC_STAT_TOP, cv2.CC_STAT_HEIGHT]].astype(np.intp)
        left, width = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_WIDTH]
        top, height = self._rows.T
        rows, columns = self._squeezed.row_edges, self._squeezed.column_edges
        self.boxes = np.stack(
            [
                columns[left],
                rows[top],
                columns[left + width] - columns[left],
                rows[top + height] - rows[top],
            ],
            axis=1,
        )

    def of(
        self, row: NDArray[np.integer], column: NDArray[np.integer]
    ) -> NDArray[np.int32]:
        """Return the block of each given pixel, 0 for a pixel in none."""
        squeezed = self._squeezed
        return self._labels[squeezed.row_of[row], squeezed.column_of[column]]

    def window(self, rows: slice, columns: slice) -> NDArray[np.int32]:
        """Return the block of every pixel of a window of the mask.

        Args:
            rows (slice): Rows of the window, with a start and a stop.
            columns (slice): Columns of the window, with a start and a stop.

        Returns:
            NDArray[np.int32]: New array of the window's shape.
        """
        squeezed = self._squeezed
        held_rows, heights = _held(squeezed.row_edges, squeezed.row_of, rows)
        held_columns, widths = _held(squeezed.column_edges, squeezed.column_of, columns)
        # Repeating whole rows and columns is a copy; indexing each pixel is not.
        wide = np.repeat(self._labels[held_rows, held_columns], widths, axis=1)
        return np.repeat(wide, heights, axis=0)

    def pixels_per_row(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Count the pixels of every block on each row of its box.

        Returns:
            tuple[NDArray[np.int64], NDArray[np.int64]]: The counts, block
                after block and each from its top row down, and where each
                block's rows start in them, ending with the total.
        """
        squeezed = self._squeezed
        top, height = self._rows.T
        start = np.concatenate([[0], np.cumsum(height)])
        # One count for each squeezed row of each block, then once per pixel row.
        owner = np.repeat(np.arange(self.count), height)
        squeezed_row = np.arange(owner.size) - start[owner] + top[owner]
        cell_row, cell_column = np.nonzero(self._labels)
        block = self._labels[cell_row, cell_column]
        counts = np.bincount(
            start[block] + cell_row - top[block],
            weights=np.diff(squeezed.column_edges)[cell_column],
            minlength=owner.size,
        )
        pixel_rows = np.diff(squeezed.row_edges)[squeezed_row]
        heights = self.boxes[:, 3]
        return (
            np.repeat(counts, pixel_rows).astype(np.int64),
            np.concatenate([[0], np.cumsum(heights)]),
        )


def _held(
    edges: NDArray[np.intp], held_in: NDArray[np.intp], wanted: slice
) -> tuple[slice, NDArray[np.intp]]:
    """Find the squeezed lines that hold a stretch of full lines.

    Args:
        edges (NDArray[np.intp]): First full line of each squeezed line, then
            the number of full lines.
        held_in (NDArray[np.intp]): Squeezed line of each full line.
        wanted (slice): Full lines, with a start and a stop.

    Returns:
        tuple[slice, NDArray[np.intp]]: The squeezed lines, and how many of
            the wanted lines each holds.
    """
    if wanted.stop <= wanted.start:
        return slice(0, 0), np.empty(0, dtype=np.intp)
    held = slice(held_in[wanted.start], held_in[wanted.stop - 1] + 1)
    bounds = np.clip(edges[held.start : held.stop + 1], wanted.start, wanted.stop)
    return held, np.diff(bounds)
