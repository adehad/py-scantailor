"""Masks held without the rows and columns that repeat the one before.

Whitespace and blocks of content are a few rectangles, so most rows of their
masks equal the row above and most columns the column to the left. Whatever
only asks which pixels touch, such as connected components or maximal
rectangles, gives the same answer on the squeezed mask, for a fraction of the
pixels.
"""

from collections.abc import Iterator
from dataclasses import dataclass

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


def blocks_of(
    mask: NDArray[np.bool_],
) -> Iterator[tuple[tuple[slice, slice], NDArray[np.bool_]]]:
    """Yield the 4-connected blocks of a mask one by one.

    Args:
        mask (numpy.ndarray of numpy.bool): 2-D mask with at least one pixel. Not
            modified.

    Yields:
        tuple[tuple[slice, slice], numpy.ndarray of numpy.bool]: The rows and
            columns of the box around a block, and which pixels of the box are
            the block's own. Another block may reach into the box.
    """
    squeezed, labels, boxes = _labelled(mask)
    row_edges, column_edges = squeezed.row_edges, squeezed.column_edges
    for label, (left, top, width, height) in enumerate(boxes.tolist(), start=1):
        right, bottom = left + width, top + height
        own = labels[top:bottom, left:right] == label
        # Repeating whole rows and columns is a copy; indexing each pixel is not.
        own = np.repeat(own, np.diff(column_edges[left : right + 1]), axis=1)
        own = np.repeat(own, np.diff(row_edges[top : bottom + 1]), axis=0)
        rows = slice(int(row_edges[top]), int(row_edges[bottom]))
        columns = slice(int(column_edges[left]), int(column_edges[right]))
        yield (rows, columns), own


def longest_block_side(mask: NDArray[np.bool_]) -> int:
    """Measure the longest side of the boxes around the blocks of a mask.

    Args:
        mask (numpy.ndarray of numpy.bool): 2-D mask with at least one pixel. Not
            modified.

    Returns:
        int: Width or height in pixels, 0 when there is no block.
    """
    squeezed, _, boxes = _labelled(mask)
    left, top, width, height = boxes.T
    widths = squeezed.column_edges[left + width] - squeezed.column_edges[left]
    heights = squeezed.row_edges[top + height] - squeezed.row_edges[top]
    return int(np.maximum(widths, heights).max(initial=0))


def _labelled(
    mask: NDArray[np.bool_],
) -> tuple[Squeezed, NDArray[np.int32], NDArray[np.int32]]:
    """Number the 4-connected blocks of a mask from 1 on its squeezed mask.

    Args:
        mask (numpy.ndarray of numpy.bool): 2-D mask with at least one pixel. Not
            modified.

    Returns:
        tuple[Squeezed, NDArray[np.int32], NDArray[np.int32]]: The squeezed mask,
            the number of the block at each of its pixels, and the left, top, width
            and height there of each block, block 1 first.
    """
    squeezed = squeeze(mask)
    # The statistics alone cost 40 instructions a pixel of a full page.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        squeezed.mask.view(np.uint8), connectivity=4
    )
    return (
        squeezed,
        np.asarray(labels, dtype=np.int32),
        np.asarray(stats[1:, : cv2.CC_STAT_AREA], dtype=np.int32),
    )
