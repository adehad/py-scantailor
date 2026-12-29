"""Connected components of a bilevel image, held as runs of ink.

A label image takes four bytes for every pixel of the page, paper included. The
runs of ink in each row say the same, and a page of text at 600 dpi has one run
to about 200 pixels. On a page dense with runs, such as a fine halftone, they
would take more than the label image, so such a page gets one from OpenCV.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.imageproc.row_bands import row_bands

_LEAST_PIXELS_PER_RUN = 16
"""Pixels per run of ink from which on runs are joined instead of labelling an image.

Joining runs takes about 60 to 80 bytes and up to 1400 instructions a run, a label image
about 7 bytes and 36 to 50 instructions a pixel. At this limit runs still take clearly
less memory, though up to twice the instructions.
"""

_STRIP_BYTES = 1 << 18
"""Bytes of packed rows while the runs of a strip are found.

Listing the runs of a strip full of them takes about 90 times as much for a moment.
"""


def ink_components(binary: NDArray[np.uint8]) -> InkComponents:
    """Find the 8-connected components of the ink of an image.

    Args:
        binary (NDArray[np.uint8]): 2-D bilevel image, 0 is ink and any other
            value is background. Not modified.

    Returns:
        InkComponents: The components, numbered from 0 in no particular order.
    """
    runs = _find_runs(binary, binary.size // _LEAST_PIXELS_PER_RUN)
    return _LabelImage(binary) if runs is None else _Runs(*runs, binary.shape[1] + 1)


class _LabelImage:
    """Components as one int32 label per pixel."""

    def __init__(self, binary: NDArray[np.uint8]) -> None:
        # The centroids, 16 bytes a component, are not held.
        _, labels, stats = cv2.connectedComponentsWithStats(
            (binary == 0).view(np.uint8), connectivity=8
        )[:3]
        self._labels = np.asarray(labels, dtype=np.int32)
        self.boxes = np.asarray(stats[1:, : cv2.CC_STAT_AREA], dtype=np.int32)
        """An int32 array of left, top, width and height, one row per component."""
        self.pixels = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
        """A float64 array of the ink pixels of each component."""

    def spread[T: np.generic](
        self, values: NDArray[T], rows: slice, cols: slice
    ) -> NDArray[T]:
        """Give every ink pixel of a window the value of its component.

        Args:
            values (NDArray[T]): One value per component.
            rows (slice): Rows of the window, with a start and a stop.
            cols (slice): Columns of the window, with a start and a stop.

        Returns:
            NDArray[T]: One value per ink pixel, in row-major order.
        """
        labels = self._labels[rows, cols]
        return values[labels[labels > 0] - 1]

    def at(self, pixels: NDArray[np.intp]) -> NDArray[np.intp]:
        """Give the component of each of some ink pixels.

        Args:
            pixels (NDArray[np.intp]): Index of each pixel into the flat image.

        Returns:
            NDArray[np.intp]: The component of each pixel.
        """
        return self._labels.ravel()[pixels].astype(np.intp) - 1


class _Runs:
    """:class:`_LabelImage` as runs of ink, each with the number of its component.

    A run is held as its first column and the column after its last, both as
    ``row * stride + column``. The stride is one more than the image width, so the
    end of a row and the start of the next stay apart.
    """

    def __init__(
        self,
        starts: NDArray[np.int32 | np.int64],
        stops: NDArray[np.int32 | np.int64],
        stride: int,
    ) -> None:
        self._starts, self._stops, self._stride = starts, stops, stride
        self._component, count = _joined(self._starts, self._stops, stride)
        self.pixels = np.bincount(
            self._component, weights=self._stops - self._starts, minlength=count
        )
        self.boxes = self._bounding_boxes(count)

    def _bounding_boxes(self, count: int) -> NDArray[np.int32]:
        row, left = (
            part.astype(np.int32) for part in np.divmod(self._starts, self._stride)
        )
        lengths = (self._stops - self._starts).astype(np.int32)
        near = np.full((2, count), np.iinfo(np.int32).max, dtype=np.int32)
        far = np.zeros((2, count), dtype=np.int32)
        np.minimum.at(near[0], self._component, left)
        np.minimum.at(near[1], self._component, row)
        np.maximum.at(far[0], self._component, left + lengths)
        np.maximum.at(far[1], self._component, row + 1)
        return np.concatenate([near, far - near]).T

    def spread[T: np.generic](
        self, values: NDArray[T], rows: slice, cols: slice
    ) -> NDArray[T]:
        """Give every ink pixel of a window the value of its component."""
        # Bounds of another dtype would make NumPy convert all the runs.
        bounds = np.array([rows.start, rows.stop]) * self._stride
        runs = slice(*np.searchsorted(self._starts, bounds.astype(self._starts.dtype)))
        starts = self._starts[runs]
        lengths = self._stops[runs] - starts
        if cols.stop - cols.start < self._stride - 1:
            left = starts % self._stride
            lengths += left
            np.minimum(lengths, cols.stop, out=lengths)
            lengths -= np.maximum(left, cols.start)
            np.maximum(lengths, 0, out=lengths)
        return np.repeat(values[self._component[runs]], lengths)

    def at(self, pixels: NDArray[np.intp]) -> NDArray[np.intp]:
        """Give the component of each of some ink pixels; see :meth:`_LabelImage.at`."""
        row, column = np.divmod(pixels, self._stride - 1)
        place = (row * self._stride + column).astype(self._starts.dtype)
        run = np.searchsorted(self._starts, place, side="right") - 1
        return self._component[run].astype(np.intp)


type InkComponents = _LabelImage | _Runs


def _find_runs(
    binary: NDArray[np.uint8], most_runs: int
) -> tuple[NDArray[np.int32 | np.int64], NDArray[np.int32 | np.int64]] | None:
    """List where each run of ink starts and stops, or None for too many runs."""
    height, width = binary.shape
    stride = width + 1
    index_type = (
        np.int32 if (height + 1) * stride <= np.iinfo(np.int32).max else np.int64
    )
    # Whole 64-bit words, with room for the column after the last.
    row_bytes = (stride + 63) // 64 * 8
    row_bits = 8 * row_bytes

    found: list[NDArray[np.int32 | np.int64]] = [np.empty(0, dtype=index_type)]
    room = 2 * most_runs
    for strip in row_bands(height, 0, 3 * row_bytes, band_bytes=_STRIP_BYTES):
        # A bit is set where there is paper, as there is past both ends of a row.
        bits = np.packbits(binary[strip.rows], axis=1)
        padded = np.full((len(bits), row_bytes), 0xFF, dtype=np.uint8)
        padded[:, : bits.shape[1]] = bits
        padded[:, width // 8] |= np.uint8(0xFF >> width % 8)
        # Read big-endian, a word's highest bit is its leftmost pixel.
        paper = padded.view(">u8").astype(np.uint64)
        left = paper >> np.uint64(1)
        left[:, 0] |= np.uint64(1 << 63)
        left[:, 1:] |= paper[:, :-1] << np.uint64(63)
        changes = np.bitwise_xor(paper, left, out=left).ravel()
        # Counted before they are listed, which takes over 30 bytes a change.
        room -= int(np.bitwise_count(changes).sum(dtype=np.int64))
        if room < 0:
            return None
        # Few words hold a change, and only those are searched bit by bit.
        changed = np.flatnonzero(changes != 0)
        in_words = np.unpackbits(changes[changed].astype(">u8").view(np.uint8))
        bit = np.flatnonzero(in_words.view(np.bool_))
        edges = changed[bit >> 6] * 64 + (bit & 63)
        # From places in the padded rows to ``row * stride + column``.
        edges -= edges // row_bits * (row_bits - stride)
        edges += strip.first * stride
        found.append(edges.astype(index_type))
    edges = np.concatenate(found)
    return edges[::2].copy(), edges[1::2].copy()


def _joined(
    starts: NDArray[np.int32 | np.int64],
    stops: NDArray[np.int32 | np.int64],
    stride: int,
) -> tuple[NDArray[np.int32], int]:
    """Number the components that runs touching at a side or corner make up.

    Args:
        starts (NDArray[np.int32 | np.int64]): First column of each run, in order.
        stops (NDArray[np.int32 | np.int64]): Column after the last of each run.
        stride (int): Distance from a column to the same one a row below.

    Returns:
        tuple[NDArray[np.int32], int]: The component of each run, and their count.
    """
    # The runs above that a run touches follow each other in the list, and end
    # before the run itself, so ``first + 1`` is still in it.
    reach = stops - stride
    first = np.searchsorted(stops, starts - stride)
    touches = starts[first] <= reach
    forks = np.flatnonzero(touches)
    forks = forks[starts[first[forks] + 1] <= reach[forks]]
    # Hanging each run from the first one it touches settles all but the forks,
    # the few runs where strokes meet.
    above = np.arange(starts.size)
    np.copyto(above, first, where=touches)
    tree, trees = _numbered(_roots(above))
    del above

    # Each fork joins its tree to those of the second to the last run it touches.
    second = first[forks] + 1
    others = np.searchsorted(starts, reach[forks], side="right") - second
    del first, reach
    a = np.repeat(tree[forks], others)
    ends = np.cumsum(others)
    b = tree[np.repeat(second - (ends - others), others) + np.arange(a.size)]

    root = np.arange(trees)
    while (apart := a != b).any():
        a, b = a[apart], b[apart]
        np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
        root = _roots(root)
        a, b = root[a], root[b]
    component, count = _numbered(root)
    return component[tree].astype(np.int32), count


def _roots(parent: NDArray[np.intp]) -> NDArray[np.intp]:
    """Follow every entry to the end of its chain; an end is its own parent."""
    while True:
        further = parent[parent]
        if np.array_equal(further, parent):
            return parent
        parent = further


def _numbered(root: NDArray[np.intp]) -> tuple[NDArray[np.intp], int]:
    """Number the roots from 0; return each entry's number and the count."""
    number = np.cumsum(root == np.arange(root.size), dtype=np.intp)
    count = int(number[-1]) if number.size else 0
    return number[root] - 1, count
