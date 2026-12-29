"""Morphology and region growing on black-and-white images (True is black)."""

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.imageproc.packed_mask import PackedMask
from scantailor.imageproc.row_bands import row_bands

_WINDOWS_STRIP_BYTES = 64 << 10
"""Bytes of a strip of rows that windows along them are combined in.

The strip and its two buffers fit in a core's L2 cache.
"""


def open_brick(
    black: NDArray[np.bool_],
    width: int,
    height: int,
    *,
    black_surroundings: bool = False,
) -> NDArray[np.bool_]:
    """Keep the black pixels covered by a ``width`` x ``height`` black rectangle.

    Args:
        black (NDArray[np.bool_]): (H, W) image, True for black.
        width (int): Rectangle width in pixels.
        height (int): Rectangle height in pixels.
        black_surroundings (bool): Treat everything outside the image as black,
            so a rectangle may extend past the border. By default the outside
            is white and the rectangle must fit inside the image.

    Returns:
        NDArray[np.bool_]: New image of the same size.
    """
    # A rectangle is named by its top left pixel. With the image extended by
    # the rectangle less one pixel, every rectangle that covers a pixel of the
    # image has a name, and the ones covering a pixel end at its own name.
    # The longer side goes first, as it is the likelier one to fit nowhere.
    sides = sorted(((width, 1), (height, 0)), reverse=True)
    fits = black
    for length, axis in sides:
        fits = all_in_windows(
            extended(fits, length - 1, length - 1, axis, black_surroundings),
            length,
            axis,
        )
        if not fits.any():
            return np.zeros_like(black)
    for length, axis in sides:
        fits = any_in_windows(fits, length, axis)
    return fits


def extended(
    mask: NDArray[np.bool_], before: int, after: int, axis: int, value: bool
) -> NDArray[np.bool_]:
    """Return a mask with pixels of one value added at both ends of an axis.

    Args:
        mask (NDArray[np.bool_]): (H, W) mask. Not modified.
        before (int): Pixels to add ahead of index 0.
        after (int): Pixels to add past the last index.
        axis (int): 0 adds rows, 1 adds columns.
        value (bool): Value of the added pixels.

    Returns:
        NDArray[np.bool_]: New mask.
    """
    shape = list(mask.shape)
    shape[axis] += before + after
    grown = np.full(shape, value, dtype=np.bool_)
    inner = [slice(None), slice(None)]
    inner[axis] = slice(before, before + mask.shape[axis])
    grown[tuple(inner)] = mask
    return grown


def all_in_windows(
    mask: NDArray[np.bool_], length: int, axis: int
) -> NDArray[np.bool_]:
    """Tell where a pixel and the ``length - 1`` after it along an axis are all True.

    Args:
        mask (NDArray[np.bool_]): (H, W) mask. Not modified.
        length (int): Pixels in a window, at least 1.
        axis (int): 0 for windows down a column, 1 for windows along a row.

    Returns:
        NDArray[np.bool_]: New mask, ``length - 1`` shorter along ``axis``:
            only the windows that lie inside ``mask``.
    """
    return _over_windows(np.bitwise_and, mask, length, axis)


def any_in_windows(
    mask: NDArray[np.bool_], length: int, axis: int
) -> NDArray[np.bool_]:
    """Tell where a pixel or one of the ``length - 1`` after it along an axis is True.

    Args:
        mask (NDArray[np.bool_]): (H, W) mask. Not modified.
        length (int): Pixels in a window, at least 1.
        axis (int): 0 for windows down a column, 1 for windows along a row.

    Returns:
        NDArray[np.bool_]: New mask, ``length - 1`` shorter along ``axis``:
            only the windows that lie inside ``mask``.
    """
    return _over_windows(np.bitwise_or, mask, length, axis)


def _over_windows(
    combine: np.ufunc, mask: NDArray[np.bool_], length: int, axis: int
) -> NDArray[np.bool_]:
    """Combine every pixel with the ``length - 1`` pixels after it along an axis.

    Two windows side by side, or overlapping, make a longer one, so the passes
    number the binary logarithm of ``length``. OpenCV's erosion costs in
    proportion to the length instead.
    """
    if length <= 1:
        return mask.copy()
    rows, cols = mask.shape
    kept = mask.shape[axis] - (length - 1)
    if kept <= 0 or mask.size == 0:
        return np.zeros((rows, max(kept, 0)) if axis else (max(kept, 0), cols), bool)
    steps = []
    covered = 1
    while covered < length:
        steps.append(min(covered, length - covered))
        covered += steps[-1]
    if not axis:
        packed = np.packbits(mask, axis=1)
        for step in steps:
            packed = combine(packed[:-step], packed[step:])
        return np.unpackbits(packed, axis=1, count=cols).view(np.bool_)

    combined = np.empty((rows, kept), dtype=np.bool_)
    strips = row_bands(rows, 0, cols, band_bytes=_WINDOWS_STRIP_BYTES)
    tallest = max(strip.stop - strip.first for strip in strips)
    passes = np.empty((2, tallest, cols), dtype=np.bool_)
    for strip in strips:
        # In the flat strip a step along a row runs on into the next row. That
        # spoils only the windows crossing the end of a row, which are dropped.
        flat = np.ascontiguousarray(mask[strip.rows]).reshape(-1)
        for index, step in enumerate(steps):
            out = passes[index % 2].reshape(-1)[: flat.size - step]
            flat = combine(flat[:-step], flat[step:], out=out)
        last = passes[(len(steps) - 1) % 2]
        combined[strip.rows] = last[: strip.stop - strip.first, :kept]
    return combined


def seed_fill(seed: NDArray[np.bool_], mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return the 8-connected components of ``mask`` that contain a ``seed`` pixel.

    Args:
        seed (NDArray[np.bool_]): Pixels to grow from; any outside ``mask`` are ignored.
        mask (NDArray[np.bool_]): Region the result is confined to.

    Returns:
        NDArray[np.bool_]: New image, a subset of ``mask``.
    """
    if mask.size == 0:
        return np.zeros(mask.shape, dtype=np.bool_)
    flooded = _flooded_from(seed, mask)
    if flooded is not None:
        return flooded
    count, labels = cv2.connectedComponents(
        mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
    )
    hit = np.zeros(count, dtype=np.bool_)
    hit[labels[seed]] = True
    hit[0] = False
    return hit[labels]


def _flooded_from(
    seed: NDArray[np.bool_], mask: NDArray[np.bool_]
) -> NDArray[np.bool_] | None:
    """Flood ``mask`` from its seeds, or give up when they lie in many components.

    A flood costs its own pixels, where labelling costs the whole image, so a
    few floods are much the cheaper. Each one starts at the first pixel of a
    run of seeds that no earlier flood reached.

    Returns:
        NDArray[np.bool_] | None: The components of ``mask`` with a seed, or
            None after :data:`_MOST_FLOODS` floods with seeds still left, or when
            the image is too long to flood.
    """
    if max(mask.shape) > _LONGEST_FLOODED_SIDE:
        return None
    seeds = seed & mask
    seeds[:, 1:] &= ~seed[:, :-1] | ~mask[:, :-1]
    waiting = np.flatnonzero(seeds)
    if waiting.size > _MOST_SEED_RUNS:
        return None
    reached = mask.astype(np.uint8, order="C")
    columns = mask.shape[1]
    for _ in range(_MOST_FLOODS):
        if waiting.size == 0:
            return reached == _FLOODED
        row, column = divmod(int(waiting[0]), columns)
        cv2.floodFill(reached, None, (column, row), _FLOODED, flags=8)
        waiting = waiting[reached.ravel()[waiting] != _FLOODED]
    return None if waiting.size else reached == _FLOODED


def touching_border(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return the 8-connected components of ``mask`` with a pixel on the border.

    Args:
        mask (NDArray[np.bool_]): (H, W) mask. Not modified.

    Returns:
        NDArray[np.bool_]: New image, a subset of ``mask``.
    """
    if mask.size == 0:
        return np.zeros(mask.shape, dtype=np.bool_)
    if max(mask.shape) + 2 > _LONGEST_FLOODED_SIDE:
        frame = np.ones(mask.shape, dtype=np.bool_)
        frame[1:-1, 1:-1] = False
        return seed_fill(frame, mask)
    # A ring around the image joins those components into one, which a single
    # flood fills for the cost of its own pixels.
    ringed = cv2.copyMakeBorder(
        mask.view(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1
    )
    cv2.floodFill(ringed, None, (0, 0), _FLOODED, flags=8)
    return ringed[1:-1, 1:-1] == _FLOODED


_FLOODED = 2
_MOST_FLOODS = 64
"""Most floods that are tried, few enough to keep their bookkeeping small."""

_MOST_SEED_RUNS = 1 << 14
"""Most runs of seeds at which floods are tried, few enough to keep their bookkeeping
small.
"""

_LONGEST_FLOODED_SIDE = np.iinfo(np.uint16).max
"""Longest side of an image that is flooded.

OpenCV's flood keeps coordinates in 16 bits and fills wrong pixels past them.
"""

_WORD_PIXELS = 64


def all_directions(pattern: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Return a :func:`hit_miss_replace` pattern as given and turned three times.

    Args:
        pattern (tuple[str, ...]): Rows of the pattern, top to bottom, of equal length.

    Returns:
        list[tuple[str, ...]]: The pattern as given, turned clockwise, upside
            down and turned counter-clockwise.
    """
    grid = np.array([list(row) for row in pattern])
    return [
        tuple("".join(row) for row in np.rot90(grid, quarter_turns))
        for quarter_turns in (0, -1, 2, 1)
    ]


def hit_miss_replace(
    black: PackedMask, patterns: Sequence[tuple[str, ...]]
) -> PackedMask:
    """Recolour the pixels hit-miss patterns mark, wherever they match.

    Each row of a pattern is a string of cells: ``X`` must be black, a space
    must be white and ``?`` may be either. ``-`` must be black and turns white
    on a match; ``+`` must be white and turns black. A match may hang over the
    edge of the image, where everything counts as white. All matches of a
    pattern are found before any pixel changes. The order of the patterns
    matters, as each works on the result of the one before.

    Args:
        black (PackedMask): Image, set where it is black. The bits that pad its
            rows must be clear, as
            :meth:`~scantailor.imageproc.packed_mask.PackedMask.of` leaves them.
        patterns (Sequence[tuple[str, ...]]): Patterns, each as its rows from
            top to bottom, of equal length.

    Returns:
        PackedMask: Image of the same size.

    Raises:
        ValueError: If a ``+`` lies outside the box around its pattern's black
            cells, or a pattern has more than 64 columns.
    """
    if any(len(pattern[0]) > _WORD_PIXELS for pattern in patterns):
        msg = f"A pattern can have at most {_WORD_PIXELS} columns"
        raise ValueError(msg)
    if not all(_blackens_only_between_black(pattern) for pattern in patterns):
        msg = "Every + must lie inside the box around the pattern's black cells"
        raise ValueError(msg)
    ink_rows = np.flatnonzero(black.bits.any(axis=1))
    ink_bytes = np.flatnonzero(black.bits.any(axis=0))
    if not patterns or ink_rows.size == 0:
        return black
    # No pattern matches without black or blackens a pixel outside the box
    # around it, so nothing changes outside the box around the ink.
    box = np.s_[ink_rows[0] : ink_rows[-1] + 1, ink_bytes[0] : ink_bytes[-1] + 1]
    ink = black.bits[box]
    height, row_bytes = ink.shape

    # A white word after each row and white rows above and below stand for the
    # outside, so cells may be read there without a bounds check.
    margin = max(len(pattern) for pattern in patterns)
    row_words = -(-row_bytes // 8)
    padded = np.zeros((height + 2 * margin, (row_words + 1) * 8), dtype=np.uint8)
    inside = np.s_[margin : margin + height, :row_bytes]
    padded[inside] = ink
    # Read big-endian, a word's highest bit is its leftmost pixel, so shifting
    # a word moves pixels along the row across its bytes.
    words = padded.view(">u8").astype(np.uint64)
    del padded
    for pattern in patterns:
        _replace_matches(words, pattern, margin)

    bits = np.zeros_like(black.bits)
    bits[box] = words.astype(">u8").view(np.uint8)[inside]
    bits.flags.writeable = False
    return PackedMask(bits, black.width)


def _blackens_only_between_black(pattern: tuple[str, ...]) -> bool:
    """Tell whether each ``+`` lies inside the box around the ``X`` and ``-`` cells.

    Args:
        pattern (tuple[str, ...]): Pattern of :func:`hit_miss_replace`.

    Returns:
        bool: True also for a pattern without ``+``.
    """
    grid = np.array([list(row) for row in pattern])
    black = np.argwhere(np.isin(grid, ["X", "-"]))
    added = np.argwhere(grid == "+")
    if added.size == 0 or black.size == 0:
        return added.size == 0
    return bool(
        (added >= black.min(axis=0)).all() and (added <= black.max(axis=0)).all()
    )


def _replace_matches(
    words: NDArray[np.uint64], pattern: tuple[str, ...], margin: int
) -> None:
    """Recolour, in place, the pixels one hit-miss pattern marks.

    Args:
        words (NDArray[np.uint64]): Image in its white margins, 64 pixels to a
            word, the leftmost in the highest bit.
        pattern (tuple[str, ...]): Pattern of :func:`hit_miss_replace`.
        margin (int): White rows above and below the image.
    """
    cells = [
        (y, x, cell)
        for y, row in enumerate(pattern)
        for x, cell in enumerate(row)
        if cell != "?"
    ]
    marked = [(y, x, cell) for y, x, cell in cells if cell in "+-"]
    if not marked:
        return
    # A match is known by the pixel under its first marked cell.
    origin_y, origin_x, origin = marked[0]
    was_black = origin == "-"
    cells = [(y - origin_y, x - origin_x, cell) for y, x, cell in cells]
    cells.sort(key=lambda c: abs(c[0]) + abs(c[1]))
    # The marked cells lie in a short line. The nearest cell of the other colour
    # in each direction ends that line, and few places on a page have a line so
    # short, so testing the ends first rules out nearly all of them.
    ends: dict[tuple[bool, bool], tuple[int, int, str]] = {}
    for y, x, cell in cells:
        if (cell in "X-") != was_black and 0 in (y, x):
            ends.setdefault((x == 0, y + x > 0), (y, x, cell))
    # The ends straight above and below need no shift, which makes them cheap
    # enough to test on every word.
    vertical = [c for c in ends.values() if c[1] == 0]
    horizontal = [c for c in ends.values() if c[1] != 0]
    others = [c for c in cells if c not in ends.values() and c[:2] != (0, 0)]

    flat = words.reshape(-1)
    stride = words.shape[1]
    first, stop = margin * stride, flat.size - margin * stride
    # One bit for each pixel, set while a match may still lie there.
    matches = flat[first:stop] if was_black else ~flat[first:stop]
    for y, _, _ in vertical:
        under = flat[first + y * stride : stop + y * stride]
        matches = matches & (~under if was_black else under)
    at = np.flatnonzero(matches != 0)
    matches = matches[at]
    at += first

    for y, x, cell in horizontal + others:
        word, bit = divmod(x, _WORD_PIXELS)
        beside = at + (y * stride + word)
        under = flat[beside]
        if bit:
            under <<= np.uint64(bit)
            under |= flat[beside + 1] >> np.uint64(_WORD_PIXELS - bit)
        matches &= under if cell in "X-" else ~under
        left = matches != 0
        at, matches = at[left], matches[left]

    for y, x, cell in marked:
        word, bit = divmod(x - origin_x, _WORD_PIXELS)
        beside = at + ((y - origin_y) * stride + word)
        _recolour(flat, beside, matches >> np.uint64(bit), cell)
        if bit:
            spill = matches << np.uint64(_WORD_PIXELS - bit)
            _recolour(flat, beside + 1, spill, cell)


def _recolour(
    flat: NDArray[np.uint64],
    at: NDArray[np.intp],
    pixels: NDArray[np.uint64],
    cell: str,
) -> None:
    """Turn pixels of some words black for ``+`` or white for ``-``, in place.

    Args:
        flat (NDArray[np.uint64]): All words of the image.
        at (NDArray[np.intp]): Indices of the words to change, each at most once.
        pixels (NDArray[np.uint64]): For each of those words, the bits to change.
        cell (str): ``+`` or ``-``.
    """
    if cell == "+":
        flat[at] |= pixels
    else:
        flat[at] &= ~pixels
