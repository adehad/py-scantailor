"""Morphology and region growing on black-and-white images (True is black)."""

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from scantailor.imageproc.packed_mask import PackedMask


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
    kernel = np.ones((height, width), dtype=np.uint8)
    erode_anchor = (width >> 1, height >> 1)
    # Opening does not depend on where the rectangle's origin sits, provided the
    # dilation uses the mirrored origin.
    dilate_anchor = (width - 1 - erode_anchor[0], height - 1 - erode_anchor[1])
    fill = 1 if black_surroundings else 0
    margin_x = 2 * width if black_surroundings else 0
    margin_y = 2 * height if black_surroundings else 0

    work = black.astype(np.uint8)
    if black_surroundings:
        work = cv2.copyMakeBorder(
            work,
            margin_y,
            margin_y,
            margin_x,
            margin_x,
            cv2.BORDER_CONSTANT,
            value=fill,
        )
    eroded = cv2.erode(
        work,
        kernel,
        anchor=erode_anchor,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=fill,
    )
    opened = cv2.dilate(
        eroded,
        kernel,
        anchor=dilate_anchor,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=fill,
    )
    if black_surroundings:
        h, w = black.shape
        opened = opened[margin_y : margin_y + h, margin_x : margin_x + w]
    return opened.astype(np.bool_)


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
    count, labels = cv2.connectedComponents(
        mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
    )
    hit = np.zeros(count, dtype=np.bool_)
    hit[labels[seed & mask]] = True
    hit[0] = False
    return hit[labels]


_WORD_PIXELS = 64


def all_directions(pattern: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Return a ``hit_miss_replace`` pattern as given and turned three times.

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
            rows must be clear, as ``PackedMask.of`` leaves them.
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
        pattern (tuple[str, ...]): Pattern of ``hit_miss_replace``.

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
        pattern (tuple[str, ...]): Pattern of ``hit_miss_replace``.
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
