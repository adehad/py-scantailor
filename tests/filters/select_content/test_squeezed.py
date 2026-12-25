"""Tests for masks squeezed to their distinct rows and columns."""

import cv2
import numpy as np
import pytest

from scantailor.filters.select_content.squeezed import (
    blocks_of,
    longest_block_side,
    squeeze,
)


def _rectangles(seed: int, shape: tuple[int, int] = (70, 90)) -> np.ndarray:
    """Return a mask of random rectangles, some touching and some apart."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=bool)
    for _ in range(12):
        top, left = (int(rng.integers(0, side - 3)) for side in shape)
        mask[
            top : top + int(rng.integers(1, 25)), left : left + int(rng.integers(1, 30))
        ] = True
    return mask


def test_repeating_the_squeezed_rows_and_columns_gives_the_mask_back():
    mask = _rectangles(0)
    squeezed = squeeze(mask)
    assert squeezed.mask.size < mask.size
    tall = np.repeat(squeezed.mask, np.diff(squeezed.row_edges), axis=0)
    full = np.repeat(tall, np.diff(squeezed.column_edges), axis=1)
    assert np.array_equal(full, mask)


def test_a_mask_of_one_value_squeezes_to_one_pixel():
    squeezed = squeeze(np.ones((5, 9), dtype=bool))
    assert squeezed.mask.tolist() == [[True]]
    assert squeezed.row_edges.tolist() == [0, 5]
    assert squeezed.column_edges.tolist() == [0, 9]


@pytest.mark.parametrize(
    "mask",
    [
        _rectangles(1),
        _rectangles(5),
        np.random.default_rng(2).random((9, 11)) < 0.5,
        np.zeros((4, 6), dtype=bool),
        np.ones((4, 6), dtype=bool),
        np.ones((1, 1), dtype=bool),
    ],
    ids=["rectangles", "more rectangles", "specks", "empty", "full", "one pixel"],
)
def test_blocks_are_the_4_connected_components_opencv_finds(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.view(np.uint8), connectivity=4
    )
    found = list(blocks_of(mask))
    assert len(found) == count - 1
    for label, (box, own) in enumerate(found, start=1):
        left, top, width, height, _ = stats[label].tolist()
        assert box == (slice(top, top + height), slice(left, left + width))
        assert np.array_equal(own, labels[box] == label)
    assert longest_block_side(mask) == stats[1:, 2:4].max(initial=0)
