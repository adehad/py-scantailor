"""Tests for masks squeezed to their distinct rows and columns."""

import cv2
import numpy as np

from scantailor.filters.select_content.squeezed import Blocks, squeeze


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


def test_squeezed_mask_gives_back_every_pixel_through_its_row_and_column():
    mask = _rectangles(0)
    squeezed = squeeze(mask)
    assert squeezed.mask.size < mask.size
    assert np.array_equal(
        squeezed.mask[np.ix_(squeezed.row_of, squeezed.column_of)], mask
    )


def test_a_mask_of_one_value_squeezes_to_one_pixel():
    squeezed = squeeze(np.ones((5, 9), dtype=bool))
    assert squeezed.mask.tolist() == [[True]]
    assert squeezed.row_edges.tolist() == [0, 5]
    assert squeezed.column_edges.tolist() == [0, 9]


class TestBlocks:
    def test_blocks_are_the_4_connected_components_opencv_finds(self):
        mask = _rectangles(1)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.view(np.uint8), connectivity=4
        )
        blocks = Blocks(mask)
        assert blocks.count == count
        assert np.array_equal(blocks.window(slice(0, 70), slice(0, 90)), labels)
        assert np.array_equal(blocks.boxes[1:], stats[1:, :4])

    def test_window_cuts_through_the_rows_and_columns_it_squeezed(self):
        mask = _rectangles(5)
        labels = cv2.connectedComponents(mask.view(np.uint8), connectivity=4)[1]
        rows, columns = slice(7, 52), slice(11, 64)
        assert np.array_equal(Blocks(mask).window(rows, columns), labels[rows, columns])

    def test_block_of_single_pixels_matches_the_window(self):
        mask = _rectangles(6)
        labels = cv2.connectedComponents(mask.view(np.uint8), connectivity=4)[1]
        row, column = np.nonzero(np.ones_like(mask))
        assert np.array_equal(Blocks(mask).of(row, column), labels[row, column])

    def test_pixels_per_row_counts_each_block_on_the_rows_of_its_box(self):
        mask = _rectangles(7)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.view(np.uint8), connectivity=4
        )
        counts, start = Blocks(mask).pixels_per_row()
        for label in range(1, count):
            top, height = (
                stats[label, cv2.CC_STAT_TOP],
                stats[label, cv2.CC_STAT_HEIGHT],
            )
            expected = (labels[top : top + height] == label).sum(axis=1)
            assert counts[start[label] : start[label + 1]].tolist() == expected.tolist()

    def test_a_mask_without_background_is_one_block_over_all_of_it(self):
        blocks = Blocks(np.ones((4, 6), dtype=bool))
        assert blocks.count == 2
        assert blocks.boxes.tolist() == [[0, 0, 0, 0], [0, 0, 6, 4]]
