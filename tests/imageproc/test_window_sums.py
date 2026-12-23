"""Window sums equal a plain count, and a window costs no more than its image needs."""

import cv2
import numpy as np
import pytest

from scantailor.imageproc.binarize import binarize_wolf
from scantailor.imageproc.filters import wiener_filter
from scantailor.imageproc.window_sums import covering_window, window_extent, window_sum

_ROWS, _COLUMNS = 5, 4


def _gray(rows: int = _ROWS, columns: int = _COLUMNS) -> np.ndarray:
    return np.random.default_rng(2).integers(0, 256, (rows, columns), dtype=np.uint8)


def _clipped_windows(length: int, size: int) -> list[slice]:
    """Positions that an unbounded window of ``size`` covers around each one."""
    return [
        slice(max(0, centre - size // 2), centre + size - size // 2)
        for centre in range(length)
    ]


@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("height", range(1, 2 * _ROWS + 3))
@pytest.mark.parametrize("width", [1, 2, *range(2 * _COLUMNS - 3, 2 * _COLUMNS + 2)])
def test_a_window_sums_the_pixels_it_covers_up_to_twice_the_image(
    width, height, squared
):
    gray = _gray()
    levels = gray.astype(np.int64) ** (2 if squared else 1)
    rows, columns = _clipped_windows(_ROWS, height), _clipped_windows(_COLUMNS, width)

    sums = window_sum(gray, (width, height), squared=squared)

    assert sums.tolist() == [[levels[r, c].sum() for c in columns] for r in rows]


@pytest.mark.parametrize("length", [1, 2, 7])
def test_a_side_cut_to_the_image_covers_as_many_pixels_as_the_whole_side(length):
    for size in range(1, 3 * length + 2):
        whole = [len(range(length)[span]) for span in _clipped_windows(length, size)]
        cut = covering_window((length, length), size)[1]

        assert window_extent(length, cut).tolist() == whole


@pytest.mark.parametrize("kernel", [binarize_wolf, wiener_filter])
def test_opencv_gets_no_window_taller_than_the_image_needs(kernel, monkeypatch):
    """OpenCV holds a row of sums per window row, so the height is memory."""
    heights = []
    for name in ("boxFilter", "sqrBoxFilter"):
        box_filter = getattr(cv2, name)

        def spy(values, depth, size, *args, _filter=box_filter, **options):
            heights.append(size[1])
            return _filter(values, depth, size, *args, **options)

        monkeypatch.setattr(cv2, name, spy)

    kernel(_gray(), 9999)

    assert len(heights) == 2
    assert max(heights) <= 2 * _ROWS - 1
