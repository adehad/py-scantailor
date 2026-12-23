"""Window sums equal a plain count, and a window costs no more than its image needs."""

import tracemalloc

import cv2
import numpy as np
import pytest

from scantailor.imageproc import filters, window_sums
from scantailor.imageproc.binarize import binarize_wolf
from scantailor.imageproc.filters import wiener_color_filter, wiener_filter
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


@pytest.fixture
def box_heights(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Height of every window OpenCV is given, of which it holds a row of sums each."""
    heights: list[int] = []
    for name in ("boxFilter", "sqrBoxFilter"):
        box_filter = getattr(cv2, name)

        def spy(values, depth, size, *args, _filter=box_filter, **options):
            heights.append(size[1])
            return _filter(values, depth, size, *args, **options)

        monkeypatch.setattr(cv2, name, spy)
    return heights


@pytest.fixture
def running_sums(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sum every window by running column sums, in bands of a row or two."""
    monkeypatch.setattr(window_sums, "_LARGEST_BOX_BUFFER_BYTES", 0)
    monkeypatch.setattr(window_sums, "_BAND_BYTES", 1)
    monkeypatch.setattr(filters, "_WIENER_TALLEST_BAND_BYTES", 0)
    monkeypatch.setattr(filters, "_WIENER_BAND_BYTES", 1)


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


@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("height", range(1, 2 * _ROWS + 1))
def test_running_column_sums_equal_the_box_filter_with_one_row_windows(
    height, squared, box_heights, request
):
    gray = _gray()
    boxed = window_sum(gray, (3, height), squared=squared)
    box_heights.clear()
    request.getfixturevalue("running_sums")

    running = window_sum(gray, (3, height), squared=squared)

    assert running.tolist() == boxed.tolist()
    assert set(box_heights) == {1}


@pytest.mark.parametrize("kernel", [binarize_wolf, wiener_filter])
def test_opencv_gets_no_window_taller_than_the_image_needs(kernel, box_heights):
    kernel(_gray(), 9999)

    assert len(box_heights) == 2
    assert max(box_heights) <= 2 * _ROWS - 1


@pytest.mark.parametrize("lit", [False, True], ids=["as it is", "at a new brightness"])
@pytest.mark.parametrize("height", [2, 5, 12, 99])
def test_a_colour_page_filters_alike_in_bands_and_down_the_page(height, lit, request):
    page = _gray(12, 27).reshape(12, 9, 3)
    brightness = _gray(12, 9) if lit else None
    in_bands = wiener_color_filter(page, (4, height), 0.2, brightness)
    request.getfixturevalue("running_sums")

    down_the_page = wiener_color_filter(page, (4, height), 0.2, brightness)

    assert np.array_equal(down_the_page, in_bands)


def test_a_wiener_window_taller_than_the_page_keeps_to_bands(
    monkeypatch, one_opencv_thread
):
    monkeypatch.setattr(filters, "_WIENER_BAND_BYTES", 1 << 20)
    monkeypatch.setattr(filters, "_WIENER_TALLEST_BAND_BYTES", 4 << 20)
    gray = _gray(600, 400)

    tracemalloc.start()
    wiener_filter(gray, 9999, 30.0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert peak <= gray.size + (4 << 20)
