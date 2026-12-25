"""Components held as runs of ink match OpenCV's labelling of the same page."""

import tracemalloc

import cv2
import numpy as np
import pytest

from scantailor.imageproc import ink_components as module
from scantailor.imageproc.ink_components import ink_components

_HEIGHT, _WIDTH = 97, 131


def _comb() -> np.ndarray:
    """Teeth that only the last row joins, inside a frame that touches no tooth."""
    ink = np.zeros((_HEIGHT, _WIDTH), dtype=bool)
    ink[4:90, 4:126:3] = True
    ink[90, 4:126] = True
    ink[[0, -1]] = ink[:, [0, -1]] = True
    return ink


def _zigzag() -> np.ndarray:
    """One line that holds together at corners only, turning at both page sides."""
    rows = np.arange(_HEIGHT)
    turn = _WIDTH - 1
    ink = np.zeros((_HEIGHT, _WIDTH), dtype=bool)
    ink[rows, turn - np.abs(turn - (rows + 80) % (2 * turn))] = True
    return ink


def _row_ends() -> np.ndarray:
    """Ink at the end of each row and the start of the next, which do not touch."""
    ink = np.zeros((_HEIGHT, _WIDTH), dtype=bool)
    ink[::4, -2:] = ink[1::4, :2] = True
    return ink


def _noise(share: float) -> np.ndarray:
    return np.random.default_rng(5).random((_HEIGHT, _WIDTH)) < share


PAGES = {
    "empty": np.zeros((_HEIGHT, _WIDTH), dtype=bool),
    "full": np.ones((_HEIGHT, _WIDTH), dtype=bool),
    "comb": _comb(),
    "zigzag": _zigzag(),
    "row ends": _row_ends(),
    "sparse noise": _noise(0.05),
    "noise that nearly joins up": _noise(0.38),
    "dense noise": _noise(0.6),
}


@pytest.mark.parametrize("name", list(PAGES))
@pytest.mark.parametrize(
    "least_pixels_per_run", [1, 10**9], ids=["as runs", "as a label image"]
)
def test_components_match_opencv(monkeypatch, name, least_pixels_per_run):
    monkeypatch.setattr(module, "_LEAST_PIXELS_PER_RUN", least_pixels_per_run)
    # Strips of a few rows, so that components span many of them.
    monkeypatch.setattr(module, "_STRIP_BYTES", 5 * _WIDTH // 2)
    ink = PAGES[name]
    # Any value but 0 is background.
    binary = np.where(ink, np.uint8(0), np.uint8(1))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.view(np.uint8), connectivity=8
    )

    found = ink_components(binary)

    numbers = np.arange(found.pixels.size)
    number = found.spread(numbers, slice(0, _HEIGHT), slice(0, _WIDTH))
    label_of = np.zeros(numbers.size, dtype=np.int32)
    label_of[number] = labels[ink]
    assert np.array_equal(np.sort(label_of), np.arange(1, len(stats)))
    assert np.array_equal(label_of[number], labels[ink])
    assert np.array_equal(found.boxes, stats[label_of, : cv2.CC_STAT_AREA])
    assert np.array_equal(found.pixels, stats[label_of, cv2.CC_STAT_AREA])
    assert np.array_equal(found.at(np.flatnonzero(ink)[::3]), number[::3])
    window = slice(13, 58), slice(29, 101)
    assert np.array_equal(
        label_of[found.spread(numbers, *window)], labels[window][ink[window]]
    )


@pytest.mark.parametrize("width", [1, 7, 8, 63, 64, 65])
def test_runs_are_exact_to_the_last_column_and_none_above_their_limit(width):
    ink = np.random.default_rng(width).random((40, width)) < 0.5
    ink[0], ink[1:3], ink[2, -1] = True, False, True
    # One column more than the page has, as the runs count them.
    edges = np.flatnonzero(np.diff(np.pad(ink, ((0, 0), (1, 1))).view(np.int8)))
    page = np.where(ink, np.uint8(0), np.uint8(1))

    found = module._find_runs(page, edges.size // 2)

    assert found is not None
    np.testing.assert_array_equal(found, (edges[::2], edges[1::2]))
    assert module._find_runs(page, edges.size // 2 - 1) is None


def test_a_checkerboard_takes_no_more_memory_than_its_label_image():
    """Every second pixel is a run, and as runs they would take 40 bytes a pixel."""
    rows, columns = np.mgrid[0:900, 0:1200]
    page = np.where((rows + columns) % 2 == 0, np.uint8(0), np.uint8(255))

    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        ink_components(page)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # The labels and the inverted page.
    assert peak - before <= 5 * page.size + (64 << 10)
