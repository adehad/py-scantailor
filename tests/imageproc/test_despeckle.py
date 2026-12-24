"""Tests for proximity-aware despeckling of bilevel images."""

import threading
import time
import tracemalloc
from collections.abc import Callable

import cv2
import numpy as np
import pytest

from scantailor.imageproc import despeckle as despeckle_module
from scantailor.imageproc.despeckle import (
    _VERTICAL_SCALE,
    _border_pairs,
    _sources_by_label,
    despeckle,
)

CAUTIOUS = 1.0
NORMAL = 2.0
AGGRESSIVE = 3.0


def _page(height: int = 300, width: int = 300) -> np.ndarray:
    return np.full((height, width), 255, dtype=np.uint8)


def _ink(page: np.ndarray, top: int, left: int, h: int, w: int) -> None:
    page[top : top + h, left : left + w] = 0


def _has_ink(image: np.ndarray, top: int, left: int, h: int, w: int) -> bool:
    return bool((image[top : top + h, left : left + w] == 0).any())


class TestProximityRules:
    """Small marks survive when they sit next to something substantial."""

    @pytest.mark.parametrize("level", [CAUTIOUS, NORMAL])
    def test_i_dot_above_stem_is_kept(self, level: float) -> None:
        page = _page()
        _ink(page, 150, 100, 40, 4)  # stem
        _ink(page, 136, 100, 4, 4)  # dot, 10 px above the stem

        result = despeckle(page, 300, level)

        assert _has_ink(result, 136, 100, 4, 4)
        assert _has_ink(result, 150, 100, 40, 4)

    @pytest.mark.parametrize("level", [CAUTIOUS, NORMAL, AGGRESSIVE])
    def test_isolated_speck_far_from_text_is_removed(self, level: float) -> None:
        page = _page()
        _ink(page, 150, 100, 40, 4)
        _ink(page, 20, 250, 4, 4)  # same size as the i-dot, far away

        result = despeckle(page, 300, level)

        assert not _has_ink(result, 20, 250, 4, 4)
        assert _has_ink(result, 150, 100, 40, 4)

    @pytest.mark.parametrize("level", [CAUTIOUS, NORMAL])
    def test_full_stop_after_word_is_kept(self, level: float) -> None:
        page = _page()
        for column in (50, 62, 74):
            _ink(page, 100, column, 30, 8)  # glyphs
        _ink(page, 125, 88, 5, 5)  # full stop 6 px after the last glyph

        result = despeckle(page, 300, level)

        assert _has_ink(result, 125, 88, 5, 5)

    @pytest.mark.parametrize("level", [CAUTIOUS, NORMAL])
    def test_arabic_dot_cluster_above_stroke_is_kept(self, level: float) -> None:
        page = _page()
        _ink(page, 150, 100, 6, 40)  # horizontal stroke
        for top, left in ((132, 110), (132, 118), (126, 114)):
            _ink(page, top, left, 3, 3)

        result = despeckle(page, 300, level)

        for top, left in ((132, 110), (132, 118), (126, 114)):
            assert _has_ink(result, top, left, 3, 3)

    def test_speck_chained_through_another_small_mark_is_kept(self) -> None:
        page = _page()
        _ink(page, 150, 100, 40, 4)
        _ink(page, 140, 100, 4, 4)  # attaches to the stem
        _ink(page, 130, 100, 3, 3)  # attaches only to the dot above

        result = despeckle(page, 300, CAUTIOUS)

        assert _has_ink(result, 130, 100, 3, 3)

    def test_mark_near_its_attach_limit_is_kept_past_a_lighter_mark(self):
        page = _page()
        _ink(page, 50, 100, 40, 2)  # stem, down to row 89
        _ink(page, 119, 100, 6, 2)  # 12 px of ink may attach over 34 px
        _ink(page, 112, 100, 1, 1)  # too light to anchor it

        result = despeckle(page, 300, CAUTIOUS)

        assert _has_ink(result, 119, 100, 6, 2)

    def test_blob_at_big_object_size_is_kept_and_distant_smaller_blob_is_removed(
        self,
    ) -> None:
        page = _page()
        _ink(page, 150, 100, 7, 7)  # exactly big-object size at CAUTIOUS
        _ink(page, 150, 200, 5, 5)  # smaller blob, far from it

        result = despeckle(page, 300, CAUTIOUS)

        assert _has_ink(result, 150, 100, 7, 7)
        assert not _has_ink(result, 150, 200, 5, 5)

    def test_image_without_any_big_component_is_cleared(self) -> None:
        page = _page(50, 50)
        _ink(page, 20, 20, 3, 3)

        result = despeckle(page, 300, CAUTIOUS)

        assert (result == 255).all()

    def test_blank_image_is_unchanged(self) -> None:
        page = _page()

        assert np.array_equal(despeckle(page, 300, NORMAL), page)


class TestLevels:
    """Higher levels remove more."""

    def test_aggressive_removes_more_than_cautious_on_noise_field(self) -> None:
        rng = np.random.default_rng(7)
        page = _page(600, 600)
        _ink(page, 300, 50, 12, 500)  # a rule to be near
        for _ in range(150):
            top = int(rng.integers(0, 590))
            left = int(rng.integers(0, 590))
            _ink(page, top, left, 3, 3)

        cautious = despeckle(page, 300, CAUTIOUS)
        aggressive = despeckle(page, 300, AGGRESSIVE)

        assert (aggressive == 0).sum() < (cautious == 0).sum()
        assert (cautious == 0).sum() < (page == 0).sum()

    def test_off_returns_identical_copy(self) -> None:
        page = _page()
        _ink(page, 20, 20, 2, 2)

        result = despeckle(page, 300, 0.0)

        assert np.array_equal(result, page)
        assert result is not page

    def test_input_is_not_modified(self) -> None:
        page = _page()
        _ink(page, 150, 100, 40, 4)
        _ink(page, 20, 250, 4, 4)
        before = page.copy()

        despeckle(page, 300, AGGRESSIVE)

        assert np.array_equal(page, before)

    def test_output_values_stay_bilevel_and_ink_only_shrinks(self) -> None:
        rng = np.random.default_rng(3)
        page = np.where(rng.random((200, 200)) < 0.05, 0, 255).astype(np.uint8)
        _ink(page, 80, 20, 30, 150)

        result = despeckle(page, 300, NORMAL)

        assert set(np.unique(result)) <= {0, 255}
        assert not ((result == 0) & (page != 0)).any()


class TestDpiScaling:
    """Thresholds follow the resolution so a physical page decides alike."""

    @staticmethod
    def _scaled_page(dpi: int) -> tuple[np.ndarray, dict[str, tuple[int, ...]]]:
        s = dpi / 300
        page = _page(round(300 * s), round(300 * s))
        marks = {
            "stem": (150, 100, 40, 4),
            "dot": (136, 100, 4, 4),
            "far_speck": (20, 250, 4, 4),
        }
        scaled = {k: tuple(round(v * s) for v in box) for k, box in marks.items()}
        for box in scaled.values():
            _ink(page, *box)
        return page, scaled

    @pytest.mark.parametrize("level", [CAUTIOUS, NORMAL])
    def test_same_physical_page_gives_same_decisions_at_150_and_300_dpi(
        self, level: float
    ) -> None:
        decisions = {}
        for dpi in (150, 300):
            page, boxes = self._scaled_page(dpi)
            result = despeckle(page, dpi, level)
            decisions[dpi] = {
                name: _has_ink(result, *box) for name, box in boxes.items()
            }

        assert decisions[150] == decisions[300]
        assert decisions[300] == {"stem": True, "dot": True, "far_speck": False}

    def test_non_positive_dpi_falls_back_to_300(self) -> None:
        page, _ = self._scaled_page(300)

        assert np.array_equal(despeckle(page, 0, NORMAL), despeckle(page, 300, NORMAL))


def _text_page_with_specks(specks: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    page = _page(3000, 2100)
    for top in range(200, 2800, 80):
        for left in range(150, 1950, 40):
            _ink(page, top, left, 24, 12)
    page[rng.integers(0, 3000, specks), rng.integers(0, 2100, specks)] = 0
    return page


def _profiler_events(work: Callable[[], object]) -> int:
    """Count the Python and C function calls ``work`` makes, on every thread."""
    events = 0

    def count(_frame: object, event: str, _arg: object) -> None:
        nonlocal events
        if event in ("call", "c_call"):
            events += 1

    threading.setprofile_all_threads(count)
    try:
        work()
    finally:
        threading.setprofile_all_threads(None)
    return events


class TestWorkPerSpeck:
    @pytest.mark.parametrize(
        ("specks", "most_pages"),
        [
            pytest.param(0, 0.02, id="only-i-dots"),
            pytest.param(60_000, 1.5, id="crowded"),
        ],
    )
    def test_transform_covers_little_of_a_clean_page_and_a_crowded_one_only_once(
        self, specks, most_pages, one_opencv_thread, monkeypatch
    ):
        page = _text_page_with_specks(specks)
        for left in range(150, 1950, 200):
            _ink(page, 190, left, 4, 2)
        transform = cv2.distanceTransformWithLabels
        transformed = []

        def counting(image: np.ndarray, *args: int, **kwargs: int) -> object:
            transformed.append(image.size / _VERTICAL_SCALE)
            return transform(image, *args, **kwargs)

        monkeypatch.setattr(cv2, "distanceTransformWithLabels", counting)
        despeckle(page, 300, CAUTIOUS)

        assert 0 < sum(transformed) <= most_pages * page.size

    def test_ten_times_the_specks_make_no_more_function_calls(self) -> None:
        few = _text_page_with_specks(2_000)
        many = _text_page_with_specks(20_000)

        few_calls = _profiler_events(lambda: despeckle(few, 300, NORMAL))
        many_calls = _profiler_events(lambda: despeckle(many, 300, NORMAL))

        # The page takes about 15,000 calls whatever its specks. One call per
        # speck would add 18,000; 5 % is under 800.
        assert many_calls <= few_calls * 1.05


@pytest.mark.parametrize(
    ("pitch", "dot", "dpi", "bytes_per_pixel"),
    [(6, 4, 300, 27), (3, 1, 150, 35.5)],
    ids=["a halftone", "single dots, each with its own pairs of neighbours"],
)
def test_a_page_dense_with_dots_despeckles_within_its_bytes_a_pixel(
    one_opencv_thread, pitch, dot, dpi, bytes_per_pixel
):
    """Most pixels of such a page have a border, and a label of their own behind it."""
    rows, columns = np.mgrid[0:900, 0:1200]
    dots = (rows % pitch < dot) & (columns % pitch < dot)
    page = np.where(dots, np.uint8(0), np.uint8(255))
    page[:3] = page[-3:] = 0
    page[:, :3] = page[:, -3:] = 0
    despeckle(page[:200, :200], dpi, CAUTIOUS)

    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        despeckle(page, dpi, CAUTIOUS)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak - before <= bytes_per_pixel * page.size


def test_a_dense_page_at_600_dpi_is_despeckled_in_bands_within_11_bytes_a_pixel(
    one_opencv_thread,
):
    """The halo is 258 rows at 600 dpi; in one band the page takes 20 bytes a pixel."""
    rows, columns = np.mgrid[0:2400, 0:1800]
    page = np.where((rows % 12 < 8) & (columns % 12 < 8), np.uint8(0), np.uint8(255))
    _ink(page, 800, 450, 80, 900)
    despeckle(page[:200, :200], 600, CAUTIOUS)

    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        despeckle(page, 600, CAUTIOUS)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak - before <= 11 * page.size


def test_border_pairs_do_not_depend_on_how_tall_the_strips_are(
    monkeypatch, one_opencv_thread
):
    rows, columns = np.mgrid[0:120, 0:90]
    page = np.where((rows % 6 < 4) & (columns % 6 < 4), np.uint8(0), np.uint8(255))
    _ink(page, 40, 20, 20, 40)
    find_pairs = despeckle_module._border_pairs

    def pairs_in_strips_of(pixels: int) -> list[list[list[int]]]:
        found = []

        def recording(*args):
            pairs = find_pairs(*args)
            found.append([part.tolist() for part in pairs])
            return pairs

        monkeypatch.setattr(despeckle_module, "_BORDER_STRIP_PIXELS", pixels)
        monkeypatch.setattr(despeckle_module, "_border_pairs", recording)
        despeckle(page, 300, CAUTIOUS)
        return found

    in_one_strip = pairs_in_strips_of(page.size)

    assert sum(len(lo) for lo, _, _ in in_one_strip) > 100
    assert pairs_in_strips_of(1) == in_one_strip


def test_sources_60000_columns_apart_keep_a_squared_distance_past_int32():
    """The lookups by label are int32, and the square of this distance is not."""
    width = 60_000
    nodes = np.full((2, width), -1, dtype=np.int32)
    nodes[0, 0], nodes[0, -1] = 1, 2
    source_flat, source_node = _sources_by_label(nodes[nodes >= 0], nodes >= 0, 1)
    cells = np.ones((2, width), dtype=np.int32)
    cells[:, width // 2 :] = 2
    far = np.full(width, np.inf)

    lo, hi, sq_dist = _border_pairs(
        cells, source_flat, source_node, None, slice(0, 2), (far[:2], far), 3
    )

    assert source_flat.dtype == source_node.dtype == np.int32
    assert set(zip(lo.tolist(), hi.tolist(), sq_dist.tolist(), strict=True)) == {
        (1, 2, (width - 1) ** 2)
    }


@pytest.mark.benchmark
def test_full_page_with_twenty_thousand_specks_time(
    record_property: Callable[[str, object], None],
) -> None:
    page = _text_page_with_specks(20_000)
    elapsed = float("inf")
    for _ in range(2):
        start = time.perf_counter()
        result = despeckle(page, 300, NORMAL)
        elapsed = min(elapsed, time.perf_counter() - start)

    record_property("benchmark_seconds", elapsed)
    assert (result == 0).sum() < (page == 0).sum()
