"""Horizontal shadows are removed before Deskew measures the skew."""

import tracemalloc
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from scantailor.core.models import Dpi, ImageId, PageId, SubPage
from scantailor.filters.deskew.filter import Filter
from scantailor.filters.deskew.shadow_cleanup import (
    _halve_keeping_two_of_four,
    _open_with_brick,
    remove_horizontal_shadows,
)
from scantailor.imageproc.skew_finder import SkewResult
from tests.filters.deskew.synthetic_pages import text_page

PAGE = PageId(
    image_id=ImageId(file_path=Path("/shadow.tiff")), sub_page=SubPage.SINGLE_PAGE
)
INK = 0
WHITE = 255
DPI_300 = Dpi.uniform(300)


def _blank(height: int = 600, width: int = 800) -> np.ndarray:
    return np.full((height, width), WHITE, dtype=np.uint8)


class TestRemoveHorizontalShadows:
    def test_a_full_width_band_thicker_than_the_brick_is_removed(self):
        # At 300 DPI the page is halved once, so the brick is 200x14 reduced
        # pixels: 400x28 pixels of the page. A 40 pixel band is thicker.
        page = _blank()
        page[100:140, :] = INK

        cleaned = remove_horizontal_shadows(page, DPI_300)

        assert (cleaned == WHITE).all()

    def test_a_band_thinner_than_the_brick_is_kept(self):
        page = _blank()
        page[100:110, :] = INK

        cleaned = remove_horizontal_shadows(page, DPI_300)

        assert np.array_equal(cleaned, page)

    def test_a_band_narrower_than_the_brick_is_kept(self):
        page = _blank()
        page[100:140, 100:450] = INK

        cleaned = remove_horizontal_shadows(page, DPI_300)

        assert np.array_equal(cleaned, page)

    def test_ink_touching_a_shadow_goes_with_it(self):
        page = _blank()
        page[100:140, :] = INK
        page[140:180, 300:320] = INK  # a descender joined to the band
        page[400:420, 300:340] = INK  # separate text

        cleaned = remove_horizontal_shadows(page, DPI_300)

        assert (cleaned[100:180] == WHITE).all()
        assert (cleaned[400:420, 300:340] == INK).all()

    def test_the_input_is_not_modified(self):
        page = _blank()
        page[100:140, :] = INK
        before = page.copy()

        remove_horizontal_shadows(page, DPI_300)

        assert np.array_equal(page, before)

    def test_the_brick_follows_the_resolution(self):
        # At 150 DPI nothing is reduced, so the brick is 200x14 page pixels and
        # a 20 pixel band 250 pixels wide is a shadow; at 300 DPI it is not.
        page = _blank()
        page[100:120, 100:350] = INK

        assert (remove_horizontal_shadows(page, Dpi.uniform(150)) == WHITE).all()
        assert np.array_equal(remove_horizontal_shadows(page, DPI_300), page)

    def test_a_page_without_shadows_is_unchanged(self):
        page = text_page()

        assert np.array_equal(remove_horizontal_shadows(page, DPI_300), page)

    def test_a_tiny_page_does_not_fail(self):
        page = _blank(1, 1)

        assert np.array_equal(remove_horizontal_shadows(page, DPI_300), page)


class TestDetectSkewWithShadows:
    @staticmethod
    def _page_with_shadow() -> np.ndarray:
        page = text_page()
        page[-45:-5, :] = INK
        return page

    @staticmethod
    def _ink_searched_for_skew(monkeypatch, run) -> np.ndarray:
        seen: list[np.ndarray] = []

        def spy(ink, **_kwargs):
            seen.append(ink.copy())
            return SkewResult(angle=0.0, confidence=0.0)

        monkeypatch.setattr("scantailor.filters.deskew.filter.find_page_skew", spy)
        run()
        return seen[0]

    def test_the_page_given_to_the_skew_finder_has_no_shadow_when_the_dpi_is_known(
        self, monkeypatch
    ):
        page = self._page_with_shadow()

        seen = self._ink_searched_for_skew(
            monkeypatch,
            lambda: Filter().detect_skew(page, PAGE, store_result=False, dpi=DPI_300),
        )

        assert not seen[-45:-5].any()
        assert seen[: len(page) - 45].any()

    def test_the_page_is_given_as_it_is_without_a_dpi(self, monkeypatch):
        page = self._page_with_shadow()

        seen = self._ink_searched_for_skew(
            monkeypatch,
            lambda: Filter().detect_skew(page, PAGE, store_result=False),
        )

        assert seen[-45:-5].all()

    def test_the_oblique_detection_also_sees_the_cleaned_page(self, monkeypatch):
        page = self._page_with_shadow()
        seen: list[NDArray[np.uint8]] = []

        def spy(binary: NDArray[np.uint8], _rotation: float, _dpi: int) -> float:
            seen.append(binary.copy())
            return 0.0

        monkeypatch.setattr("scantailor.filters.deskew.filter.find_oblique", spy)
        filter_ = Filter()
        filter_.auto_oblique_default = True

        filter_.detect_skew(page, PAGE, dpi=DPI_300)

        assert (seen[0][-45:-5] == WHITE).all()
        assert (seen[0][: len(page) - 45] != WHITE).any()


def test_level_streaks_below_the_text_do_not_make_a_turned_page_level():
    """As the bed of a scanner leaves them under a short page."""
    page = text_page(1600, 1200)
    page[600:] = WHITE
    turn = cv2.getRotationMatrix2D((600, 800), 2.0, 1.0)
    page = cv2.warpAffine(page, turn, (1200, 1600), borderValue=WHITE)
    page[[1450, 1453, 1459, 1463, 1468, 1476, 1479, 1486], 100:1100] = INK

    skew = Filter().detect_skew(page, PAGE, dpi=DPI_300)

    assert skew.angle == pytest.approx(-2.0, abs=0.1)
    assert skew.is_confident()


def test_a_turned_page_of_unknown_resolution_is_measured():
    turn = cv2.getRotationMatrix2D((600, 800), 2.0, 1.0)
    page = cv2.warpAffine(text_page(1600, 1200), turn, (1200, 1600), borderValue=WHITE)

    skew = Filter().detect_skew(page, PAGE, dpi=Dpi())

    assert skew.angle == pytest.approx(-2.0, abs=0.1)
    assert skew.is_confident()


@pytest.mark.parametrize("shape", [(2, 2), (7, 9), (64, 33), (1, 5), (5, 1)])
def test_halving_marks_ink_where_two_of_four_sources_are_ink(
    shape: tuple[int, int],
) -> None:
    """An output pixel is 1 when two of its 2 x 2 sources are; odd edges drop."""
    ink = np.random.default_rng(shape[0] * 100 + shape[1]).integers(
        0, 2, shape, dtype=np.uint8
    )
    height, width = shape[0] // 2 * 2, shape[1] // 2 * 2
    blocks = ink[:height, :width].reshape(height // 2, 2, width // 2, 2)
    expected = (blocks.astype(np.int64).sum(axis=(1, 3)) >= 2).astype(np.uint8)

    halved = _halve_keeping_two_of_four(ink)

    assert halved.dtype == np.uint8
    np.testing.assert_array_equal(halved, expected)


@pytest.mark.parametrize("brick", [(3, 8), (16, 16), (14, 200), (300, 400)])
@pytest.mark.parametrize("shape", [(1, 1), (1, 300), (40, 1), (13, 199), (350, 450)])
def test_opening_with_a_brick_gives_the_pixels_of_the_morphological_opening(
    brick, shape
):
    """Blocks in and across the edges, for bricks up to larger than the page."""
    rng = np.random.default_rng(3)
    pages = [np.ones(shape, np.uint8), (rng.random(shape) < 0.5).astype(np.uint8)]
    for _ in range(6):
        page = (rng.random(shape) < 0.1).astype(np.uint8)
        top, left = (rng.integers(-side, size) for side, size in zip(brick, shape))
        height, width = (rng.integers(side, 2 * side + 1) for side in brick)
        page[max(0, top) : top + height, max(0, left) : left + width] = 1
        pages.append(page)

    for page in pages:
        expected = cv2.morphologyEx(page, cv2.MORPH_OPEN, np.ones(brick, np.uint8))
        opened = _open_with_brick(page, brick)

        assert (opened is None) == (not expected.any())
        if opened is not None:
            np.testing.assert_array_equal(opened, expected)


def test_a_page_dark_under_a_shadow_is_cleaned_within_7_bytes_a_pixel(
    one_opencv_thread,
):
    """The labels take four bytes a pixel; the shadow's own labels would add as many."""
    page = np.full((1600, 1200), 255, dtype=np.uint8)
    page[100:1500, 50:1150] = 0
    remove_horizontal_shadows(page[:200, :300], DPI_300)

    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        cleaned = remove_horizontal_shadows(page, DPI_300)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert (cleaned == 255).all()
    assert peak - before <= 7 * page.size
