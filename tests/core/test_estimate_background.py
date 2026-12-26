"""Tests for page background estimation and illumination normalisation."""

import math
import time
import tracemalloc
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scantailor.core import estimate_background as module
from scantailor.core.estimate_background import (
    estimate_background,
    normalize_illumination_gray,
    raise_above_background,
    working_size,
)
from scantailor.core.sheet_area import SheetArea, SheetCut

PAPER = 235
INK = 40


def _text_block(
    page: np.ndarray, top: int, bottom: int, left: int, right: int
) -> np.ndarray:
    """Draw rows of 3 px thick ink bars separated by 5 px gaps; returns the ink mask."""
    ink = np.zeros(page.shape, dtype=bool)
    for y in range(top, bottom, 8):
        ink[y : y + 3, left:right] = True
    return ink


def _lit_page(
    height: int = 400, width: int = 300
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a page with a lighting gradient, a gutter shadow and text.

    Returns:
        The page, the ink mask and the illumination field (fraction of full brightness).
    """
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    gradient = 1.0 - 0.25 * (ys / height) - 0.1 * (xs / width)
    gutter = 1.0 - 0.35 * np.exp(-(((xs - 8) / 25.0) ** 2))
    illumination = gradient * gutter
    page = np.full((height, width), PAPER, dtype=np.uint8)
    ink = _text_block(page, 60, height - 60, 50, width - 40)
    page[ink] = INK
    lit = np.clip(page * illumination, 0, 255).astype(np.uint8)
    return lit, ink, illumination


def _on_a_larger_sheet(
    page: np.ndarray, level: int
) -> tuple[np.ndarray, list[tuple[float, float]], tuple[slice, slice]]:
    """Lay a page on an even sheet five times its size.

    Args:
        page (np.ndarray): Gray page.
        level (int): Gray of the sheet around it.

    Returns:
        tuple[np.ndarray, list[tuple[float, float]], tuple[slice, slice]]: The
        sheet, the page's outline on it and the rows and columns it takes.
    """
    height, width = page.shape
    sheet = np.full((5 * height, 5 * width), level, dtype=np.uint8)
    top, left = 3 * height, 2 * width
    place = slice(top, top + height), slice(left, left + width)
    sheet[place] = page
    right, bottom = left + width - 1, top + height - 1
    return sheet, [(left, top), (right, top), (right, bottom), (left, bottom)], place


def _errors_across(height: int, width: int) -> np.ndarray:
    """Estimate a background that darkens to the right.

    Args:
        height (int): Page height in pixels.
        width (int): Page width in pixels.

    Returns:
        np.ndarray: How far the estimate is off at each pixel, in gray levels.
    """
    background = np.tile(240 - 60 * np.linspace(0, 1, width) ** 2, (height, 1))
    found = estimate_background(np.round(background).astype(np.uint8))[0]
    return np.abs(found.levels_at(background.shape) - background)


class TestEstimateBackground:
    """The background surface follows the paper, not the ink."""

    def test_flattens_gradient_and_gutter_shadow_to_uniform_paper(self):
        page, ink, _ = _lit_page()

        flat = normalize_illumination_gray(page)

        paper = flat[~ink]
        assert abs(float(np.median(paper)) - 255) <= 6
        assert np.percentile(paper, 5) >= 225

    def test_flattened_paper_is_more_uniform_than_the_input(self):
        page, ink, _ = _lit_page()

        flat = normalize_illumination_gray(page)

        assert flat[~ink].std() < page[~ink].std() / 3

    def test_text_remains_clearly_darker_than_paper_after_flattening(self):
        page, ink, _ = _lit_page()

        flat = normalize_illumination_gray(page)

        assert flat[ink].mean() < 0.4 * flat[~ink].mean()

    def test_dense_text_block_is_not_washed_out(self):
        page, ink, _ = _lit_page()
        threshold = 128

        flat = normalize_illumination_gray(page)

        ink_before = int(np.count_nonzero(page < threshold))
        ink_after = int(np.count_nonzero(flat < threshold))
        assert ink_after >= 0.9 * ink_before
        assert ink_after >= 0.9 * np.count_nonzero(ink)

    def test_page_dominated_by_ink_keeps_its_ink(self):
        page = np.full((300, 300), PAPER, dtype=np.uint8)
        ink = np.zeros(page.shape, dtype=bool)
        for y in range(20, 280, 4):
            ink[y : y + 2, 20:280] = True
        page[ink] = INK

        flat = normalize_illumination_gray(page)

        assert np.count_nonzero(flat < 128) >= 0.95 * np.count_nonzero(ink)

    def test_uniform_page_stays_white(self):
        page = np.full((120, 90), 200, dtype=np.uint8)

        flat = normalize_illumination_gray(page)

        assert int(flat.min()) >= 253

    def test_surface_renders_at_requested_size(self):
        page, _, _ = _lit_page(200, 150)

        background = estimate_background(page)[0].render((60, 40))

        assert background.shape == (60, 40)
        assert background.dtype == np.uint8

    def test_area_to_consider_excludes_a_dark_border(self):
        page = np.full((200, 200), 220, dtype=np.uint8)
        page[:, :40] = 20
        interior = [(40.0, 0.0), (199.0, 0.0), (199.0, 199.0), (40.0, 199.0)]

        background = estimate_background(page, interior)[0].render(page.shape)

        assert abs(int(background[100, 120]) - 220) <= 8

    @pytest.mark.parametrize(("degrees", "loose"), [(0, 5), (3, 0)])
    def test_unevenly_lit_paper_becomes_white_when_white_surrounds_the_page(
        self, degrees, loose
    ):
        sheet = np.full((1000, 750), 255, dtype=np.uint8)
        sheet[50:950, 210:540] = np.linspace(225, 165, 330)
        sheet[_text_block(sheet, 90, 910, 250, 500)] = 45
        turn = cv2.getRotationMatrix2D((375, 500), degrees, 1)
        sheet = np.asarray(cv2.warpAffine(sheet, turn, (750, 1000), borderValue=255))
        corners = np.array([[210, 50], [539, 50], [539, 949], [210, 949]])
        corners += loose * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        outline = corners @ turn[:, :2].T + turn[:, 2]
        paper = np.zeros(sheet.shape, dtype=np.uint8)
        cv2.fillPoly(paper, [np.round(outline).astype(np.int32)], 1)
        # Turning blends the outline and the text with the levels beside them.
        dark = (sheet < 150).astype(np.uint8)
        paper = cv2.erode(paper, np.ones((25, 25))) & ~cv2.dilate(dark, np.ones((5, 5)))

        flattened = normalize_illumination_gray(sheet, [(x, y) for x, y in outline])

        assert flattened[paper == 1].min() >= 245
        assert np.median(flattened[dark == 1]) < 100

    def test_a_page_on_a_sheet_five_times_its_size_looks_as_it_does_alone(self):
        page, _, _ = _lit_page()
        sheet, outline, place = _on_a_larger_sheet(page, 255)

        flattened = normalize_illumination_gray(sheet, outline)[place]

        alone = normalize_illumination_gray(page).astype(np.int16)
        assert np.abs(flattened - alone).max() <= 3

    def test_gray_around_the_page_is_lightened_as_much_as_the_page_edge(self):
        page, _, light = _lit_page()
        sheet, outline, place = _on_a_larger_sheet(page, 100)

        flattened = normalize_illumination_gray(sheet, outline)

        around = np.ones(sheet.shape, dtype=bool)
        around[place] = False
        darkest, lightest = 100 * 255 / (PAPER * np.array([light.max(), light.min()]))
        assert flattened[around].min() >= darkest - 15
        assert flattened[around].max() <= lightest + 15

    def test_input_is_not_modified(self):
        page, _, _ = _lit_page(150, 120)
        original = page.copy()

        normalize_illumination_gray(page)

        np.testing.assert_array_equal(page, original)

    def test_result_has_input_shape_and_dtype(self):
        page, _, _ = _lit_page(150, 120)

        flat = normalize_illumination_gray(page)

        assert flat.shape == page.shape
        assert flat.dtype == np.uint8

    @pytest.mark.parametrize("shape", [(1, 1), (5, 400), (400, 5), (30, 30)])
    def test_tiny_and_degenerate_shapes_do_not_raise(self, shape):
        page = np.full(shape, 180, dtype=np.uint8)

        flat = normalize_illumination_gray(page)

        assert flat.shape == shape

    @pytest.mark.parametrize(
        "bad", [np.zeros((0, 10), np.uint8), np.zeros((4, 4, 3), np.uint8)]
    )
    def test_rejects_non_2d_or_empty_input(self, bad):
        with pytest.raises(ValueError):
            estimate_background(bad)


class TestAreaToConsiderMissingImage:
    """An area polygon that misses the image must not blank the page."""

    def test_polygon_outside_image_matches_whole_image_estimate(self):
        """A polygon entirely off the page gives the same surface as no polygon."""
        page, _, _ = _lit_page()
        off_page = [(1000.0, 1000.0), (1100.0, 1000.0), (1100.0, 1100.0)]

        fallback = estimate_background(page, off_page)[0].render(page.shape)
        whole = estimate_background(page)[0].render(page.shape)

        np.testing.assert_array_equal(fallback, whole)

    def test_polygon_outside_image_does_not_blank_page(self):
        """Normalising with an off-page polygon keeps the paper bright."""
        page, ink, _ = _lit_page()
        off_page = [(-500.0, -500.0), (-400.0, -500.0), (-400.0, -400.0)]

        result = normalize_illumination_gray(page, off_page)

        assert np.median(result[~ink]) > 200


class TestRaiseAboveBackground:
    """Pixel mapping that turns the background white."""

    def test_pixel_equal_to_background_becomes_white(self):
        gray = np.array([[100]], dtype=np.uint8)

        assert raise_above_background(gray, gray)[0, 0] == 255

    def test_half_brightness_pixel_becomes_mid_gray(self):
        gray = np.array([[50]], dtype=np.uint8)
        background = np.array([[100]], dtype=np.uint8)

        assert raise_above_background(gray, background)[0, 0] == 128

    def test_pixel_brighter_than_background_saturates(self):
        gray = np.array([[200]], dtype=np.uint8)
        background = np.array([[100]], dtype=np.uint8)

        assert raise_above_background(gray, background)[0, 0] == 255

    def test_zero_background_does_not_divide_by_zero(self):
        gray = np.array([[0]], dtype=np.uint8)

        assert raise_above_background(gray, gray)[0, 0] == 255


class TestWorkingSize:
    """The page is scaled so its longer side is 300 px, enlarging small pages."""

    @pytest.mark.parametrize(
        ("shape", "expected"),
        [((100, 150), (200, 300)), ((600, 900), (200, 300)), ((300, 200), (300, 200))],
    )
    def test_longer_side_becomes_300_px(self, monkeypatch, shape, expected):
        seen: list[tuple[int, ...]] = []
        original = module._suppress_text_and_shadow

        def spy(small, dbg=None):
            seen.append(small.shape)
            return original(small, dbg)

        monkeypatch.setattr(module, "_suppress_text_and_shadow", spy)

        estimate_background(np.full(shape, PAPER, dtype=np.uint8))

        assert seen == [expected]


def _raised_by_division(gray: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Direct evaluation of ``round(gray * 255 / background)``, 255 at or above it."""
    src = gray.astype(np.uint32)
    bg = background.astype(np.uint32)
    scaled = np.minimum((src * 255 + bg // 2) // np.maximum(bg, 1), 255)
    return np.where(bg.astype(np.int32) - src.astype(np.int32) < 1, 255, scaled).astype(
        np.uint8
    )


def _normalized_through_a_full_render(gray: np.ndarray) -> np.ndarray:
    return _raised_by_division(gray, estimate_background(gray)[0].render(gray.shape))


def _noisy_page(height: int, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    page = rng.integers(150, 235, size=(height, width)).astype(np.uint8)
    page[height // 4 : height // 2, width // 4 : width // 2] = INK
    return page


class TestMatchesTheDirectEvaluation:
    """Division changes no pixel, and interpolating the background few."""

    def test_every_gray_and_background_pair_gives_the_same_level(self):
        gray = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        background = np.repeat(np.arange(256, dtype=np.uint8), 256).reshape(256, 256)

        assert np.array_equal(
            raise_above_background(gray, background),
            _raised_by_division(gray, background),
        )

    @pytest.mark.parametrize("width", [1, 3, 16, 33, 256, 4096])
    def test_every_pair_gives_the_same_level_in_rows_of_any_width(self, width):
        # Shuffled so that every pair also lands in the unaligned tail of a row.
        shuffled = np.random.default_rng(width).permutation(256 * 256)
        pairs = np.resize(shuffled, math.ceil(shuffled.size / width) * width)
        gray = (pairs % 256).astype(np.uint8).reshape(-1, width)
        background = (pairs // 256).astype(np.uint8).reshape(-1, width)

        assert np.array_equal(
            raise_above_background(gray, background),
            _raised_by_division(gray, background),
        )

    def test_an_exact_half_rounds_up_rather_than_to_even(self):
        # 1 * 255 / 6 is exactly 42.5.
        gray = np.array([[1]], dtype=np.uint8)
        background = np.array([[6]], dtype=np.uint8)

        assert raise_above_background(gray, background)[0, 0] == 43

    @pytest.mark.parametrize(
        "shape",
        [(333, 257), (31, 1000), (1, 50), (70, 1), (65, 65), (500, 40), (1100, 803)],
    )
    def test_a_page_of_any_shape_is_normalised_within_two_levels(self, shape):
        page = _noisy_page(*shape, seed=sum(shape))

        gap = cv2.absdiff(
            normalize_illumination_gray(page), _normalized_through_a_full_render(page)
        )

        assert gap.max() <= 2
        assert np.count_nonzero(gap) < 0.05 * gap.size

    def test_shrinking_a_large_page_in_two_steps_barely_moves_the_fit(
        self, monkeypatch
    ):
        rows, columns = np.ogrid[:3003, :2005]
        page = (230 - rows / 60 - 40 * np.exp(-columns / 300)).astype(np.uint8)
        page[600:2400:40, 300:1700] = INK
        estimated = estimate_background(page)[0].levels_at(page.shape)
        monkeypatch.setattr(module, "_FIRST_SHRINK", 1)

        in_one_step = estimate_background(page)[0].levels_at(page.shape)

        assert 0 < np.abs(estimated - in_one_step).max() < 2

    def test_the_background_beside_a_dark_border_is_within_two_levels(self):
        # Compared before the division, which turns one level of a background
        # near black into many levels of the page.
        page = _noisy_page(333, 257, seed=1)
        page[:21] = page[-21:] = page[:, :21] = page[:, -21:] = 20
        surface, _ = estimate_background(page)
        assert surface.levels_at(page.shape).min() < -10

        applied = np.vstack(
            [
                band.copy()
                for _, band in module._background_bands(
                    partial(surface.levels_at, page.shape), page.shape
                )
            ]
        )

        assert cv2.absdiff(applied, surface.render(page.shape)).max() <= 2

    def test_a_width_of_no_whole_number_of_blocks_does_not_shift_the_background(self):
        # 516 columns are 64 and a half blocks.
        assert _errors_across(4003, 516).mean() < 0.5

    def test_the_background_reaches_the_edges_of_a_narrow_strip(self):
        assert _errors_across(2600, 52).max() < 12

    def test_non_contiguous_input_is_normalised_like_a_copy(self):
        page = _noisy_page(200, 300, seed=2)
        view = page[::-1, ::2]

        assert np.array_equal(
            normalize_illumination_gray(view),
            normalize_illumination_gray(np.ascontiguousarray(view)),
        )

    def test_the_debug_background_darkens_down_the_page_like_the_paper(self):
        page = np.linspace(240, 160, 600).astype(np.uint8)[:, None].repeat(520, axis=1)
        shown = {}

        normalize_illumination_gray(
            page,
            dbg=SimpleNamespace(add=lambda image, label: shown.update({label: image})),
        )

        assert cv2.absdiff(shown["background"], page).max() <= 3

    def test_input_page_is_not_modified(self):
        page = _noisy_page(120, 90, seed=9)
        before = page.copy()

        normalize_illumination_gray(page)

        assert np.array_equal(page, before)


def test_a_page_cut_from_a_sheet_is_as_light_as_its_own_and_the_sheets_estimate_allow():
    sheet, _, _ = _lit_page(1200, 900)
    # A shadow that only the sheet shows whole, and a stain in the page.
    sheet[:, 715:835] = (sheet[:, 715:835] * 0.7).astype(np.uint8)
    cv2.circle(sheet, (300, 900), 90, 150, -1)
    area = SheetArea(sheet.shape, slice(300, 1100), slice(100, 730))
    page = sheet[area.rows, area.columns]
    small = cv2.resize(sheet, working_size(sheet.shape), interpolation=cv2.INTER_AREA)

    # Slanted, and it leaves out a dark strip, so its place on the sheet matters.
    outline = [(150, 60), (850, 60), (850, 1150), (260, 1150)]

    page_outline = [(x - 100, y - 300) for x, y in outline]

    flat = normalize_illumination_gray(page, page_outline, cut=SheetCut(area, small))

    own = normalize_illumination_gray(page, page_outline).astype(np.int16)
    sheets = normalize_illumination_gray(sheet, outline)[area.rows, area.columns]
    lighter = np.maximum(own, sheets)
    difference = flat - lighter
    # Where the shadow begins the sheet's smooth estimate, made from a small copy,
    # dips under the paper still seen there and is held up to it.
    shadow_begins = slice(615, 624)
    assert np.abs(np.delete(difference, shadow_begins, axis=1)).max() <= 6
    assert difference[:, shadow_begins].max() <= 10
    assert difference[:, shadow_begins].min() >= -10
    assert np.count_nonzero((flat - own)[:, 615:] > 5) > 300
    assert np.count_nonzero(flat - sheets.astype(np.int16) > 20) > 300


def _printed_page(height: int = 800, width: int = 600) -> np.ndarray:
    """Build a page of text on evenly lit paper with scanner noise."""
    page = np.full((height, width), PAPER, dtype=np.uint8)
    page[_text_block(page, 60, height - 60, 50, width - 120)] = INK
    noise = np.random.default_rng(4).integers(-4, 5, page.shape)
    return np.clip(page + noise, 0, 255).astype(np.uint8)


def _cut_from_a_sheet(page: np.ndarray, around: int) -> SheetCut:
    """Put a page on a sheet whose rest has one gray level."""
    height, width = page.shape
    sheet = np.full((height + 400, width + 400), around, dtype=np.uint8)
    area = SheetArea(sheet.shape, slice(200, 200 + height), slice(200, 200 + width))
    sheet[area.rows, area.columns] = page
    small = cv2.resize(sheet, working_size(sheet.shape), interpolation=cv2.INTER_AREA)
    return SheetCut(area, small)


def test_a_dark_border_around_the_page_leaves_its_paper_as_light_as_without():
    page = _printed_page()

    bordered = normalize_illumination_gray(page, cut=_cut_from_a_sheet(page, 25))

    plain = normalize_illumination_gray(page, cut=_cut_from_a_sheet(page, PAPER))
    assert np.abs(bordered.astype(np.int16) - plain).max() <= 3


def test_the_paper_seen_is_read_at_the_centre_of_each_pixel():
    """Each pixel of the downscaled page is the centre of a 2 x 2 block of the page."""
    page = np.full((600, 450), PAPER, dtype=np.uint8)
    # Slanted stripes, too fine for the smooth surface to follow.
    y, x = np.ogrid[:600, :200]
    page[:, 250:] = (140 + 60 * np.sin(x / 5 + y / 20)).astype(np.uint8)
    area = SheetArea((1000, 850), slice(200, 800), slice(200, 650))
    # A sheet this dark has an estimate below any paper seen on the page.
    cut = SheetCut(area, np.zeros((300, 255), dtype=np.uint8))

    levels = module._background_levels(page, None, None, cut)

    surface, seen = module.estimate_background(page, None, None)
    assert seen.shape == (300, 225)
    rows, columns = np.arange(300) * 2 + 0.5, np.arange(225) * 2 + 0.5
    fitted = surface.levels_at(page.shape, rows, columns)
    assert np.allclose(levels(rows, columns), np.minimum(fitted, seen), atol=0.01)
    assert np.count_nonzero(seen < fitted - 20) > 2_000


def test_a_strip_longer_than_opencv_can_remap_is_flattened():
    strip = np.full((100, 32_765), PAPER, dtype=np.uint8)

    flat = normalize_illumination_gray(strip, cut=_cut_from_a_sheet(strip, PAPER))

    assert flat.min() == 255


def _traced_peak(work: Callable[[], object]) -> int:
    """Return the most memory ``work`` held at once, in bytes, beyond what it found."""
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        work()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak - before


class TestMemory:
    def test_normalising_a_larger_page_costs_at_most_two_bytes_per_extra_pixel(
        self,
    ):
        small = _noisy_page(1000, 800, seed=1)
        large = _noisy_page(2000, 1600, seed=1)

        marginal = _traced_peak(
            lambda: normalize_illumination_gray(large)
        ) - _traced_peak(lambda: normalize_illumination_gray(small))

        # One byte a pixel is the normalised page itself; the background is
        # rendered in bands, so a full-size float surface never exists.
        assert marginal <= 2 * (large.size - small.size) + 64 * 1024


@pytest.mark.benchmark
def test_normalising_time_banded_and_through_a_full_render(
    record_property: Callable[[str, object], None],
):
    page = _noisy_page(3500, 2500, seed=1)
    for name, run in (
        ("banded", lambda: normalize_illumination_gray(page)),
        ("whole", lambda: _normalized_through_a_full_render(page)),
    ):
        best = float("inf")
        for _ in range(2):
            start = time.perf_counter()
            run()
            best = min(best, time.perf_counter() - start)
        record_property(f"benchmark_seconds_{name}", best)
