"""Text line tracing on generated pages, and the steps it is made of."""

import tracemalloc

import cv2
import numpy as np
import pytest

import scantailor.dewarping.text_line_tracer as tracer
from scantailor.dewarping import grid_filters
from scantailor.dewarping.text_line_tracer import (
    TextLineResult,
    trace_text_lines,
)
from tests.dewarping.book_pages import (
    DEFAULT_PAPER,
    BentPage,
    bend_page,
    bent_book_page,
    justified_text_page,
    sagging_edges,
)
from tests.dewarping.kernel_reference import recorded

DPI = 200
CONTENT = (160, 200, 890, 1090)


@pytest.fixture(scope="module")
def flat_page() -> BentPage:
    return bent_book_page(bow=0.0, squeeze=0.0)


@pytest.fixture(scope="module")
def bent_page() -> BentPage:
    return bent_book_page(bow=45.0, squeeze=-25.0)


@pytest.fixture(scope="module")
def bent_result(bent_page: BentPage) -> TextLineResult:
    return trace_text_lines(bent_page.image, float(DPI), CONTENT)


class TestTracedLines:
    def test_most_text_lines_of_a_flat_page_are_found_and_each_is_level(
        self, flat_page: BentPage
    ) -> None:
        result = trace_text_lines(flat_page.image, float(DPI), CONTENT)

        assert len(result.lines) >= 0.6 * len(flat_page.baselines)
        for line in result.lines:
            assert np.abs(line[:, 1] - np.median(line[:, 1])).mean() < 2.0

    def test_traced_lines_span_most_of_the_distance_between_the_bounds(
        self, bent_result: TextLineResult
    ) -> None:
        assert bent_result.vertical_bounds is not None
        for line in bent_result.lines:
            assert line[-1, 0] - line[0, 0] > 0.7 * 860

    def test_traced_lines_of_a_bent_page_are_straight_once_the_page_is_flat(
        self, bent_page: BentPage, bent_result: TextLineResult
    ) -> None:
        assert len(bent_result.lines) >= 10
        for line in bent_result.lines:
            heights = bent_page.warped_to_flat_height(line)

            assert np.ptp(heights) < 4.0

    def test_punctuation_that_hangs_below_the_line_does_not_end_a_trace(self) -> None:
        flat, baselines = justified_text_page(seed=3)
        for index, baseline in enumerate(baselines):
            for x in range(120 + 37 * index % 90, 900, 140):
                cv2.putText(
                    flat, ";", (x, baseline), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 25, 3
                )
        top, bottom = sagging_edges(100.0, 1100.0, 140.0, 1450.0, 110.0, 20.0)
        page = bend_page(flat, baselines, 70, top, bottom, (1200, 1600), DEFAULT_PAPER)

        result = trace_text_lines(page.image, float(DPI), (100, 180, 1000, 1300))

        assert len(result.lines) >= 0.9 * len(baselines)

    def test_traced_lines_run_through_distinct_text_lines(
        self, bent_page: BentPage, bent_result: TextLineResult
    ) -> None:
        heights = sorted(
            float(np.median(bent_page.warped_to_flat_height(line)))
            for line in bent_result.lines
        )

        assert np.min(np.diff(heights)) > 30.0

    def test_vertical_bounds_enclose_the_text_in_input_pixels(
        self, bent_result: TextLineResult
    ) -> None:
        bounds = bent_result.vertical_bounds
        assert bounds is not None

        def x_at(line, y: float) -> float:
            (x1, y1), (x2, y2) = line
            return x1 + (y - y1) * (x2 - x1) / (y2 - y1)

        # The text spans flat x 70 to 930, which is warped x of about 170 to 1030.
        for y in (300, 800, 1300):
            assert x_at(bounds.first, y) == pytest.approx(172.0, abs=12.0)
            assert x_at(bounds.second, y) == pytest.approx(1032.0, abs=12.0)

    def test_the_content_rect_decides_where_the_bounds_lie(
        self, flat_page: BentPage
    ) -> None:
        narrow = (400, 200, 500, 1090)

        bounds = trace_text_lines(flat_page.image, float(DPI), narrow).vertical_bounds

        assert bounds is not None
        assert bounds.first[0][0] == pytest.approx(399.0, abs=15.0)
        assert bounds.second[0][0] == pytest.approx(900.0, abs=15.0)

    @pytest.mark.slow
    def test_colour_input_gives_the_same_lines(self, flat_page: BentPage) -> None:
        colour = np.dstack([flat_page.image] * 3)

        gray_lines = trace_text_lines(flat_page.image, float(DPI), CONTENT).lines
        colour_lines = trace_text_lines(colour, float(DPI), CONTENT).lines

        assert len(colour_lines) == len(gray_lines)

    def test_a_blank_page_has_no_lines_but_still_has_bounds(self) -> None:
        blank = np.full((1600, 1200), 235, dtype=np.uint8)

        result = trace_text_lines(blank, float(DPI), CONTENT)

        assert result.lines == []
        assert result.vertical_bounds is not None

    @pytest.mark.slow
    def test_ink_touching_the_image_border_does_not_move_the_bounds(
        self, flat_page: BentPage
    ) -> None:
        page = flat_page.image.copy()
        page[:, :60] = 10
        page[:40, :] = 10

        with_border = trace_text_lines(page, float(DPI), CONTENT).vertical_bounds
        without = trace_text_lines(flat_page.image, float(DPI), CONTENT).vertical_bounds

        assert with_border is not None and without is not None
        np.testing.assert_allclose(
            np.array(with_border.first), np.array(without.first), atol=1.0
        )
        np.testing.assert_allclose(
            np.array(with_border.second), np.array(without.second), atol=1.0
        )

    def test_a_page_at_another_resolution_is_traced_in_its_own_pixels(
        self, flat_page: BentPage
    ) -> None:
        doubled = np.kron(flat_page.image, np.ones((2, 2), dtype=np.uint8))
        content = tuple(2 * value for value in CONTENT)

        result = trace_text_lines(doubled, 2.0 * DPI, content)

        assert len(result.lines) >= 0.6 * len(flat_page.baselines)
        assert max(line[:, 0].max() for line in result.lines) > 1.8 * 960
        assert max(line[:, 1].max() for line in result.lines) < 2 * 1500

    def test_the_resolution_may_be_given_as_a_pair(self, flat_page: BentPage) -> None:
        result = trace_text_lines(flat_page.image, (float(DPI), float(DPI)), CONTENT)

        assert len(result.lines) >= 0.6 * len(flat_page.baselines)

    def test_a_page_at_nearly_200_dpi_is_not_resampled(
        self, flat_page: BentPage
    ) -> None:
        near = trace_text_lines(flat_page.image, 210.0, CONTENT)
        exact = trace_text_lines(flat_page.image, 200.0, CONTENT)

        assert len(near.lines) == len(exact.lines)
        np.testing.assert_allclose(near.lines[0], exact.lines[0])

    def test_a_page_is_traced_within_16_bytes_a_pixel(
        self, flat_page: BentPage, one_opencv_thread: None
    ) -> None:
        tracemalloc.start()
        trace_text_lines(flat_page.image, float(DPI), CONTENT)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        assert peak <= 16 * flat_page.image.size

    @pytest.mark.slow
    def test_tracing_twice_gives_the_same_lines(self, flat_page: BentPage) -> None:
        first = trace_text_lines(flat_page.image, float(DPI), CONTENT)
        second = trace_text_lines(flat_page.image, float(DPI), CONTENT)

        assert len(first.lines) == len(second.lines)
        for one, other in zip(first.lines, second.lines, strict=True):
            np.testing.assert_array_equal(one, other)


class TestCurvatureFilter:
    XS = np.linspace(0, 400, 21)

    def test_a_straight_line_is_consistent(self) -> None:
        assert tracer._is_curvature_consistent(np.column_stack([self.XS, np.zeros(21)]))

    def test_a_line_bowing_one_way_is_consistent(self) -> None:
        bowed = np.column_stack([self.XS, 30 * np.sin(np.pi * self.XS / 400)])

        assert tracer._is_curvature_consistent(bowed)

    def test_an_s_shaped_line_is_not(self) -> None:
        wave = np.column_stack([self.XS, 40 * np.sin(2 * np.pi * self.XS / 400)])

        assert not tracer._is_curvature_consistent(wave)

    def test_a_zigzag_is_not(self) -> None:
        ys = np.where(np.arange(21) % 2 == 0, 0.0, 20.0)

        assert not tracer._is_curvature_consistent(np.column_stack([self.XS, ys]))

    def test_two_points_are_consistent_and_one_is_rejected(self) -> None:
        assert tracer._is_curvature_consistent(np.array([[0.0, 0.0], [5.0, 5.0]]))
        assert not tracer._is_curvature_consistent(np.array([[0.0, 0.0]]))


class TestBoundFilters:
    BOUNDS = (((100.0, 0.0), (100.0, 1000.0)), ((900.0, 0.0), (900.0, 1000.0)))

    def test_a_line_that_stops_far_short_of_the_bounds_is_dropped(self) -> None:
        short = np.array([[400.0, 300.0], [800.0, 300.0]])
        long = np.array([[110.0, 300.0], [890.0, 300.0]])

        kept = tracer._filter_short_curves([short, long], self.BOUNDS)

        assert len(kept) == 1
        np.testing.assert_array_equal(kept[0], long)

    def test_a_line_outside_the_bounds_at_both_ends_is_dropped(self) -> None:
        outside = np.array([[10.0, 300.0], [60.0, 300.0]])
        inside = np.array([[110.0, 300.0], [890.0, 300.0]])
        straddling = np.array([[50.0, 300.0], [500.0, 300.0]])

        kept = tracer._filter_out_of_bounds_curves(
            [outside, inside, straddling], self.BOUNDS
        )

        assert len(kept) == 2


class TestSanitising:
    def _page(self) -> np.ndarray:
        ink = np.zeros((60, 80), dtype=bool)
        ink[0:10, 0:5] = True
        ink[20:24, 20:40] = True
        ink[40, 40] = True
        ink[30:32, 60:62] = True
        ink[30:33, 66:68] = True
        return ink

    def test_components_touching_the_border_are_removed(self) -> None:
        cleaned = tracer._sanitize_binary_image(self._page(), (0, 0, 80, 60))

        assert not cleaned[0:10, 0:5].any()

    def test_text_like_ink_is_kept(self) -> None:
        cleaned = tracer._sanitize_binary_image(self._page(), (0, 0, 80, 60))

        assert cleaned[20:24, 20:40].all()

    def test_specks_and_two_by_two_blocks_are_removed(self) -> None:
        cleaned = tracer._sanitize_binary_image(self._page(), (0, 0, 80, 60))

        assert not cleaned[40, 40]
        assert not cleaned[30:32, 60:62].any()

    def test_a_block_of_two_by_three_is_the_smallest_thing_kept(self) -> None:
        cleaned = tracer._sanitize_binary_image(self._page(), (0, 0, 80, 60))

        assert cleaned[30:33, 66:68].all()

    def test_everything_outside_the_content_rect_is_cleared(self) -> None:
        cleaned = tracer._sanitize_binary_image(self._page(), (0, 0, 30, 60))

        assert cleaned[20:24, 20:30].all()
        assert not cleaned[20:24, 30:40].any()


class TestRidgeMask:
    def test_a_valley_between_two_ridges_keeps_them_apart(self) -> None:
        """The gap is narrower than the closing brick, which would bridge it."""
        ridge = np.zeros((60, 120), dtype=np.float32)
        ridge[28:32, 10:50] = 1.0
        ridge[28:32, 62:110] = 1.0
        ridge[20:40, 52:60] = -1.0

        kept = tracer._ridge_mask(ridge, np.zeros(ridge.shape, dtype=np.uint8))

        assert kept[30, 20] and kept[30, 100]
        assert not kept[:, 52:60].any()


class TestHelpers:
    def test_a_gradient_does_not_depend_on_where_its_bands_are_cut(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gray = np.random.default_rng(2).integers(0, 256, (200, 150), dtype=np.uint8)
        monkeypatch.setattr(grid_filters, "_SOBEL_BAND_BYTES", 1 << 40)
        in_one_band = grid_filters.directional_gradient(gray, (0.6, 0.8))

        monkeypatch.setattr(grid_filters, "_SOBEL_BAND_BYTES", 1)

        np.testing.assert_array_equal(
            grid_filters.directional_gradient(gray, (0.6, 0.8)), in_one_band
        )

    def test_distance_map_holds_squared_distances_to_background_and_border(
        self,
    ) -> None:
        mask = np.zeros((7, 9), dtype=bool)
        mask[2:5, 2:7] = True

        sedm = tracer._squared_distance_map(mask)

        assert sedm[3, 4] == 4
        assert sedm[2, 2] == 1
        assert sedm[0, 0] == 0

    def test_the_image_border_counts_as_background(self) -> None:
        np.testing.assert_array_equal(
            tracer._squared_distance_map(np.ones((3, 3), dtype=bool)),
            [[1, 1, 1], [1, 4, 1], [1, 1, 1]],
        )

    def test_rectangles_are_scaled_with_position_and_size_rounded_separately(
        self,
    ) -> None:
        assert tracer._scale_rect((100, 50, 500, 300), 0.5, 0.5) == (50, 25, 250, 150)
        assert tracer._scale_rect((3, 3, 5, 5), 0.5, 0.5) == (2, 2, 3, 3)

    def test_mid_line_of_parallel_bounds_runs_half_way_between(self) -> None:
        line = tracer._mid_line(((0.0, 0.0), (0.0, 10.0)), ((10.0, 0.0), (10.0, 10.0)))

        assert line == ((5.0, 0.0), (5.0, 10.0))

    def test_mid_line_of_crossing_bounds_starts_at_the_crossing(self) -> None:
        line = tracer._mid_line(((0.0, 0.0), (10.0, 10.0)), ((10.0, 0.0), (0.0, 10.0)))

        assert line[0] == pytest.approx((5.0, 5.0))
        assert line[1][0] == pytest.approx(5.0)

    def test_seeds_lie_where_the_distance_map_peaks_along_the_middle_line(self) -> None:
        sedm = np.zeros((20, 40), dtype=np.int64)
        sedm[8:12, :] = np.array([[1], [4], [4], [1]])
        sedm[:, 10] = 0
        sedm[:, 30] = 0

        seeds = tracer._find_mid_line_seeds(sedm, ((0.0, 9.0), (39.0, 9.0)))

        assert seeds
        assert all(5 <= x <= 35 for x, _ in seeds)


def _brute_force_squared_distances(mask: np.ndarray) -> np.ndarray:
    """Squared distance of each ink pixel to the nearest background or border."""
    padded = np.pad(mask, 1, constant_values=False)
    background = np.argwhere(~padded)
    expected = np.zeros(mask.shape, dtype=np.int64)
    for y, x in np.argwhere(mask):
        offsets = background - (y + 1, x + 1)
        expected[y, x] = (offsets**2).sum(axis=1).min()
    return expected


class TestSquaredDistanceMapExactness:
    @pytest.mark.parametrize("seed", range(4))
    def test_it_matches_a_search_over_every_background_pixel(self, seed: int) -> None:
        mask = np.random.default_rng(seed).random((23, 31)) < 0.85

        sedm = tracer._squared_distance_map(mask)

        np.testing.assert_array_equal(sedm, _brute_force_squared_distances(mask))
        assert sedm.dtype == np.int32

    def test_distances_deep_inside_a_large_blob_are_exact(self) -> None:
        mask = np.zeros((420, 640), dtype=bool)
        mask[10:410, 20:620] = True
        yy, xx = np.mgrid[0:420, 0:640]
        nearest_edge = np.minimum.reduce([yy - 9, 410 - yy, xx - 19, 620 - xx])

        sedm = tracer._squared_distance_map(mask)

        np.testing.assert_array_equal(sedm, np.where(mask, nearest_edge**2, 0))


class TestRecordedDistanceMap:
    def test_the_distance_map_of_a_line_of_text_is_as_recorded(self) -> None:
        np.testing.assert_array_equal(
            tracer._squared_distance_map(recorded("walk_mask")),
            recorded("walk_sedm"),
        )


class TestFollowingARidge:
    """Traces to the right over a ridge map of 60 rows and 300 columns."""

    @staticmethod
    def _follow(ridges: np.ndarray, valley: np.ndarray, seed: tuple[int, int]) -> list:
        ridge = np.where(ridges, 1.0, np.where(valley, -1.0, 0.0)).astype(np.float32)
        steps = tracer._best_steps(ridge, ridges, seed[0], 280)
        bound = ((280.0, 0.0), (280.0, 60.0))
        return tracer._trace_towards_line(steps, ridges, bound, seed, True)

    @staticmethod
    def _maps() -> tuple[np.ndarray, np.ndarray]:
        ridges = np.zeros((60, 300), dtype=bool)
        ridges[18:23, 10:290] = True
        return ridges, np.zeros_like(ridges)

    def test_a_trace_passes_a_deeper_spur_that_leads_nowhere(self) -> None:
        ridges, valley = self._maps()
        for x in range(100, 115):
            ridges[18 : 26 + x - 100, x] = True

        cells = self._follow(ridges, valley, (40, 20))

        assert cells[-1][0] == 280
        assert 18 <= cells[-1][1] < 23

    def test_a_trace_crosses_the_gap_between_two_words(self) -> None:
        ridges, valley = self._maps()
        ridges[:, 120:150] = False

        assert self._follow(ridges, valley, (40, 20))[-1][0] == 280

    @pytest.mark.parametrize("has_valley", [True, False])
    def test_a_trace_ends_with_a_short_line_and_does_not_join_the_next(
        self, has_valley: bool
    ) -> None:
        ridges, valley = self._maps()
        ridges[:, 120:] = False
        ridges[43:48, 10:290] = True
        valley[28:38, 10:290] = has_valley

        assert self._follow(ridges, valley, (40, 20))[-1] == (119, 20)


class TestSeparatingLines:
    XS = np.arange(100)

    def _trace(self, rows: np.ndarray | int) -> np.ndarray:
        return np.column_stack([self.XS, np.broadcast_to(rows, 100)])

    def test_two_traces_of_one_line_become_one(self) -> None:
        first = self._trace(20)
        second = self._trace(np.where(self.XS < 50, 26, 20))
        below = self._trace(60)

        kept = tracer._separate_lines([first, second, below])

        assert [int(line[0, 1]) for line in kept] == [20, 60]

    def test_traces_along_the_top_and_foot_of_large_letters_are_dropped(self) -> None:
        top = self._trace(20)
        foot = self._trace(np.where(self.XS < 50, 60, 20))

        assert tracer._separate_lines([top, foot]) == []

    def test_lines_in_two_columns_of_text_are_both_kept(self) -> None:
        left = np.column_stack([self.XS, np.full(100, 40)])
        right = np.column_stack([self.XS + 200, np.full(100, 40)])

        assert len(tracer._separate_lines([left, right])) == 2
