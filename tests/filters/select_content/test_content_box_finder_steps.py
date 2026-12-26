"""Tests for the individual steps of the content box finder."""

import tracemalloc

import cv2
import numpy as np
import pytest

from scantailor.filters.select_content import content_box_finder as finder
from scantailor.filters.select_content.content_box_finder import Rect
from scantailor.imageproc.binarize import binarize_wolf
from scantailor.imageproc.binary_morphology import seed_fill
from tests.filters.select_content.test_content_rect_pages import _page


def _mask(shape: tuple[int, int], *boxes: tuple[int, int, int, int]) -> np.ndarray:
    """Return a mask that is True in each (top, bottom, left, right) box."""
    mask = np.zeros(shape, dtype=bool)
    for top, bottom, left, right in boxes:
        mask[top:bottom, left:right] = True
    return mask


def _gray(ink: np.ndarray) -> np.ndarray:
    """Return a page with dark ink on light paper."""
    return np.where(ink, np.uint8(30), np.uint8(240))


class TestRect:
    def test_size_counts_both_edges(self) -> None:
        rect = Rect(left=2, top=3, right=5, bottom=9)

        assert (rect.width, rect.height, rect.area) == (4, 7, 28)

    def test_rect_with_crossed_edges_is_empty(self) -> None:
        rect = Rect(left=4, top=0, right=3, bottom=9)

        assert rect.is_empty
        assert rect.area == 0

    def test_window_selects_the_covered_pixels(self) -> None:
        image = np.arange(30).reshape(5, 6)

        window = Rect(left=1, top=2, right=3, bottom=3).window()

        assert image[window].tolist() == [[13, 14, 15], [19, 20, 21]]


class TestOpen:
    @pytest.mark.parametrize("surroundings_are_ink", [False, True])
    @pytest.mark.parametrize("size", [(6, 4), (5, 3)])
    def test_matches_opencv_erosion_then_dilation_around_one_anchor(
        self, size, surroundings_are_ink
    ) -> None:
        """An even brick is drawn back a pixel right of, or below, where it fits."""
        ink = np.random.default_rng(sum(size)).random((30, 36)) < 0.9
        brick = cv2.getStructuringElement(cv2.MORPH_RECT, size)
        border = (
            {}
            if surroundings_are_ink
            else {
                "borderType": cv2.BORDER_CONSTANT,
                "borderValue": 0,
            }
        )
        eroded = cv2.erode(ink.view(np.uint8), brick, **border)

        opened = finder._open(ink, size, surroundings_are_ink)

        assert np.array_equal(opened, cv2.dilate(eroded, brick, **border).view(bool))


class TestFindShadows:
    def test_long_bar_touching_the_border_is_a_shadow(self) -> None:
        ink = _mask((400, 300), (0, 400, 0, 20))

        shadows = finder._find_shadows(ink, _gray(ink))

        assert np.array_equal(shadows, ink)

    def test_narrow_bar_is_a_shadow_only_when_it_touches_the_border(self) -> None:
        touching = _mask((400, 300), (0, 400, 0, 10))
        detached = _mask((400, 300), (0, 400, 3, 13))

        assert finder._find_shadows(touching, _gray(touching)).all(axis=0)[:10].all()
        assert not finder._find_shadows(detached, _gray(detached)).any()

    def test_text_sized_marks_are_not_shadows(self) -> None:
        ink = _mask((400, 300), (100, 112, 50, 90), (140, 152, 50, 120))

        assert not finder._find_shadows(ink, _gray(ink)).any()

    def test_border_shadow_keeps_small_marks_beside_it_out(self) -> None:
        ink = _mask((400, 300), (0, 400, 0, 20), (100, 112, 100, 140))

        shadows = finder._find_shadows(ink, _gray(ink))

        assert shadows[:, :20].all()
        assert not shadows[100:112, 100:140].any()

    def test_dark_picture_away_from_the_border_is_not_a_shadow(self) -> None:
        ink = _mask((800, 600), (100, 300, 100, 500))

        assert not finder._find_shadows(ink, _gray(ink)).any()

    @pytest.mark.parametrize(
        "ink",
        [
            _mask((800, 600), (100, 700, 500, 520)),
            _mask((1200, 900), (4, 1196, 3, 160)),
            _mask((800, 600), (100, 700, 100, 500))
            & ~_mask((800, 600), (120, 680, 120, 480)),
        ],
        ids=["thin", "wide-beside-the-border", "outline-around-paper"],
    )
    def test_dark_strip_away_from_the_border_is_a_shadow(self, ink) -> None:
        assert np.array_equal(finder._find_shadows(ink, _gray(ink)), ink)


class TestTrimBlocksToContent:
    def test_block_shrinks_to_its_content(self) -> None:
        blocks = _mask((40, 40), (5, 35, 5, 35))
        content = _mask((40, 40), (10, 12, 8, 20))

        trimmed = finder._trim_blocks_to_content(content, blocks)

        assert np.array_equal(trimmed, _mask((40, 40), (10, 12, 8, 20)))

    def test_block_without_content_disappears(self) -> None:
        blocks = _mask((40, 40), (5, 15, 5, 15), (25, 35, 25, 35))
        content = _mask((40, 40), (28, 30, 28, 30))

        trimmed = finder._trim_blocks_to_content(content, blocks)

        assert not trimmed[:20].any()
        assert trimmed[28:30, 28:30].all()

    def test_no_blocks_gives_no_blocks(self) -> None:
        content = _mask((10, 10), (2, 4, 2, 4))

        assert not finder._trim_blocks_to_content(
            content, np.zeros((10, 10), dtype=bool)
        ).any()

    def test_block_keeps_only_its_own_pixels_where_another_reaches_in(self) -> None:
        """An L-shaped block's box covers a separate block, which keeps its own box."""
        blocks = _mask((40, 40), (2, 30, 2, 6), (26, 30, 2, 30), (10, 20, 10, 20))
        content = _mask((40, 40), (3, 4, 3, 4), (28, 29, 28, 29), (12, 13, 12, 13))

        trimmed = finder._trim_blocks_to_content(content, blocks)

        assert np.array_equal(
            trimmed, _mask((40, 40), (3, 29, 3, 6), (26, 29, 3, 29), (12, 13, 12, 13))
        )

    @pytest.mark.parametrize("seed", [0, 1, 4, 6])
    def test_matches_a_label_by_label_reference_on_a_seeded_page(
        self, seed: int
    ) -> None:
        ink = _page(seed) < 128
        blocks = cv2.dilate(ink.view(np.uint8), np.ones((3, 7), np.uint8)).view(bool)
        content = ink & (np.random.default_rng(seed).random(ink.shape) < 0.5)
        count, labels = cv2.connectedComponents(blocks.view(np.uint8), connectivity=4)
        rows, cols = np.nonzero(content & (labels > 0))
        owner = labels[rows, cols]
        first_row = np.full(count, np.iinfo(np.int64).max)
        first_col = first_row.copy()
        last_row = np.full(count, -1)
        last_col = last_row.copy()
        np.minimum.at(first_row, owner, rows)
        np.minimum.at(first_col, owner, cols)
        np.maximum.at(last_row, owner, rows)
        np.maximum.at(last_col, owner, cols)
        expected = np.zeros_like(blocks)
        for label in np.unique(owner):
            box = (
                slice(first_row[label], last_row[label] + 1),
                slice(first_col[label], last_col[label] + 1),
            )
            expected[box] |= labels[box] == label

        assert count > 20
        assert np.array_equal(finder._trim_blocks_to_content(content, blocks), expected)


class TestRemoveBlocksTouchingBorders:
    def test_block_on_the_border_is_removed(self) -> None:
        blocks = _mask((80, 80), (0, 10, 30, 50), (30, 40, 30, 50))

        kept = finder._remove_blocks_touching_borders(blocks)

        assert not kept[:10].any()
        assert kept[30:40, 30:50].all()

    def test_flood_stops_a_quarter_of_the_image_in(self) -> None:
        blocks = _mask((80, 80), (0, 80, 10, 14))  # Runs the full height.

        kept = finder._remove_blocks_touching_borders(blocks)

        # Reach is 20 rows from each end, so the middle survives.
        assert not kept[:20].any()
        assert not kept[-20:].any()
        assert kept[30:50, 10:14].all()

    def test_blocks_away_from_the_border_are_untouched(self) -> None:
        blocks = _mask((80, 80), (20, 40, 20, 40))

        assert np.array_equal(finder._remove_blocks_touching_borders(blocks), blocks)


class TestDistanceToInk:
    def test_distance_is_euclidean_within_2_percent_in_every_direction(self):
        ink = np.zeros((401, 401), dtype=bool)
        ink[200, 200] = True
        rows, cols = np.indices(ink.shape)
        far = ~ink

        distance = finder._distance_to_ink(ink)

        exact = np.hypot(rows - 200, cols - 200)
        assert distance[200, 200] == 0
        assert np.abs(distance[far] / exact[far] - 1).max() < 0.02

    def test_selected_borders_lie_one_pixel_outside(self) -> None:
        ink = np.zeros((6, 20), dtype=bool)

        distance = finder._distance_to_ink(ink, left=True)

        assert distance[2, 0] == pytest.approx(1.0)
        assert distance[2, 9] == pytest.approx(10.0)

    def test_nothing_to_measure_to_gives_a_huge_distance(self) -> None:
        distance = finder._distance_to_ink(np.zeros((5, 5), dtype=bool))

        assert (distance > 1000).all()


class TestGarbageDistances:
    @pytest.mark.parametrize("horizontal_edges", [False, True])
    @pytest.mark.parametrize(
        "area", [(3, 40, 30, 70), (60, 5, 110, 20), (0, 0, 119, 89)]
    )
    def test_distances_in_an_area_are_those_of_the_whole_page(
        self, area, horizontal_edges
    ) -> None:
        image = np.random.default_rng(4).random((90, 120)) < 0.002
        garbage = finder._Garbage(image, horizontal_edges)
        whole = finder._distance_to_ink(
            image,
            left=not horizontal_edges,
            right=not horizontal_edges,
            top=horizontal_edges,
            bottom=horizontal_edges,
        )
        rect = Rect(*area)

        assert garbage.distances(rect) == pytest.approx(whole[rect.window()], abs=1e-4)

    def test_distances_below_the_reach_are_right_and_the_others_at_least_it(self):
        image = np.random.default_rng(5).random((90, 120)) < 0.001
        whole = finder._distance_to_ink(image, top=True, bottom=True)
        rect = Rect(20, 30, 100, 60)

        near = finder._Garbage(image, True).distances(rect, reach=12)

        right = whole[rect.window()] < 12
        assert right.any()
        assert not right.all()
        assert near[right] == pytest.approx(whole[rect.window()][right], abs=1e-4)
        assert (near[~right] >= 12).all()


class TestUltimateErodedPoints:
    def test_hole_inside_a_mark_has_a_peak_at_its_centre(self) -> None:
        content = _mask((31, 31), (5, 26, 5, 26))
        content[10:21, 10:21] = False

        peaks = finder._ultimate_eroded_points(content)

        assert peaks[15, 15]
        assert peaks.sum() == 1

    def test_open_gap_between_marks_has_no_peak(self) -> None:
        content = _mask((21, 41), (5, 16, 5, 9), (5, 16, 31, 35))

        assert not finder._ultimate_eroded_points(content).any()

    def test_no_ink_gives_no_peaks(self) -> None:
        assert not finder._ultimate_eroded_points(np.zeros((9, 9), dtype=bool)).any()

    def test_peaks_do_not_depend_on_where_the_bands_are_cut(self, monkeypatch) -> None:
        content = np.random.default_rng(4).random((300, 200)) < 0.05
        monkeypatch.setattr(finder, "_PEAK_BAND_BYTES", 1 << 40)
        in_one_band = finder._ultimate_eroded_points(content)

        monkeypatch.setattr(finder, "_PEAK_BAND_BYTES", 1)

        assert in_one_band.any()
        assert np.array_equal(finder._ultimate_eroded_points(content), in_one_band)

    def test_peaks_of_a_page_are_found_within_12_bytes_a_pixel(
        self, one_opencv_thread
    ) -> None:
        content = np.random.default_rng(4).random((1200, 900)) < 0.05

        tracemalloc.start()
        finder._ultimate_eroded_points(content)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        assert peak <= 12 * content.size


class TestTextLines:
    def test_valley_between_two_lines_splits_them(self) -> None:
        rows = np.array([0, 8, 9, 10, 9, 8, 1, 8, 9, 10, 9, 8, 0], dtype=np.int64)

        ranges = finder._split_text_lines(rows)

        assert len(ranges) == 2
        assert sorted(ranges)[0][1] < 6 < sorted(ranges)[1][0]

    def test_flat_histogram_is_not_split(self) -> None:
        rows = np.full(14, 9, dtype=np.int64)

        assert finder._split_text_lines(rows) == [(0, 13)]

    def test_short_range_is_dropped(self) -> None:
        assert finder._split_text_lines(np.array([3, 4, 3], dtype=np.int64)) == []

    def test_row_of_ringed_words_is_text(self) -> None:
        content = np.zeros((30, 260), dtype=bool)
        for start in range(4, 250, 24):
            content[8:22, start : start + 16] = True
            content[11:19, start + 3 : start + 13] = False
        blocks = np.ones_like(content)

        text = finder._estimate_text_mask(content, blocks)

        assert text[10:20].any()

    def test_pixels_per_row_match_a_plain_count(self):
        """The first row holds more pixels than a byte counts."""
        mask = np.random.default_rng(4).random((3, 700)) < 0.6
        mask[0] = True

        assert finder._pixels_per_row(mask).tolist() == mask.sum(axis=1).tolist()

    def test_words_inside_the_box_of_another_block_are_not_its_text(self):
        content = np.zeros((60, 460), dtype=bool)
        for start in range(214, 450, 24):
            content[8:22, start : start + 16] = True
            content[11:19, start + 3 : start + 13] = False
        around = _mask(content.shape, (0, 60, 0, 200), (40, 60, 0, 460))
        own = _mask(content.shape, (2, 30, 214, 460), (2, 14, 210, 214))

        text = finder._estimate_text_mask(content, around | own)

        whole_rows = np.flatnonzero(text[:, 214:].all(axis=1))
        # The line reaches 6 rows beyond the words on both sides.
        assert whole_rows.tolist() == list(range(8 - 6, 22 + 6))
        assert not text[~own].any()

    def test_solid_block_is_not_text(self) -> None:
        content = np.ones((30, 260), dtype=bool)

        assert not finder._estimate_text_mask(content, np.ones_like(content)).any()

    def test_ink_without_blocks_is_not_text(self) -> None:
        content = np.ones((30, 60), dtype=bool)

        assert not finder._estimate_text_mask(content, np.zeros_like(content)).any()

    def test_peaks_are_only_sought_for_a_block_that_holds_a_line(self, monkeypatch):
        sought = []
        monkeypatch.setattr(
            finder,
            "_ultimate_eroded_points",
            lambda content: sought.append(1) or np.zeros_like(content),
        )
        solid = np.ones((30, 260), dtype=bool)
        ringed = np.zeros_like(solid)
        for start in range(4, 250, 24):
            ringed[8:22, start : start + 16] = True
            ringed[11:19, start + 3 : start + 13] = False

        finder._estimate_text_mask(solid, np.ones_like(solid))
        assert sought == []
        finder._estimate_text_mask(ringed, np.ones_like(ringed))
        assert sought == [1]


def _edge_seeds(garbage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the vertical and horizontal seeds of garbage without long runs."""
    horizontal = np.zeros_like(garbage)
    horizontal[[0, -1]] = garbage[[0, -1]]
    vertical = np.zeros_like(garbage)
    vertical[:, [0, -1]] = garbage[:, [0, -1]]
    return vertical & ~horizontal, horizontal


class TestSegmentGarbage:
    def test_vertical_bar_belongs_to_the_vertical_class(self) -> None:
        garbage = _mask((400, 300), (0, 400, 0, 20))

        vertical, horizontal = finder._segment_garbage(garbage)

        assert vertical[1:-1, :20].all()
        assert not horizontal[100:300, :20].any()

    def test_horizontal_bar_belongs_to_the_horizontal_class(self) -> None:
        garbage = _mask((300, 400), (0, 20, 0, 400))

        vertical, horizontal = finder._segment_garbage(garbage)

        assert horizontal[:20, 1:-1].all()
        assert not vertical[:20, 100:300].any()

    def test_unattached_garbage_joins_both_classes(self) -> None:
        garbage = _mask((300, 300), (100, 110, 100, 110))

        vertical, horizontal = finder._segment_garbage(garbage)

        assert vertical[100:110, 100:110].all()
        assert horizontal[100:110, 100:110].all()

    def test_pixel_as_far_from_both_kinds_of_seed_is_horizontal(self) -> None:
        """A diagonal from a top-edge seed to a left-edge seed, split at its middle."""
        garbage = np.zeros((21, 21), dtype=bool)
        for step in range(11):
            garbage[step, 10 - step] = True

        vertical, horizontal = finder._segment_garbage(garbage)

        rows = np.arange(11)
        assert horizontal[rows, 10 - rows].tolist() == [True] * 6 + [False] * 5
        assert vertical[rows, 10 - rows].tolist() == [False] * 6 + [True] * 5

    @pytest.mark.parametrize("seed", range(4))
    def test_garbage_joins_the_nearest_kind_of_seed(self, seed: int) -> None:
        """Brute-force nearest seeds on blobs that touch the edges of a small image.

        A pixel almost as far from one kind as from the other may join either.
        """
        rng = np.random.default_rng(seed)
        garbage = cv2.dilate(
            (rng.random((40, 50)) < 0.03).view(np.uint8), np.ones((5, 5), np.uint8)
        ).view(bool)
        vertical_seeds, horizontal_seeds = _edge_seeds(garbage)

        vertical, horizontal = finder._segment_garbage(garbage)

        rows, cols = np.indices(garbage.shape)

        def distance_to(seeds: np.ndarray) -> np.ndarray:
            seed_rows, seed_cols = np.nonzero(seeds)
            if seed_rows.size == 0:
                return np.full(garbage.shape, np.inf)
            return np.hypot(
                rows[..., None] - seed_rows, cols[..., None] - seed_cols
            ).min(axis=-1)

        to_vertical = distance_to(vertical_seeds)
        to_horizontal = distance_to(horizontal_seeds)
        reached = seed_fill(vertical_seeds | horizontal_seeds, garbage)
        clearly_vertical = reached & (to_vertical < 0.96 * to_horizontal)
        clearly_horizontal = reached & (to_horizontal < 0.96 * to_vertical)
        assert clearly_vertical.any() and clearly_horizontal.any()
        assert np.array_equal(vertical & reached, reached & ~horizontal)
        assert vertical[clearly_vertical].all()
        assert horizontal[clearly_horizontal].all()

    def test_garbage_in_a_corner_splits_as_distances_over_the_whole_area_say(self):
        garbage = np.zeros((90, 80), dtype=bool)
        dots = np.random.default_rng(0).random((45, 40)) < 0.03
        garbage[45:, 40:] = cv2.dilate(dots.view(np.uint8), np.ones((5, 5), np.uint8))
        vertical_seeds, horizontal_seeds = _edge_seeds(garbage)
        reached = seed_fill(vertical_seeds | horizontal_seeds, garbage)
        nearer_vertical = finder._distance_to_seeds(
            vertical_seeds
        ) < finder._distance_to_seeds(horizontal_seeds)

        vertical, horizontal = finder._segment_garbage(garbage)

        assert np.array_equal(vertical, garbage & (nearer_vertical | ~reached))
        assert np.array_equal(horizontal, garbage & ~(nearer_vertical & reached))


class TestTrim:
    def test_far_blob_beside_a_shadow_is_trimmed_away(self) -> None:
        content = _mask((200, 300), (50, 150, 100, 280), (50, 150, 0, 8))
        blocks = content.copy()
        garbage = (
            finder._Garbage(np.zeros((200, 300), dtype=bool), True),
            finder._Garbage(_mask((200, 300), (0, 200, 0, 8)), False),
        )
        text = _mask((200, 300), (50, 150, 100, 280))

        area = Rect(0, 50, 279, 149)
        trimmed = finder._trim_side("left", content, blocks, text, area, garbage)

        assert trimmed.left == 100

    def test_rectangle_that_would_lose_most_of_its_area_is_kept(self) -> None:
        content = _mask((200, 300), (50, 150, 0, 150), (50, 150, 200, 210))
        blocks = content.copy()
        garbage = (
            finder._Garbage(np.zeros((200, 300), dtype=bool), True),
            finder._Garbage(np.zeros((200, 300), dtype=bool), False),
        )
        text = np.zeros_like(content)

        area = Rect(0, 50, 209, 149)
        trimmed = finder._trim_side("right", content, blocks, text, area, garbage)

        assert trimmed == area or trimmed.right == 209


def _letters(*boxes: tuple[int, int, int, int], stroke: int = 2) -> np.ndarray:
    """Draw letters O.

    Args:
        *boxes (tuple[int, int, int, int]): Left, top, width and height of each.
        stroke (int): Thickness of the strokes in pixels.

    Returns:
        numpy.ndarray of numpy.bool: Mask of 60 x 80 px.
    """
    ink = np.zeros((60, 80), dtype=bool)
    for left, top, width, height in boxes:
        ink[top : top + height, left : left + width] = True
        ink[
            top + stroke : top + height - stroke, left + stroke : left + width - stroke
        ] = False
    return ink


class TestLetterShapes:
    @pytest.mark.parametrize(
        "ink",
        [
            pytest.param(_letters((5, 5, 9, 12), (64, 5, 9, 12)), id="50_px_apart"),
            pytest.param(
                _letters((5, 5, 9, 12), (15, 5, 9, 12), stroke=3)
                | _mask((60, 80), (9, 12, 13, 16)),
                id="joined_over_3_rows",
            ),
        ],
    )
    def test_two_letters_side_by_side_are_a_line(self, ink):
        assert finder._is_line_of_letters(ink)

    @pytest.mark.parametrize(
        "ink",
        [
            pytest.param(_letters((5, 5, 9, 12), (65, 5, 9, 12)), id="51_px_apart"),
            pytest.param(_letters((5, 5, 9, 12), (17, 14, 9, 12)), id="on_two_levels"),
            pytest.param(_letters((5, 5, 7, 7), (14, 5, 7, 7), stroke=1), id="7_px"),
            pytest.param(
                _mask((60, 80), (5, 17, 5, 8), (5, 17, 11, 14)), id="strokes_only"
            ),
        ],
    )
    def test_other_marks_are_no_line(self, ink):
        assert not finder._is_line_of_letters(ink)

    def test_the_rim_of_a_punch_hole_is_no_line(self):
        """It is 6 mm wide, drawn at 300 dpi and scaled to the 150 of the finder."""
        page = np.full((160, 160), 235, np.uint8)
        cv2.circle(page, (80, 80), 35, 40, 2, cv2.LINE_AA)
        page = cv2.resize(page, (80, 80), interpolation=cv2.INTER_AREA)

        assert not finder._is_line_of_letters(finder._binarize(page))

    @pytest.mark.parametrize("end", [(31, 38), (27, 33), (22, 29), (10, 26)])
    def test_a_straight_scratch_is_no_letter_at_any_angle(self, end):
        ink = cv2.line(np.zeros((60, 80), np.uint8), (10, 50), end, 1, 2) > 0

        assert not finder._find_letters(ink)[1].any()

    def test_a_dense_column_of_letters_takes_little_memory(self):
        """A table with an entry for each pair of its 7,000 letters takes 50 MB."""
        letter = np.pad(_letters((0, 0, 7, 9), stroke=1)[:9, :7], ((0, 3), (0, 1)))
        ink = np.tile(letter, (200, 35))

        tracemalloc.start()
        try:
            assert finder._is_line_of_letters(ink)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        assert peak < 20_000_000


class TestBinarize:
    def test_uses_the_wolf_defaults_of_the_c_plus_plus_finder(self) -> None:
        """Window 51, bounds 50 and 254 and coefficient 0.3."""
        rng = np.random.default_rng(3)
        gray = rng.integers(40, 256, size=(120, 140), dtype=np.uint8)
        gray[30:50, 20:100] = 90

        expected = binarize_wolf(gray, 51, k=0.3, lower_bound=50, upper_bound=254) == 0

        assert np.array_equal(finder._binarize(gray), expected)
