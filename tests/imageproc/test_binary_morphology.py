"""Opening by rectangles, seed fill and hit-miss replacement on bilevel images."""

import cv2
import numpy as np
import pytest

from scantailor.filters.output.generator import _EDGE_SMOOTHING_PATTERNS
from scantailor.imageproc import binary_morphology
from scantailor.imageproc.binary_morphology import (
    all_directions,
    hit_miss_replace,
    open_brick,
    seed_fill,
    touching_border,
)
from scantailor.imageproc.packed_mask import PackedMask


def _blobs(height: int, width: int, seed: int) -> np.ndarray:
    """Random rectangles, some reaching the border."""
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width), dtype=bool)
    for _ in range(25):
        y0 = int(rng.integers(-5, height))
        x0 = int(rng.integers(-5, width))
        image[
            max(0, y0) : y0 + int(rng.integers(1, 25)),
            max(0, x0) : x0 + int(rng.integers(1, 30)),
        ] = True
    return image


class TestOpenBrick:
    @pytest.mark.parametrize("black_surroundings", [False, True])
    @pytest.mark.parametrize(
        ("width", "height"), [(4, 1), (1, 4), (7, 3), (20, 6), (6, 20), (3, 3), (1, 1)]
    )
    def test_opening_never_adds_pixels_and_a_second_opening_changes_nothing(
        self, width: int, height: int, black_surroundings: bool
    ) -> None:
        image = _blobs(70, 90, seed=width * 31 + height)

        once = open_brick(image, width, height, black_surroundings=black_surroundings)
        twice = open_brick(once, width, height, black_surroundings=black_surroundings)

        assert not (once & ~image).any()
        np.testing.assert_array_equal(twice, once)

    @pytest.mark.parametrize("black_surroundings", [False, True])
    def test_every_pixel_kept_lies_in_a_brick_that_fits_the_black(
        self, black_surroundings: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Several strips of a few rows, which images this small do not get.
        monkeypatch.setattr(binary_morphology, "_WINDOWS_STRIP_BYTES", 1000)
        width, height = 7, 3
        image = _blobs(70, 90, seed=5)
        image[:2, 10:30] = image[-2:, 30:50] = True
        image[20:30, :5] = image[40:50, -5:] = True
        padded = np.pad(
            image,
            ((height, height), (width, width)),
            constant_values=black_surroundings,
        )
        fits = np.zeros_like(padded)
        for y in range(padded.shape[0] - height + 1):
            for x in range(padded.shape[1] - width + 1):
                if padded[y : y + height, x : x + width].all():
                    fits[y : y + height, x : x + width] = True
        expected = fits[height:-height, width:-width] & image

        got = open_brick(image, width, height, black_surroundings=black_surroundings)

        np.testing.assert_array_equal(got, expected)

    def test_a_brick_of_one_pixel_keeps_the_image(self) -> None:
        image = _blobs(30, 40, seed=2)

        np.testing.assert_array_equal(open_brick(image, 1, 1), image)

    def test_a_bar_shorter_than_the_brick_disappears(self) -> None:
        image = np.zeros((5, 20), dtype=bool)
        image[2, 3:6] = True
        image[2, 10:15] = True

        got = open_brick(image, 4, 1)

        assert np.flatnonzero(got[2]).tolist() == [10, 11, 12, 13, 14]

    def test_a_bar_at_the_border_survives_only_with_black_surroundings(self) -> None:
        image = np.zeros((5, 20), dtype=bool)
        image[2, 0:3] = True

        assert not open_brick(image, 4, 1).any()
        assert open_brick(image, 4, 1, black_surroundings=True)[2, 0:3].all()

    def test_does_not_modify_its_input(self) -> None:
        image = _blobs(30, 30, seed=1)
        before = image.copy()

        open_brick(image, 5, 5)

        np.testing.assert_array_equal(image, before)


class TestSeedFill:
    @pytest.mark.parametrize("seed", range(4))
    def test_fills_whole_components_that_hold_a_seed_and_nothing_else(
        self, seed: int
    ) -> None:
        mask = _blobs(60, 70, seed=seed)
        rng = np.random.default_rng(seed)
        seeds = rng.random(mask.shape) < 0.01

        got = seed_fill(seeds, mask)

        assert not (got & ~mask).any()
        assert (got[seeds & mask]).all()
        _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        for label in np.unique(labels[mask]):
            component = labels == label
            assert got[component].all() == (seeds & component).any()
            assert got[component].any() == got[component].all()

    def test_a_diagonal_only_link_joins_two_blocks(self) -> None:
        mask = np.zeros((6, 6), dtype=bool)
        mask[0:3, 0:3] = True
        mask[3:6, 3:6] = True
        seeds = np.zeros_like(mask)
        seeds[0, 0] = True

        got = seed_fill(seeds, mask)

        np.testing.assert_array_equal(got, mask)

    def test_keeps_whole_components_and_joins_diagonal_neighbours(self) -> None:
        mask = np.zeros((4, 6), dtype=bool)
        mask[0, 0] = mask[1, 1] = mask[2, 2] = True
        mask[3, 5] = True
        seeds = np.zeros_like(mask)
        seeds[2, 2] = True

        got = seed_fill(seeds, mask)

        assert got.sum() == 3
        assert not got[3, 5]

    def test_a_seed_outside_the_mask_grows_nothing(self) -> None:
        mask = np.zeros((3, 3), dtype=bool)
        mask[0, 0] = True
        seeds = np.zeros_like(mask)
        seeds[2, 2] = True

        assert not seed_fill(seeds, mask).any()


@pytest.mark.parametrize("limit", [("_MOST_FLOODS", 1), ("_MOST_SEED_RUNS", 0)])
def test_seed_fill_by_labelling_gives_what_flooding_gives(limit, monkeypatch):
    mask = _blobs(120, 150, seed=3)
    seed = np.zeros_like(mask)
    seed[::9, ::7] = True
    flooded = seed_fill(seed, mask)
    assert 0 < np.count_nonzero(flooded) < np.count_nonzero(mask)
    monkeypatch.setattr(binary_morphology, *limit)
    assert np.array_equal(seed_fill(seed, mask), flooded)


def test_transposed_masks_fill_as_their_copies_do():
    mask = _blobs(120, 150, seed=3)
    seed = np.zeros_like(mask)
    seed[60] = True

    assert np.array_equal(seed_fill(seed.T, mask.T), seed_fill(seed, mask).T)
    assert np.array_equal(touching_border(mask.T), touching_border(mask).T)


def test_touching_border_keeps_the_components_with_a_pixel_on_the_border():
    mask = _blobs(120, 150, seed=0)
    frame = np.zeros_like(mask)
    frame[0, :] = frame[-1, :] = frame[:, 0] = frame[:, -1] = True
    touching = touching_border(mask)
    assert np.array_equal(touching, seed_fill(frame, mask))
    assert 0 < np.count_nonzero(touching) < np.count_nonzero(mask)


@pytest.mark.parametrize("shape", [(70_000, 8), (8, 70_000)])
def test_components_past_65535_pixels_are_filled_and_told_from_inner_ones(shape):
    mask = np.zeros(shape, dtype=bool)
    along = mask if shape[0] > shape[1] else mask.T
    along[66_000:, 3] = True
    seed = np.zeros_like(mask)
    (seed if shape[0] > shape[1] else seed.T)[66_500, 3] = True
    expected = mask.copy()
    along[100:110, 3] = True

    assert np.array_equal(seed_fill(seed, mask), expected)
    assert np.array_equal(touching_border(mask), expected)


def test_touching_border_follows_a_diagonal_link_and_leaves_inner_pixels():
    mask = np.zeros((6, 6), dtype=bool)
    mask[0, 0] = mask[1, 1] = mask[3, 3] = True

    assert np.argwhere(touching_border(mask)).tolist() == [[0, 0], [1, 1]]


def test_seed_fill_of_an_empty_image_is_empty():
    empty = np.zeros((0, 4), dtype=bool)

    assert seed_fill(empty, empty).shape == (0, 4)


def _speckled(height: int, width: int, seed: int) -> np.ndarray:
    """Make half the pixels black at random, so matches crowd and overlap.

    Args:
        height (int): Rows.
        width (int): Columns.
        seed (int): Seed for the random generator, so a failure repeats.

    Returns:
        np.ndarray: (height, width) bool image, True for black.
    """
    return np.random.default_rng(seed).random((height, width)) < 0.5


def _replaced_by_definition(black: np.ndarray, pattern: tuple[str, ...]) -> np.ndarray:
    """``hit_miss_replace`` as its docstring states it, one placement at a time.

    Args:
        black (np.ndarray): (H, W) bool image, True for black.
        pattern (tuple[str, ...]): Rows of the pattern, top to bottom.

    Returns:
        np.ndarray: The image with every match's ``+`` cells made black and then
        its ``-`` cells made white, all matches found on ``black``.
    """
    rows, cols = len(pattern), len(pattern[0])
    h, w = black.shape
    padded = np.pad(black, ((rows, rows), (cols, cols)))
    plus = np.zeros_like(padded)
    minus = np.zeros_like(padded)
    cells = [
        (y, x, cell)
        for y, row in enumerate(pattern)
        for x, cell in enumerate(row)
        if cell != "?"
    ]
    for top in range(h + rows + 1):
        for left in range(w + cols + 1):
            if all(padded[top + y, left + x] == (cell in "X-") for y, x, cell in cells):
                for y, x, cell in cells:
                    plus[top + y, left + x] |= cell == "+"
                    minus[top + y, left + x] |= cell == "-"
    return ((padded | plus) & ~minus)[rows : rows + h, cols : cols + w]


def _replaced(black: np.ndarray, *patterns: tuple[str, ...]) -> np.ndarray:
    """Run ``hit_miss_replace`` on an image that is not packed.

    Args:
        black (np.ndarray): (H, W) bool image, True for black.
        *patterns (tuple[str, ...]): Patterns in the order to apply them.

    Returns:
        np.ndarray: The recoloured (H, W) bool image.
    """
    return hit_miss_replace(PackedMask.of(black), patterns).unpacked()


def _turned(pattern: tuple[str, ...], quarter_turns: int) -> tuple[str, ...]:
    """``pattern`` turned counter-clockwise by ``quarter_turns`` quarter turns.

    Args:
        pattern (tuple[str, ...]): Rows of the pattern, top to bottom.
        quarter_turns (int): Counter-clockwise quarter turns; negative turns clockwise.

    Returns:
        tuple[str, ...]: Rows of the turned pattern.
    """
    grid = np.rot90(np.array([list(row) for row in pattern]), quarter_turns)
    return tuple("".join(row) for row in grid)


_SMOOTHING_PATTERNS = pytest.mark.parametrize(
    "pattern",
    _EDGE_SMOOTHING_PATTERNS,
    ids=[f"pattern{i}" for i in range(len(_EDGE_SMOOTHING_PATTERNS))],
)


def test_all_directions_turns_clockwise_then_upside_down_then_counter_clockwise():
    assert all_directions(("X-", " ?")) == [
        ("X-", " ?"),
        (" X", "?-"),
        ("? ", "-X"),
        ("-?", "X "),
    ]


class TestHitMissReplace:
    @pytest.mark.parametrize(
        "pattern",
        [_EDGE_SMOOTHING_PATTERNS[0], _EDGE_SMOOTHING_PATTERNS[5]],
        ids=["pattern0", "pattern5"],
    )
    @pytest.mark.parametrize("width", [40, 64, 70])
    def test_recolours_the_marked_cells_of_every_match_found_before_any_change(
        self, pattern, width
    ):
        """The other smoothing patterns are too large to match in noise."""
        image = _speckled(30, width, seed=width)
        expected = _replaced_by_definition(image, pattern)
        assert (expected != image).any()

        np.testing.assert_array_equal(_replaced(image, pattern), expected)

    def test_each_pattern_works_on_the_result_of_the_one_before(self):
        image = np.array([[True, True, False]])

        assert not _replaced(image, ("X-",), ("-  ",)).any()

    def test_the_end_of_a_row_does_not_touch_the_start_of_the_next(self):
        """The row fills its word of 64 pixels, so the next word is the next row."""
        image = np.zeros((2, 64), dtype=bool)
        image[0, 63] = image[1, 0] = True

        assert not _replaced(image, (" - ",)).any()

    @_SMOOTHING_PATTERNS
    @pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
    def test_a_lone_match_in_any_direction_recolours_its_marked_cells(
        self, pattern, quarter_turns
    ):
        cells = np.array([list(row) for row in _turned(pattern, quarter_turns)])
        paper_around = ((11, 2), (75, 3))
        image = np.pad(np.isin(cells, ["X", "-"]), paper_around)

        got = _replaced(image, *all_directions(pattern))

        np.testing.assert_array_equal(
            got, np.pad(np.isin(cells, ["X", "+"]), paper_around)
        )

    @pytest.mark.parametrize("cell", ["-", "+"])
    def test_a_match_across_a_word_border_recolours_the_cells_on_both_sides(self, cell):
        """Three marked cells in a row, at each place around the 64th pixel."""
        pattern = ("XXXXX", f"X{cell * 3}X")
        cells = np.array([list(row) for row in pattern])
        for left in range(58, 66):
            image = np.pad(np.isin(cells, ["X", "-"]), ((2, 2), (left, 9)))
            # Ink in the first column makes the words start there.
            image[0, 0] = True
            expected = image.copy()
            expected[3, left + 1 : left + 4] = cell == "+"

            np.testing.assert_array_equal(_replaced(image, pattern), expected)

    def test_a_bump_two_pixels_wide_does_not_match_a_one_pixel_pattern(self):
        image = np.zeros((5, 9), dtype=bool)
        image[1, 1:8] = True
        image[2, 4:6] = True

        np.testing.assert_array_equal(_replaced(image, ("XXX", " - ", "   ")), image)

    def test_a_notch_in_the_top_row_is_filled_as_the_outside_counts_as_white(self):
        image = np.zeros((4, 5), dtype=bool)
        image[0:2, 1:4] = True
        image[0, 2] = False

        got = _replaced(image, ("   ", "X+X", "XXX"))

        assert got[0, 2]

    def test_a_pattern_that_recolours_nothing_gives_an_equal_image(self):
        image = _speckled(10, 12, seed=5)

        np.testing.assert_array_equal(_replaced(image, ("X X", "?  ")), image)

    @pytest.mark.parametrize("shape", [(0, 6), (4, 6)], ids=["no rows", "no ink"])
    def test_an_image_without_ink_stays_as_it_is(self, shape):
        blank = np.zeros(shape, dtype=bool)

        np.testing.assert_array_equal(
            _replaced(blank, *all_directions(("   ", "X+X", "XXX"))), blank
        )

    @pytest.mark.parametrize("pattern", [(" + ", "XXX"), ("X+",), ("+",)])
    def test_a_pattern_that_could_blacken_pixels_outside_the_ink_is_refused(
        self, pattern
    ):
        with pytest.raises(ValueError, match="inside the box"):
            _replaced(_speckled(4, 4, seed=6), pattern)

    def test_a_pattern_wider_than_a_word_is_refused(self):
        """Its cells could reach past the white word into the next row."""
        with pytest.raises(ValueError, match="at most 64 columns"):
            _replaced(_speckled(4, 4, seed=6), ("-" + "?" * 63 + "X",))
