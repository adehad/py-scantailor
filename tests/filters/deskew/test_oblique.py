"""Tests for the automatic oblique (shear) detection."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from scantailor.core.models import Dpi, ImageId, PageId, SubPage
from scantailor.filters.deskew.filter import Filter
from scantailor.filters.deskew.oblique import find_oblique

DPI = 300
HEIGHT, WIDTH = 8 * DPI, 5 * DPI
MARGIN = DPI // 2
LINE_PITCH = 56
LETTER_PITCH = 18
LETTER_HEIGHT = 28
PAGE = PageId(
    image_id=ImageId(file_path=Path("/scan.png")), sub_page=SubPage.SINGLE_PAGE
)


def _write(
    page: NDArray[np.uint8], top: int, left: int, right: int, slant: int = 0
) -> None:
    """Draw one line of letter-like strokes, each foot ``slant`` pixels to the left."""
    for number, x in enumerate(range(left, right, LETTER_PITCH)):
        if number % 7 != 6:
            cv2.line(page, (x - slant, top + LETTER_HEIGHT), (x, top), 0, 5)


def _text_page(
    left_drift: float = 0.0,
    right_drift: float = 0.0,
    uneven: int = 0,
    slant: int = 0,
) -> NDArray[np.uint8]:
    """Return a page of level lines whose margins drift right by so many degrees.

    Args:
        left_drift (float): Drift of the line starts, in degrees.
        right_drift (float): Drift of the line ends, in degrees.
        uneven (int): How many pixels short of the right margin a line may end.
        slant (int): How many pixels the foot of a letter stands left of its top.

    Returns:
        numpy.ndarray of numpy.uint8: (HEIGHT, WIDTH) page, 0 for ink.
    """
    rng = np.random.default_rng(4)
    page = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    for top in range(MARGIN, HEIGHT - MARGIN, LINE_PITCH):
        left = 2 * MARGIN + round((top - HEIGHT / 2) * np.tan(np.radians(left_drift)))
        right = 1250 + round((top - HEIGHT / 2) * np.tan(np.radians(right_drift)))
        right -= int(rng.integers(0, uneven + 1))
        _write(page, top, left, right - LETTER_PITCH, slant)
        _write(page, top, right, right + 1, slant)
    return page


def _lines_about(middles: list[int]) -> NDArray[np.uint8]:
    """Return an upright page with one line of its own length about each middle."""
    page = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    letter_counts = [55, 24, 41, 16, 32, 47, 20, 37, 51]
    for number, (middle, count) in enumerate(zip(middles, letter_counts, strict=False)):
        half = (count - 1) * LETTER_PITCH // 2
        _write(page, 200 + 220 * number, middle - half, middle + half + 1)
    return page


def _scan(
    page: NDArray[np.uint8], shear: float = 0.0, turn: float = 0.0
) -> NDArray[np.uint8]:
    """Lean an upright page right going down, then turn it clockwise, in degrees."""
    height, width = page.shape
    lean = np.tan(np.radians(shear))
    sheared = np.array([[1, lean, -lean * height / 2], [0, 1, 0], [0, 0, 1]])
    turned = cv2.getRotationMatrix2D((width / 2, height / 2), -turn, 1.0)
    scan = cv2.warpAffine(page, turned @ sheared, (width, height), borderValue=255)
    binary = np.where(np.asarray(scan) > 127, np.uint8(255), np.uint8(0))
    binary.flags.writeable = False
    return binary


@pytest.mark.parametrize(
    ("shear", "turn"), [(-4.12, 0.0), (-1.4, 2.0), (0.65, -2.0), (3.12, 1.0)]
)
def test_a_known_shear_is_found_on_a_turned_page(shear, turn):
    found = find_oblique(_scan(_text_page(), shear, turn), -turn, DPI)

    assert found == pytest.approx(shear, abs=0.07)


@pytest.mark.parametrize("turn", [-1.0, 0.5])
def test_a_page_whose_lines_are_left_sloping_is_not_sheared(turn):
    """Its margins lean just as those of a sheared page do."""
    assert find_oblique(_scan(_text_page(), turn=turn), 0.0, DPI) == 0.0


def test_lines_that_are_nearly_level_do_not_hide_the_shear():
    found = find_oblique(_scan(_text_page(), 2.0, turn=0.2), 0.0, DPI)

    assert found == pytest.approx(2.0, abs=0.3)


@pytest.mark.parametrize(
    ("drift", "uneven"),
    [
        ({"left_drift": 0.6}, 32),
        ({"left_drift": 2.0}, 32),
        ({"right_drift": -1.2}, 0),
        ({"right_drift": -1.2}, 32),
    ],
)
def test_one_margin_that_drifts_alone_is_no_shear(drift, uneven):
    page = _scan(_text_page(**drift, uneven=uneven))

    assert find_oblique(page, 0.0, DPI) == 0.0


@pytest.mark.parametrize("shear", [-2.0, 1.3])
def test_line_ends_a_letter_or_two_apart_still_show_the_shear(shear):
    page = _scan(_text_page(uneven=36), shear)

    assert find_oblique(page, 0.0, DPI) == pytest.approx(shear, abs=0.07)


@pytest.mark.parametrize(("shear", "turn"), [(3.0, 0.0), (-2.0, 1.5)])
def test_ragged_text_shows_the_shear_by_its_straight_margin_and_its_letters(
    shear, turn
):
    page = _scan(_text_page(uneven=400), shear, turn)

    assert find_oblique(page, -turn, DPI) == pytest.approx(shear, abs=0.07)


def test_ragged_text_in_slanted_letters_is_left_alone():
    """Italics lean by their own angle, so they cannot vouch for the margin."""
    page = _scan(_text_page(uneven=400, slant=6), 3.0)

    assert find_oblique(page, 0.0, DPI) == 0.0


def test_lines_left_sloping_a_little_do_not_lift_a_small_lean_of_ragged_text():
    """They lean the margin and the strokes by as much as they slope."""
    page = _scan(_text_page(uneven=400), 0.45, turn=-0.2)

    assert find_oblique(page, 0.0, DPI) == 0.0


@pytest.mark.parametrize(("shear", "turn"), [(0.8, 0.25), (-0.8, -0.25)])
def test_a_slope_that_hides_part_of_the_lean_of_ragged_text_is_allowed_for(shear, turn):
    """The lines and the strokes turn together, and the margin turns against them."""
    page = _scan(_text_page(uneven=400), shear, turn)

    found = find_oblique(page, 0.0, DPI)

    assert found == pytest.approx(shear - turn, abs=0.07)


def test_handwriting_is_judged_by_where_the_mean_of_its_strokes_comes_to_rest():
    """Two rounds from upright the mean is at 2.8 degrees and would pass for 2.5."""
    rng = np.random.default_rng(5)
    lean = np.tan(np.radians(2.5))
    page = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    for top in range(MARGIN, HEIGHT - MARGIN, LINE_PITCH):
        left = 2 * MARGIN + round((top - HEIGHT / 2) * lean)
        for x in range(left, 1250 - int(rng.integers(0, 400)), LETTER_PITCH):
            foot = (x + int(rng.integers(0, 6)), top + LETTER_HEIGHT)
            cv2.line(page, foot, (x, top), 0, 5)

    assert find_oblique(_scan(page), 0.0, DPI) == 0.0


def test_hatching_that_leans_like_a_drifting_margin_does_not_pass_for_letters():
    """Its strokes are taller than letters, also where a band of rows cuts them."""
    page = _text_page(left_drift=1.0, uneven=400)
    hatching = np.full_like(page, 255)
    middles = [450, 562, 675, 900, 1012, 1125, 1350, 1462, 1575]
    widths = [700, 420, 610, 350, 540, 660, 480, 590, 400]
    for middle, width in zip(middles, widths, strict=True):
        for x in range(2 * MARGIN, 2 * MARGIN + width, 12):
            cv2.line(hatching, (x, middle - 50), (x, middle + 50), 0, 5)
    leaning = _scan(hatching, 1.0)
    page[cv2.erode(leaning, np.ones((25, 25), dtype=np.uint8)) == 0] = 255

    assert find_oblique(np.minimum(_scan(page), leaning), 0.0, DPI) == 0.0


def test_an_enlarged_scan_is_not_sheared_for_a_margin_that_drifts_like_its_turn():
    """The sides of its blocks of pixels stand upright however the page was turned."""
    turned = _scan(_text_page(left_drift=2.0, uneven=400), turn=2.0)
    enlarged = turned[::3, ::3].repeat(3, axis=0).repeat(3, axis=1)

    assert find_oblique(enlarged, -2.0, DPI) == 0.0


@pytest.mark.parametrize("dpi", [299, 450, 600])
def test_ragged_text_shows_the_shear_at_any_resolution_from_300_dpi(dpi):
    """Scans that give their size in metres can come out at 299 dpi."""
    size = (WIDTH * dpi // DPI, HEIGHT * dpi // DPI)
    upright = np.asarray(cv2.resize(_text_page(uneven=400), size), dtype=np.uint8)

    found = find_oblique(_scan(upright, 2.0), 0.0, dpi)

    assert found == pytest.approx(2.0, abs=0.07)


@pytest.mark.parametrize("dpi", [450, 580])
def test_the_bent_feet_of_upright_letters_do_not_pass_for_a_lean_on_a_fine_scan(dpi):
    """The finer the scan, the more pixels a bend takes at the end of a stroke."""
    rng = np.random.default_rng(4)
    scale = dpi / DPI
    size = (HEIGHT * dpi // DPI, WIDTH * dpi // DPI)
    page = np.full(size, 255, dtype=np.uint8)
    for top in range(MARGIN, HEIGHT - MARGIN, LINE_PITCH):
        left = 2 * MARGIN + (top - HEIGHT / 2) * np.tan(np.radians(1.6))
        for x in np.arange(left, 1250 - rng.integers(0, 400), LETTER_PITCH):
            foot = top + LETTER_HEIGHT
            stroke = np.array([[x, top], [x, foot - 5], [x + 2, foot]]) * scale
            points = np.round(stroke).astype(np.int32)
            cv2.polylines(page, [points], False, 0, round(5 * scale))

    assert find_oblique(page, 0.0, dpi) == 0.0


def test_ragged_text_at_200_dpi_is_left_alone():
    """Its strokes are too short to read within a few tenths of a degree."""
    page = _scan(_text_page(uneven=400), 3.0)

    assert find_oblique(page, 0.0, 200) == 0.0


def test_ragged_small_print_with_two_tall_letters_a_line_is_left_alone():
    """Short strokes show no lean, and the tall ones are too few to trust."""
    rng = np.random.default_rng(2)
    page = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    for top in range(MARGIN, HEIGHT - MARGIN, LINE_PITCH):
        right = 1250 - int(rng.integers(0, 400))
        for number, x in enumerate(range(2 * MARGIN, right, LETTER_PITCH)):
            head = top if number in (0, 30) else top + 18
            cv2.line(page, (x, top + LETTER_HEIGHT), (x, head), 0, 5)

    assert find_oblique(_scan(page, 3.0), 0.0, DPI) == 0.0


def test_ragged_print_with_serifs_bowls_and_slanted_strokes_shows_the_shear():
    rng = np.random.default_rng(3)
    words = (
        "the quick brown fox jumps over a lazy dog while minding hidden bills".split()
    )
    page = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    for top in range(MARGIN, HEIGHT - MARGIN, LINE_PITCH):
        line = " ".join(rng.choice(words, int(rng.integers(4, 8))))
        cv2.putText(page, line, (2 * MARGIN, top), cv2.FONT_HERSHEY_COMPLEX, 1.4, 0, 2)

    assert find_oblique(_scan(page, 2.0), 0.0, DPI) == pytest.approx(2.0, abs=0.07)


def test_many_short_and_indented_lines_do_not_hide_the_shear():
    rng = np.random.default_rng(1)
    page = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    for top in range(MARGIN, HEIGHT - MARGIN, LINE_PITCH):
        indent, short = rng.integers(30, 300, 2) * (rng.random(2) < 0.55)
        _write(page, top, MARGIN + indent, 1200 - short - LETTER_PITCH)
        _write(page, top, 1200 - short, 1200 - short + 1)

    found = find_oblique(_scan(page, 2.0), 0.0, DPI)

    assert found == pytest.approx(2.0, abs=0.07)


def test_the_dots_of_a_table_of_contents_do_not_make_its_lines_slope():
    page = _text_page()
    for top in range(MARGIN, HEIGHT - MARGIN, LINE_PITCH):
        page[top - 3 : top + 20, 700:1220] = 255

    assert find_oblique(_scan(page, 2.0), 0.0, DPI) == pytest.approx(2.0, abs=0.07)


def test_short_words_that_look_level_do_not_hide_that_the_long_lines_slope():
    page = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    for top in range(MARGIN, HEIGHT - MARGIN, 2 * LINE_PITCH):
        _write(page, top, 200, 830)
        for left in (920, 1180):
            for x in range(left, left + 170, LETTER_PITCH):
                rise = round((x - left) * np.tan(np.radians(1.0)))
                _write(page, top - rise, x, x + 1)

    assert find_oblique(_scan(page, turn=1.0), 0.0, DPI) == 0.0


def test_text_cut_off_by_both_image_borders_is_not_sheared_by_the_rotation():
    page = _scan(_text_page(), turn=-2.5)[:, 450:-450]
    bold = cv2.erode(page, np.ones((1, 9), dtype=np.uint8))

    assert find_oblique(np.asarray(bold), 2.5, DPI) == 0.0


def test_text_in_the_corners_of_a_turned_page_shows_the_shear():
    page = _scan(_text_page(), 4.0, 4.0)
    columns = np.flatnonzero((page == 0).any(axis=0))
    close_cut = page[:, columns[0] - 6 : columns[-1] + 7]

    assert find_oblique(close_cut, -4.0, DPI) == pytest.approx(4.0, abs=0.07)


def test_thin_strokes_count_as_ink():
    page = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    for top in range(MARGIN, HEIGHT - MARGIN, LINE_PITCH):
        page[top : top + LETTER_HEIGHT, 200:1250:LETTER_PITCH] = 0

    assert find_oblique(_scan(page, 2.0), 0.0, DPI) == pytest.approx(2.0, abs=0.07)


def test_margins_that_lean_differently_are_corrected_by_their_mean():
    page = _scan(_text_page(left_drift=1.0, right_drift=1.6))

    assert find_oblique(page, 0.0, DPI) == pytest.approx(1.3, abs=0.07)


def test_margins_of_which_one_leans_over_twice_as_far_are_left_alone():
    page = _scan(_text_page(left_drift=0.8, right_drift=1.8))

    assert find_oblique(page, 0.0, DPI) == 0.0


def test_upright_lines_with_neither_a_margin_nor_a_shared_middle_are_refused():
    page = _lines_about([742, 733, 760, 736, 761, 736, 746, 754, 762])

    assert find_oblique(page, 0.0, DPI) == 0.0


@pytest.mark.parametrize("shear", [-2.0, 3.0])
def test_centred_lines_show_the_shear_by_their_middles(shear):
    page = _lines_about([WIDTH // 2] * 9)

    assert find_oblique(_scan(page, shear), 0.0, DPI) == pytest.approx(shear, abs=0.1)


def test_centred_lines_that_a_stain_cuts_in_two_still_show_the_shear():
    page = _lines_about([WIDTH // 2] * 9)
    page[:, 800:900] = 255

    assert find_oblique(_scan(page, 2.0), 0.0, DPI) == pytest.approx(2.0, abs=0.1)


def test_centred_lines_a_hair_off_upright_are_left_alone():
    page = _lines_about([WIDTH // 2] * 9)

    assert find_oblique(_scan(page, 0.2), 0.0, DPI) == 0.0


@pytest.mark.parametrize(("line_count", "found"), [(7, 0.0), (8, 2.0)])
def test_seven_lines_are_too_few_to_show_a_shear(line_count, found):
    page = _scan(_lines_about([WIDTH // 2] * line_count), 2.0)

    assert find_oblique(page, 0.0, DPI) == pytest.approx(found, abs=0.1)


def test_a_shear_over_the_limit_is_not_taken_for_a_smaller_one():
    assert find_oblique(_scan(_text_page(), 6.5), 0.0, DPI) == 0.0


@pytest.mark.parametrize(("height_inch", "found"), [(0.8, 2.0), (1.6, 0.0)])
def test_marks_up_to_the_height_of_large_letters_count_as_text(height_inch, found):
    """Upright text would hide the shear, so the page holds nothing but the marks."""
    height = round(height_inch * DPI)
    page = np.full((9 * (height + 30), 3 * WIDTH), 255, dtype=np.uint8)
    for top in range(0, page.shape[0], height + 30):
        page[top : top + height, 500:4000] = 0

    assert find_oblique(_scan(page, 2.0), 0.0, DPI) == pytest.approx(found, abs=0.1)


def test_the_broken_shadow_of_a_book_gutter_does_not_hide_the_shear():
    page = _scan(_text_page(), 1.0).copy()
    for top in range(0, HEIGHT - 80, 100):
        cv2.line(page, (30, top), (30, top + 90), 0, 6)

    assert find_oblique(page, 0.0, DPI) == pytest.approx(1.0, abs=0.07)


def test_a_scanner_band_beside_the_text_does_not_hide_the_shear():
    band = np.full((HEIGHT, 200), 255, dtype=np.uint8)
    band[60:-60, :170] = 0
    page = np.hstack([band, _scan(_text_page(), 1.0)])

    assert find_oblique(page, 0.0, DPI) == pytest.approx(1.0, abs=0.07)


def test_a_blank_page_has_no_oblique():
    assert find_oblique(np.full((900, 900), 255, np.uint8), 0.0, DPI) == 0.0


def test_a_page_smaller_than_one_shrunk_pixel_has_no_oblique():
    assert find_oblique(np.zeros((9, 2), dtype=np.uint8), 0.0, 300) == 0.0


def test_the_oblique_is_measured_at_the_manual_rotation_and_the_page_resolution(
    monkeypatch,
):
    """The page is turned too far for the automatic rotation to find."""
    resolutions = []
    monkeypatch.setattr(
        "scantailor.filters.deskew.filter.find_oblique",
        lambda *args: resolutions.append(args[2]) or find_oblique(*args),
    )
    filter_ = Filter()
    filter_.auto_oblique_default = True
    filter_.set_manual_angle(PAGE, -9.9)

    filter_.detect_skew(_scan(_text_page(), 2.0, 10.0), PAGE, dpi=Dpi.uniform(200))

    assert resolutions == [200]
    assert filter_.get_params(PAGE).oblique_angle_deg == pytest.approx(1.9, abs=0.1)


def test_a_page_that_shows_no_shear_any_more_goes_back_to_zero():
    filter_ = Filter()
    filter_.auto_oblique_default = True
    filter_.detect_skew(_scan(_text_page(), 2.0), PAGE, dpi=Dpi.uniform(DPI))
    assert filter_.get_params(PAGE).oblique_angle_deg != 0.0

    filter_.detect_skew(_scan(_text_page()), PAGE, dpi=Dpi.uniform(DPI))

    assert filter_.get_params(PAGE).oblique_angle_deg == 0.0
