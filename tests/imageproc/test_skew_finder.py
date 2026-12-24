"""Skew of a black-and-white page, searched by shearing and scoring rows."""

import math

import cv2
import numpy as np
import pytest

from scantailor.imageproc.analysis import SkewResult
from scantailor.imageproc.skew_finder import (
    _ShearScorer,
    find_page_skew,
    find_skew_binary,
)


def _text_page(
    angle: float, seed: int = 0, height: int = 360, width: int = 280
) -> np.ndarray:
    """Word boxes in lines with uneven line spacing, rotated by ``angle`` degrees."""
    rng = np.random.default_rng(seed)
    page = np.zeros((height, width), dtype=np.uint8)
    y = 30
    while y < height - 40:
        x = 25
        while x < width - 30:
            word = int(rng.integers(10, 30))
            page[y : y + 7, x : min(x + word, width - 25)] = 255
            x += word + int(rng.integers(4, 9))
        y += 16 + int(rng.integers(0, 6))
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotated = cv2.warpAffine(page, matrix, (width, height), flags=cv2.INTER_NEAREST)
    return rotated > 127


_PAGE_WIDTH = 280


@pytest.mark.parametrize("angle", [1.7, -2.4, 4.0, -6.5])
@pytest.mark.parametrize("accuracy", [0.5, 0.1])
@pytest.mark.parametrize("find_skew", [find_skew_binary, find_page_skew])
def test_finds_the_rotation_within_the_accuracy_the_image_can_resolve(
    angle, accuracy, find_skew
):
    page = _text_page(angle, seed=abs(int(angle * 10)) + 7, width=_PAGE_WIDTH)

    skew = find_skew(page, accuracy=accuracy)

    # Shears that differ by less than one pixel across the scored image give the
    # same rows, so that angle is the finest the search can tell apart.
    one_pixel = math.degrees(math.atan(1 / _PAGE_WIDTH))
    assert skew.angle == pytest.approx(-angle, abs=accuracy + one_pixel)
    assert skew.confidence >= SkewResult.GOOD_CONFIDENCE


@pytest.mark.parametrize("accuracy", [0.5, 0.1])
@pytest.mark.parametrize("find_skew", [find_skew_binary, find_page_skew])
def test_a_level_text_page_is_not_reported_as_skewed(find_skew, accuracy):
    page = _text_page(0.0, seed=7)

    got = find_skew(page, accuracy=accuracy)

    assert got.angle == 0.0
    assert got.confidence >= SkewResult.GOOD_CONFIDENCE


@pytest.mark.parametrize("angle", [3.0, 1.7, -2.4])
def test_a_coarse_only_search_reports_the_nearest_whole_degree(angle: float) -> None:
    page = _text_page(angle)

    got = find_skew_binary(page, accuracy=1.0)

    assert got.angle == round(-angle)
    assert got.confidence >= SkewResult.GOOD_CONFIDENCE


def test_finds_the_rotation_that_straightens_a_skewed_page() -> None:
    page = _text_page(2.0)

    skew = find_skew_binary(page, accuracy=0.1)

    # OpenCV's positive angle is counter-clockwise; skew is positive clockwise.
    assert skew.angle == pytest.approx(-2.0, abs=0.35)
    assert skew.confidence >= SkewResult.GOOD_CONFIDENCE


@pytest.mark.parametrize("find_skew", [find_skew_binary, find_page_skew])
def test_a_blank_page_has_no_confidence(find_skew):
    blank = np.zeros((100, 100), dtype=bool)

    skew = find_skew(blank)

    assert skew.confidence == 0.0


@pytest.mark.parametrize("find_skew", [find_skew_binary, find_page_skew])
def test_an_angle_below_the_minimum_counts_as_level(find_skew):
    assert find_skew(_text_page(1.7), min_angle=3.0).angle == 0.0


def test_a_level_drawing_with_strokes_at_several_angles_is_not_turned():
    page = np.zeros((900, 700), dtype=np.uint8)
    for left, drop in ((60, 24), (360, -24)):
        for top in range(100, 800, 120):
            cv2.line(page, (left, top), (left + 280, top + drop), 255, 2)

    assert not find_page_skew(page > 0).is_confident()


def _arched_text(arch: float, turn: float) -> np.ndarray:
    """Lines that rise ``arch`` pixels at mid page, turned by ``turn`` degrees."""
    height, width = 700, 1400
    page = np.zeros((height, width), dtype=np.uint8)
    text = (
        "The quick brown fox jumps over the lazy dog while seven wizards box "
        "and thump quietly by night "
    )
    for line, baseline in enumerate(range(80, 640, 34)):
        words = (text * 3)[line * 7 % 40 :][:94]
        cv2.putText(page, words, (70, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    lift = arch * (1 - (2 * x / width - 1) ** 2)
    page = cv2.remap(
        page, x.astype(np.float32), (y + lift).astype(np.float32), cv2.INTER_LINEAR
    )
    if turn:
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), turn, 1.0)
        page = cv2.warpAffine(page, matrix, (width, height))
    return page > 127


@pytest.mark.parametrize(
    ("arch", "turn"),
    [
        pytest.param(7, 0.3, id="left-by-an-imperfect-dewarp"),
        pytest.param(12, 0.3, id="arched-more-than-the-skew-lifts-a-line"),
        pytest.param(12, 1.5, id="arched-and-clearly-turned"),
    ],
)
def test_arched_lines_show_the_angle_of_the_page(arch, turn):
    assert find_page_skew(_arched_text(arch, turn)).angle == pytest.approx(
        -turn, abs=0.1
    )


def test_a_level_page_of_arched_lines_is_not_turned():
    assert find_page_skew(_arched_text(20, 0.0)).angle == 0.0


def test_enlarging_a_page_does_not_raise_the_confidence():
    page = _text_page(1.7, height=1000, width=750)
    enlarged = page.repeat(2, axis=0).repeat(2, axis=1)

    small, large = find_page_skew(page), find_page_skew(enlarged)

    assert large.confidence == pytest.approx(small.confidence, rel=0.1)


def test_ink_that_runs_off_the_sheet_is_not_taken_for_a_line():
    assert not find_page_skew(np.ones((700, 500), dtype=bool)).is_confident()


def _aligned_bars(rng: np.random.Generator) -> np.ndarray:
    """Horizontal lines of words whose tops and heights vary, as glyphs do."""
    page = np.zeros((200, 200), dtype=bool)
    for y in range(20, 180, 14):
        x = int(rng.integers(8, 30))
        while x < 170:
            word = int(rng.integers(8, 25))
            top = y + int(rng.integers(-2, 3))
            page[top : top + int(rng.integers(4, 8)), x : x + word] = True
            x += word + int(rng.integers(3, 7))
    return page


def test_a_page_with_no_skew_reports_zero_with_good_confidence() -> None:
    page = _aligned_bars(np.random.default_rng(5))

    skew = find_skew_binary(page, accuracy=0.1)

    assert skew.angle == pytest.approx(0.0, abs=0.1)
    assert skew.confidence >= SkewResult.GOOD_CONFIDENCE


def test_a_flat_top_the_bisection_narrows_onto_one_side_of_is_centred() -> None:
    """The aligned bars score the same from -0.25 to 0.25 degrees but less at
    -0.5 than at 0.5, so the bisection ties on [0, 0.25]. The answer is the
    centre of the whole flat stretch, not of that bracket.
    """
    page = _aligned_bars(np.random.default_rng(5))
    scorer = _ShearScorer(page)
    assert scorer.score(-0.5) < scorer.score(0.5) < scorer.score(0.0)
    assert scorer.score(-0.25) == scorer.score(0.0) == scorer.score(0.25)

    skew = find_skew_binary(page, accuracy=0.1)

    assert skew.angle == 0.0
    assert skew.confidence >= SkewResult.GOOD_CONFIDENCE


def _mirrored_bars() -> np.ndarray:
    """11 level bars, 6 rows tall, bar i being 120 + 5i pixels long."""
    page = np.zeros((200, 200), dtype=bool)
    for i, y in enumerate(range(20, 180, 14)):
        page[y : y + 6, 10 : 120 + i * 5] = True
    return page


def test_equal_scores_either_side_of_the_best_coarse_angle_pick_the_middle() -> None:
    """Shearing level bars by +0.5 and -0.5 degrees scores the same, so the
    coarse winner, 0 degrees, is the answer.
    """
    skew = find_skew_binary(_mirrored_bars(), accuracy=0.1)

    assert skew.angle == 0.0
    assert skew.confidence >= SkewResult.GOOD_CONFIDENCE


def test_a_near_tie_at_the_bracket_ends_still_gives_the_centre_of_the_peak() -> None:
    """A thin line over the first bar's left half makes -0.5 degrees score a
    little more than +0.5, so the bisection leans left; the peak itself is
    still flat from -0.25 to 0.25 degrees, so the answer is its centre, 0.
    """
    page = _mirrored_bars()
    page[19, 10:60] = True
    scorer = _ShearScorer(page)
    assert scorer.score(0.5) < scorer.score(-0.5) < 1.02 * scorer.score(0.5)
    assert scorer.score(-0.25) == scorer.score(0.0) == scorer.score(0.25)

    skew = find_skew_binary(page, accuracy=0.1)

    assert skew.angle == 0.0


@pytest.mark.parametrize("find_skew", [find_skew_binary, find_page_skew])
def test_an_empty_image_is_rejected(find_skew):
    with pytest.raises(ValueError, match="empty"):
        find_skew(np.zeros((0, 10), dtype=bool))
