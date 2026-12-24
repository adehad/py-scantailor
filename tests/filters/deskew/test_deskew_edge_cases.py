"""The Deskew stage measures the skew of sample-book pages turned by a known angle."""

from pathlib import Path
from types import ModuleType
from typing import Final

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from scantailor.core.models import Dpi, ImageId, PageId, SubPage
from scantailor.filters.deskew.filter import Filter

PAGE: Final = PageId(
    image_id=ImageId(file_path=Path("/book.png")), sub_page=SubPage.SINGLE_PAGE
)
SAMPLE_DPI: Final = Dpi.uniform(150)
# The search narrows its bracket to the 0.1 degree accuracy.
SKEW_TOLERANCE_DEG: Final = 0.1


def _measured_skew(rgb_page: NDArray[np.uint8]) -> float:
    """Skew the Deskew stage measures on a page, asserting it is confident.

    Args:
        rgb_page (NDArray[np.uint8]): (H, W, 3) RGB page at ``SAMPLE_DPI``.

    Returns:
        float: The measured skew in degrees.
    """
    gray = np.asarray(cv2.cvtColor(rgb_page, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
    result = Filter().detect_skew(gray, PAGE, store_result=False, dpi=SAMPLE_DPI)
    assert result.is_confident()
    return result.angle


@pytest.mark.parametrize("degrees", [-4.0, -1.5, -0.5, 0.7, 2.0, 5.0])
def test_a_page_turned_by_a_known_angle_measures_that_skew(
    sample_book_tool: ModuleType, degrees: float
) -> None:
    """The generator turns counter-clockwise for a positive angle. The stage
    reports the skew as the negated clockwise-positive correction, which for such
    a page is the negated angle."""
    page = sample_book_tool.render_skewed_page(degrees)

    assert _measured_skew(page) == pytest.approx(-degrees, abs=SKEW_TOLERANCE_DEG)


def test_the_skewed_sample_page_measures_three_degrees(
    sample_book_tool: ModuleType,
) -> None:
    page = sample_book_tool.render_sample_page("05_skewed").image

    assert _measured_skew(page) == pytest.approx(-3.0, abs=SKEW_TOLERANCE_DEG)


def test_an_upright_page_measures_no_skew(sample_book_tool: ModuleType) -> None:
    page = sample_book_tool.render_sample_page("01_single_page").image

    assert _measured_skew(page) == 0.0


@pytest.mark.parametrize("degrees", [-3.4, 0.4, 2.2])
def test_two_lines_of_text_are_enough_to_find_a_known_angle(degrees):
    page = np.full((1050, 750), 255, dtype=np.uint8)
    text = "The quick brown fox jumps over the lazy dog, then rests"
    for baseline in (200, 225):
        cv2.putText(page, text, (100, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0)
    turn = cv2.getRotationMatrix2D((375, 525), degrees, 1.0)
    page = cv2.warpAffine(page, turn, (750, 1050), borderValue=255)

    measured = _measured_skew(cv2.cvtColor(page, cv2.COLOR_GRAY2RGB))

    assert measured == pytest.approx(-degrees, abs=SKEW_TOLERANCE_DEG)


def test_level_columns_with_lines_at_different_heights_measure_no_skew():
    """The lines of each column start a fifth of a line below those before it."""
    page = np.full((1754, 1240), 235, dtype=np.uint8)
    text = "Lorem ipsum dolor sit amet, elit"
    pitch = 20
    for column in range(7):
        left = 45 + 165 * column
        strip = page[:, left : left + 153]
        for line, baseline in enumerate(range(84 + column * pitch // 5, 1650, pitch)):
            words = text[line % 7 :][: 16 - line % 4]
            cv2.putText(strip, words, (0, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 40)

    assert _measured_skew(cv2.cvtColor(page, cv2.COLOR_GRAY2RGB)) == 0.0


def test_a_level_block_of_short_words_measures_no_skew():
    """The words are so narrow that they look as sharp at 0.5 degrees as at 0."""
    page = np.full((1200, 700), 255, dtype=np.uint8)
    for baseline in range(100, 400, 30):
        cv2.putText(
            page, "A short line", (70, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 40
        )

    assert _measured_skew(cv2.cvtColor(page, cv2.COLOR_GRAY2RGB)) == 0.0
