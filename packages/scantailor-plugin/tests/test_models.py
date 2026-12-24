import pytest
from pydantic import ValidationError

from scantailor_plugin import Box, Word


@pytest.mark.parametrize(
    "corners",
    [
        (10, 10, 10, 20),
        (10, 20, 30, 10),
        (0, 0, float("inf"), 10),
        (0, 0, float("nan"), 10),
    ],
    ids=["no width", "upside down", "infinite", "not a number"],
)
def test_a_box_without_a_finite_area_is_refused(corners):
    left, top, right, bottom = corners
    with pytest.raises(ValidationError):
        Box(left=left, top=top, right=right, bottom=bottom)


@pytest.mark.parametrize("text", ["", " ", "two words", "word\n"])
def test_a_word_with_a_space_or_no_text_is_refused(text):
    with pytest.raises(ValidationError):
        Word(text=text, box=Box(left=0, top=0, right=1, bottom=1))


def test_a_misspelt_name_in_a_plugin_is_refused():
    box = Box(left=0, top=0, right=1, bottom=1)
    with pytest.raises(ValidationError, match="confidnce"):
        Word(text="a", box=box, confidnce=1)
