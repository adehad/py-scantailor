import pytest
from pydantic import ValidationError

from scantailor_plugin import Box, Color, Page, Word
from scantailor_plugin.errors import explain
from scantailor_plugin.models import read_debug_images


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


@pytest.mark.parametrize(
    ("values", "sentence"),
    [
        ({"text": ""}, "the text of a word cannot be empty, got ''"),
        *(
            (
                {"text": text},
                f"a word cannot have spaces or control characters, got {text!r}",
            )
            for text in (" ", "two words", "word\n", "nul\0", "\x1b[31m", "\x9f")
        ),
        *(
            (
                {"confidence": confidence},
                f"the confidence of a word goes from 0 to 1, got {confidence}",
            )
            for confidence in (96.0, -0.1, float("nan"))
        ),
        (
            {"doubtful": True},
            "Word.doubtful: Extra inputs are not permitted, got True",
        ),
    ],
)
def test_a_word_that_breaks_a_rule_is_refused_with_a_sentence(values, sentence):
    box = Box(left=0, top=0, right=1, bottom=1)

    with pytest.raises(ValidationError) as refusal:
        Word(**{"text": "word", "box": box} | values)

    assert explain(refusal.value) == sentence


@pytest.mark.parametrize("color", ["red", "#fff", "#12345g", "#1234567", "#123456\n"])
def test_a_colour_other_than_rrggbb_is_refused(color):
    with pytest.raises(ValidationError):
        Color(light=color, dark="#000000")


@pytest.mark.parametrize(
    "color", ["warning", "error", Color(light="#00ff00", dark="#ff00ff"), None]
)
def test_the_colour_of_a_word_survives_json(color):
    word = Word(text="odd", box=Box(left=0, top=0, right=1, bottom=1), color=color)

    assert Word.model_validate_json(word.model_dump_json()) == word


def test_an_unknown_colour_name_is_refused():
    with pytest.raises(ValidationError):
        Word(text="a", box=Box(left=0, top=0, right=1, bottom=1), color="purple")


def test_debug_images_are_listed_with_their_labels_and_unwritten_ones_are_not(tmp_path):
    page = Page(
        image="p.tif", width=9, height=9, dpi_x=1, dpi_y=1, debug_folder=tmp_path
    )
    for label in ("threshold", "skipped", "lines\nخط"):
        file = page.debug_image(label)
        if label != "skipped":
            file.touch()

    labels = [label for label, _ in read_debug_images(tmp_path)]

    assert labels == ["threshold", "lines خط"]


def test_a_page_outside_debug_mode_asks_for_no_images():
    page = Page(image="p.tif", width=9, height=9, dpi_x=1, dpi_y=1)

    assert page.debug_image("threshold") is None
