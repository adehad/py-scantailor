"""Tests for the content box finder, including gutter shadows along a page edge."""

import weakref

import cv2
import numpy as np
import pytest

from scantailor.filters.select_content import content_box_finder as finder
from scantailor.filters.select_content.content_box import ContentBox
from scantailor.filters.select_content.content_box_finder import (
    Rect,
    _is_line_or_speck,
    find_content_rect,
)
from scantailor.filters.select_content.content_finder import find_content_box

PAGE_HEIGHT = 1200
PAGE_WIDTH = 900
TEXT_LEFT = 260
TEXT_TOP = 180
LINE_PITCH = 70
LINE_HEIGHT = 18
LINE_COUNT = 12
TEXT_RIGHT_LIMIT = 700
PAPER = 245
INK = 30


def _text_page() -> np.ndarray:
    """Return a light page with lines of word-like dark blocks."""
    page = np.full((PAGE_HEIGHT, PAGE_WIDTH), PAPER, dtype=np.uint8)
    rng = np.random.default_rng(1)
    for row in range(LINE_COUNT):
        top = TEXT_TOP + row * LINE_PITCH
        x = TEXT_LEFT
        while x < TEXT_RIGHT_LIMIT:
            word = int(rng.integers(30, 70))
            page[top : top + LINE_HEIGHT, x : x + word] = INK
            x += word + 14
    return page


def _with_gutter_wedge(page: np.ndarray, widest: int = 130) -> np.ndarray:
    """Darken the left edge with a gradient wedge that narrows towards the bottom."""
    rows = np.arange(page.shape[0])[:, None]
    cols = np.arange(page.shape[1])[None, :]
    width = widest - 100 * rows / page.shape[0]
    shade = np.clip(40 + 205 * cols / np.maximum(width, 1), 0, 255)
    return np.where(cols < width, np.minimum(page, shade), page).astype(np.uint8)


def _text_extent(page: np.ndarray) -> tuple[int, int, int, int]:
    """Return left, top, right and bottom (exclusive) of the ink in a text page."""
    ys, xs = np.nonzero(page == INK)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


class TestTextOnly:
    """A plain text page needs no shadow handling."""

    def test_box_hugs_the_text(self) -> None:
        page = _text_page()
        left, top, right, bottom = _text_extent(page)

        box = find_content_box(page, dpi=150.0).content_box

        assert box.x == pytest.approx(left, abs=3)
        assert box.y == pytest.approx(top, abs=3)
        assert box.right == pytest.approx(right, abs=3)
        assert box.bottom == pytest.approx(bottom, abs=3)

    def test_input_is_not_modified(self) -> None:
        page = _text_page()
        before = page.copy()

        find_content_box(page, dpi=150.0)

        assert np.array_equal(page, before)

    def test_result_scales_with_dpi(self) -> None:
        page = _text_page()
        left, _top, right, bottom = _text_extent(page)

        # Twice the dpi, so the processing image is half the size.
        box = find_content_box(page, dpi=300.0).content_box

        assert box.x == pytest.approx(left, abs=6)
        assert box.right == pytest.approx(right, abs=6)
        assert box.bottom == pytest.approx(bottom, abs=6)

    def test_confidence_is_full_for_a_page_sized_box(self) -> None:
        result = find_content_box(_text_page(), dpi=150.0)

        assert result.confidence == 1.0


class TestDarkPhoto:
    """A dark photo is long and dark like a shadow, and is content all the same."""

    def test_box_holds_a_dark_photo_above_the_text(self) -> None:
        """A bright spot in the photo, such as the moon, does not hide the photo."""
        page = np.roll(_text_page(), 200, axis=0)
        photo = page[120:330, TEXT_LEFT:TEXT_RIGHT_LIMIT]
        photo[:] = 35
        cv2.circle(photo, (220, 110), 40, 200, -1)

        box = find_content_box(page, dpi=150.0).content_box

        assert box.y == pytest.approx(120, abs=3)


class TestGutterShadow:
    """A dark wedge along one edge must stay out of the content box."""

    def test_wedge_at_the_left_edge_is_excluded(self) -> None:
        page = _with_gutter_wedge(_text_page())
        left, top, right, bottom = _text_extent(_text_page())

        box = find_content_box(page, dpi=150.0).content_box

        assert box.x == pytest.approx(left, abs=3)
        assert box.y == pytest.approx(top, abs=3)
        assert box.right == pytest.approx(right, abs=3)
        assert box.bottom == pytest.approx(bottom, abs=3)

    def test_wedge_with_a_stray_rule_at_the_bottom_is_excluded(self) -> None:
        page = _with_gutter_wedge(_text_page())
        page[1160:1163, 600:900] = INK
        left, _, right, _ = _text_extent(_text_page())

        box = find_content_box(page, dpi=150.0).content_box

        assert box.x == pytest.approx(left, abs=3)
        assert box.right == pytest.approx(right, abs=3)
        assert box.bottom < 1100

    def test_wedge_at_the_right_edge_is_excluded(self) -> None:
        page = _with_gutter_wedge(_text_page())[:, ::-1].copy()
        left, _top, right, _bottom = _text_extent(_text_page()[:, ::-1])

        box = find_content_box(page, dpi=150.0).content_box

        assert box.x == pytest.approx(left, abs=3)
        assert box.right == pytest.approx(right, abs=3)

    def test_wedge_at_the_top_edge_is_excluded(self) -> None:
        page = _with_gutter_wedge(_text_page()).T.copy()
        left, top, _right, bottom = _text_extent(_text_page().T)

        box = find_content_box(page, dpi=150.0).content_box

        assert box.x == pytest.approx(left, abs=3)
        assert box.y == pytest.approx(top, abs=3)
        assert box.bottom == pytest.approx(bottom, abs=3)

    def test_darker_than_the_text_does_not_matter(self) -> None:
        page = _with_gutter_wedge(_text_page())
        page[:, :20] = 0
        left, _, right, _ = _text_extent(_text_page())

        box = find_content_box(page, dpi=150.0).content_box

        assert box.x == pytest.approx(left, abs=3)
        assert box.right == pytest.approx(right, abs=3)


class TestOutsideMask:
    """Pixels with no source behind them are treated as the darkest shadow."""

    def test_exposed_corner_next_to_shadow_does_not_hide_it(self) -> None:
        page = _with_gutter_wedge(_text_page())
        # A rotation exposes a white strip between the border and the shadow.
        page = np.concatenate(
            [np.full((PAGE_HEIGHT, 3), 255, dtype=np.uint8), page[:, :-3]], axis=1
        )
        outside = np.zeros(page.shape, dtype=bool)
        outside[:, :3] = True
        left, _, right, _ = _text_extent(_text_page())

        box = find_content_box(page, dpi=150.0, outside=outside).content_box

        assert box.x == pytest.approx(left + 3, abs=3)
        assert box.right == pytest.approx(right + 3, abs=3)

    def test_exposed_pixels_are_painted_with_the_darkest_remaining_level(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[np.ndarray] = []

        def spy(gray: np.ndarray, page_rect: Rect | None = None) -> None:
            seen.append(gray.copy())

        monkeypatch.setattr(
            "scantailor.filters.select_content.content_finder.find_content_rect", spy
        )
        page = np.full((40, 60), 200, dtype=np.uint8)
        page[10:20, 30:40] = 70
        outside = np.zeros(page.shape, dtype=bool)
        outside[:, :6] = True
        page[outside] = 255

        find_content_box(page, dpi=150.0, outside=outside)

        assert (seen[0][:, :6] == 70).all()
        assert (seen[0][:, 6:] == page[:, 6:]).all()

    def test_all_outside_finds_nothing(self) -> None:
        page = _text_page()

        result = find_content_box(
            page, dpi=150.0, outside=np.ones(page.shape, dtype=bool)
        )

        assert result.confidence == 0.0

    def test_mask_is_not_modified(self) -> None:
        page = _text_page()
        outside = np.zeros(page.shape, dtype=bool)
        outside[:, :5] = True
        before = outside.copy()

        find_content_box(page, dpi=150.0, outside=outside)

        assert np.array_equal(outside, before)


class TestPageBox:
    """Everything outside the page box counts as shadow."""

    def test_content_beyond_the_page_box_is_ignored(self) -> None:
        page = _text_page()
        left, _top, _, _bottom = _text_extent(page)
        page_box = ContentBox(x=0, y=0, width=500, height=PAGE_HEIGHT)

        box = find_content_box(page, dpi=150.0, page_box=page_box).content_box

        assert box.x == pytest.approx(left, abs=3)
        assert box.right <= 505

    def test_page_box_covering_the_image_changes_nothing(self) -> None:
        page = _text_page()
        whole = ContentBox(x=0, y=0, width=PAGE_WIDTH, height=PAGE_HEIGHT)

        with_box = find_content_box(page, dpi=150.0, page_box=whole).content_box
        without = find_content_box(page, dpi=150.0).content_box

        assert with_box == without


class TestNoContent:
    """Pages without content get an empty box, as upstream's finder returns."""

    @pytest.mark.parametrize("level", [0, 255])
    def test_flat_page_gets_an_empty_box_with_zero_confidence(self, level: int) -> None:
        page = np.full((300, 200), level, dtype=np.uint8)

        result = find_content_box(page, dpi=150.0)

        assert result.confidence == 0.0
        assert result.content_box.is_empty()

    def test_a_dark_band_along_the_edge_is_no_content(self) -> None:
        page = np.full((300, 200), 230, dtype=np.uint8)
        page[:, :10] = 30

        assert find_content_box(page, dpi=150.0).content_box.is_empty()

    def test_a_lone_stroke_too_long_for_a_glyph_is_no_content(self):
        """A 3 px wide stroke 40 px tall is a line, not a page number."""
        page = np.full((300, 200), 230, dtype=np.uint8)
        page[200:240, 100:103] = 30

        assert find_content_box(page, dpi=150.0).content_box.is_empty()

    def test_a_lone_speck_under_8_px_each_way_is_no_content(self):
        page = np.full((300, 200), 230, dtype=np.uint8)
        page[200:206, 100:106] = 30

        assert find_content_box(page, dpi=150.0).content_box.is_empty()


@pytest.mark.parametrize(
    ("width", "height", "dropped"),
    [(7, 7, True), (7, 8, False), (7, 28, False), (7, 29, True), (29, 7, True)],
)
def test_a_box_under_8_px_wide_is_dropped_only_as_a_speck_or_a_line(
    width, height, dropped
):
    """Under 8 px both ways is a speck; one side over 4 times the other is a line."""
    assert _is_line_or_speck(Rect(0, 0, width - 1, height - 1)) is dropped


# One pixel of slack on each side, plus a pixel of the folio's anti-aliased
# edge that the binarisation may take as ink.
_FOLIO_TOLERANCE_PX = 2


class TestLonePageNumber:
    """A page that holds only its page number keeps the number as its content."""

    @pytest.mark.parametrize("folio", [1, 7, 42, 123])
    def test_the_box_hugs_the_page_number(self, sample_book_tool, folio):
        """The folio is 6 px wide for 1 and 29 px for 123, at 150 dpi."""
        rgb, _ = sample_book_tool.render_folio_only_page(folio)
        page = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rows, columns = np.nonzero(page < 128)

        box = find_content_box(page, dpi=150.0).content_box

        assert box.x == pytest.approx(columns.min(), abs=_FOLIO_TOLERANCE_PX)
        assert box.y == pytest.approx(rows.min(), abs=_FOLIO_TOLERANCE_PX)
        assert box.right == pytest.approx(columns.max() + 1, abs=_FOLIO_TOLERANCE_PX)
        assert box.bottom == pytest.approx(rows.max() + 1, abs=_FOLIO_TOLERANCE_PX)

    def test_the_paper_edge_stays_out_beside_a_tiny_number(self, sample_book_tool):
        """The strips of scanner bed cover far more area than the number does."""
        rgb, folio = sample_book_tool.render_folio_only_page(7)
        page = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        x, y = folio.x, folio.baseline
        page[y - 30 : y + 10, x - 10 : x + 40] = np.median(page)
        cv2.putText(
            page, "17", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.29, 20, 1, cv2.LINE_AA
        )
        rows, columns = np.nonzero(page < 128)

        box = find_content_box(page, dpi=150.0).content_box

        assert box.x == pytest.approx(columns.min(), abs=_FOLIO_TOLERANCE_PX)
        assert box.right == pytest.approx(columns.max() + 1, abs=_FOLIO_TOLERANCE_PX)
        assert box.bottom == pytest.approx(rows.max() + 1, abs=_FOLIO_TOLERANCE_PX)


def _short_page_with_marks(*marks: tuple[int, int, int, int]) -> np.ndarray:
    """Return three lines of text and dark marks in the space below them.

    Args:
        *marks (tuple[int, int, int, int]): Left, top, width and height of each
            mark.

    Returns:
        numpy.ndarray of numpy.uint8: The page.
    """
    page = _text_page()
    page[TEXT_TOP + 3 * LINE_PITCH :] = PAPER
    for left, top, width, height in marks:
        page[top : top + height, left : left + width] = INK
    return page


class TestMarkFarBelowTheText:
    """The text ends 740 px above the marks, much further than any edge is from them."""

    @pytest.mark.parametrize("width", [24, 6], ids=["two_digits", "a_lone_1"])
    def test_a_page_number_clear_of_the_edges_is_kept(self, width):
        page = _short_page_with_marks((640, 1080, width, 17))

        box = find_content_box(page, dpi=150.0).content_box

        assert box.bottom == pytest.approx(1080 + 17, abs=2)

    @pytest.mark.parametrize(
        "marks",
        [
            pytest.param([(640, 1080, 8, 10)], id="speck"),
            pytest.param(
                [(440, 1080, 8, 10), (640, 1080, 8, 10)], id="two_specks_200_px_apart"
            ),
            pytest.param(
                [(640 + step, 1080 + step, 2, 1) for step in range(30)],
                id="pencil_stroke_filling_6_percent_of_its_block",
            ),
            pytest.param(
                [(860, 1080, 24, 17)], id="number_sized_mark_16_px_from_the_right_edge"
            ),
        ],
    )
    def test_dirt_is_dropped(self, marks):
        page = _short_page_with_marks(*marks)
        _, _, _, text_bottom = _text_extent(_short_page_with_marks())

        box = find_content_box(page, dpi=150.0).content_box

        assert box.bottom == pytest.approx(text_bottom, abs=2)


def _printed_page(last_line: int) -> np.ndarray:
    """Return a 110 x 169 mm page of printed lines at 300 dpi.

    Args:
        last_line (int): Row the lines stop at.

    Returns:
        numpy.ndarray of numpy.uint8: The page.
    """
    page = np.full((2000, 1300), PAPER, dtype=np.uint8)
    text = "The quick brown fox jumps over the lazy dog"
    for baseline in range(180, last_line, 60):
        _print(page, text, (110, baseline), 1.4, 3)
    return page


def _print(
    page: np.ndarray, text: str, at: tuple[int, int], size: float, stroke: int
) -> None:
    """Print a line of text on a page.

    Args:
        page (numpy.ndarray of numpy.uint8): The page; modified.
        text (str): What to print.
        at (tuple[int, int]): Left end of the baseline.
        size (float): Font scale.
        stroke (int): Thickness of the strokes in pixels.
    """
    font = cv2.FONT_HERSHEY_COMPLEX
    cv2.putText(page, text, at, font, size, INK, stroke, cv2.LINE_AA)


def test_a_drawing_close_to_the_page_edges_stays_in_the_box_with_its_caption():
    """The drawing is nearer to the edges than to the caption, but far larger."""
    page = np.full((2000, 1300), PAPER, dtype=np.uint8)
    x = np.arange(60, 1240)
    for y in range(80, 860, 50):
        wave = np.column_stack([x, y + 14 * np.sin(x / 17)]).astype(np.int32)
        cv2.polylines(page, [wave], False, INK, 3)
    _print(page, "Plate 1", (560, 1160), 1.0, 2)

    box = find_content_box(page, dpi=300.0).content_box

    assert box.x == pytest.approx(60, abs=6)
    assert box.y == pytest.approx(66, abs=6)
    assert box.bottom == pytest.approx(1160, abs=6)


@pytest.mark.parametrize(
    "bars",
    [
        pytest.param([], id="line_of_small_print"),
        pytest.param([(200, 24, 200, 16)], id="short_bar"),
        pytest.param(
            [(left, 24, 180, 80) for left in range(200, 1100, 190)],
            id="row_of_dark_pictures",
        ),
    ],
)
def test_print_unlike_a_paper_edge_is_kept_close_to_the_page_edge(bars):
    """The page holds little else. A bar is its left, top, width and height."""
    page = np.full((2000, 1300), PAPER, dtype=np.uint8)
    if not bars:
        _print(page, "The quick brown fox jumps over the lazy dog", (200, 36), 0.6, 2)
    for left, top, width, height in bars:
        page[top : top + height, left : left + width] = INK
    printed_top = np.flatnonzero((page < 128).any(axis=1)).min()
    _print(page, "Plate 1", (300, 500), 1.4, 3)

    box = find_content_box(page, dpi=300.0).content_box

    assert box.y == pytest.approx(printed_top, abs=6)


class TestLoneMarkFarBelowPrintedLines:
    """The mark is 200 px above the foot at 300 dpi and 900 px below the text."""

    def test_a_one_digit_page_number_in_6_point_type_is_kept(self):
        page = _printed_page(900)
        _print(page, "4", (640, 1800), 0.7, 2)

        box = find_content_box(page, dpi=300.0).content_box

        assert box.bottom == pytest.approx(1800, abs=6)

    @pytest.mark.parametrize("width", [20, 5], ids=["blob", "upright_scratch"])
    def test_dirt_as_tall_as_a_digit_is_dropped(self, width):
        page = _printed_page(900)
        text_bottom = np.flatnonzero((page < 128).any(axis=1)).max()
        page[1780:1800, 640 : 640 + width] = INK

        box = find_content_box(page, dpi=300.0).content_box

        assert box.bottom == pytest.approx(text_bottom, abs=6)


class TestMarkNearTheEdge:
    """Marks near the lower edge of a tightly cropped page, far below its text."""

    @pytest.mark.parametrize("number", ["128", "20"], ids=["apart", "touching"])
    def test_a_page_number_3_mm_from_the_edge_is_kept(self, number):
        page = _printed_page(1700)
        _print(page, number, (630, 1964), 0.8, 2)

        box = find_content_box(page, dpi=300.0).content_box

        assert box.bottom == pytest.approx(1964, abs=6)

    @pytest.mark.parametrize(
        "marks",
        [
            pytest.param([(630, 1940, 24, 24)], id="blob"),
            pytest.param([(630, 1940, 24, 24), (664, 1940, 24, 24)], id="two_blobs"),
            pytest.param([(630, 1940, 6, 24), (642, 1940, 6, 24)], id="staple_legs"),
            pytest.param([(200, 1894, 70, 70), (1000, 1894, 70, 70)], id="punch_holes"),
            pytest.param([(0, 1948, 1300, 16)], id="paper_edge"),
        ],
    )
    def test_dirt_3_mm_from_the_edge_is_dropped(self, marks):
        """A mark is its left, top, width and height."""
        page = _printed_page(1700)
        text_bottom = np.flatnonzero((page < 128).any(axis=1)).max()
        for left, top, width, height in marks:
            page[top : top + height, left : left + width] = INK

        box = find_content_box(page, dpi=300.0).content_box

        assert box.bottom == pytest.approx(text_bottom, abs=6)

    def test_letters_2_mm_from_the_edge_are_dropped(self):
        """So close to the edge, letters are the cut end of something else."""
        page = _printed_page(1700)
        text_bottom = np.flatnonzero((page < 128).any(axis=1)).max()
        _print(page, "128", (630, 1976), 0.8, 2)

        box = find_content_box(page, dpi=300.0).content_box

        assert box.bottom == pytest.approx(text_bottom, abs=6)


class TestFindContentRect:
    """The 150 dpi core returns an inclusive rectangle with a pixel of slack."""

    def test_returns_none_without_ink(self) -> None:
        assert find_content_rect(np.full((200, 200), 255, dtype=np.uint8)) is None

    def test_rect_surrounds_the_text(self) -> None:
        page = _text_page()
        left, top, right, bottom = _text_extent(page)

        rect = find_content_rect(page)

        assert isinstance(rect, Rect)
        assert rect.left <= left <= rect.right
        assert rect.top <= top <= rect.bottom
        assert rect.right >= right - 1
        assert rect.bottom >= bottom - 1


def test_the_wide_and_tall_whitespace_searches_are_freed_before_the_third(
    monkeypatch,
) -> None:
    earlier_alive = []
    searches = []

    class Watched(finder.WhitespaceSearch):
        def __init__(self, *args, **kwargs) -> None:
            earlier_alive.append([search() is not None for search in searches])
            super().__init__(*args, **kwargs)
            searches.append(weakref.ref(self))

        def with_powers(self, *powers):
            search = super().with_powers(*powers)
            searches.append(weakref.ref(search))
            return search

    monkeypatch.setattr(finder, "WhitespaceSearch", Watched)
    ink = _text_page() < 128

    finder._content_blocks(ink, ink)

    assert earlier_alive == [[], [False, False]]
