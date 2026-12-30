"""ThumbnailDelegate painting, sampled from the pixels it draws."""

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from scantailor.app.ui import icons
from scantailor.app.ui.theme.palette import build_palette
from scantailor.app.ui.theme.tokens import DARK, LIGHT, Tokens
from scantailor.app.ui.thumbnails.cache import device_size
from scantailor.app.ui.thumbnails.model import DeviantRole, IsCurrentRole, StatusRole
from scantailor.app.ui.thumbnails.widget import (
    _FRAME_MARGIN,
    _PADDING,
    ThumbnailDelegate,
    _caption_height,
)
from scantailor.core.page_status import PageStatus

THUMBNAIL = QtCore.QSize(60, 80)
TOLERANCE = 3


PICTURE_COLOUR = QtGui.QColor("#808080")


def _paint_cell(
    tokens: Tokens, *, selected: bool, current: bool, rendered: bool = True
) -> tuple[QtGui.QImage, QtGui.QPalette, QtCore.QRect]:
    """Paint one cell of a one-row model on the window background.

    A cell that is not ``rendered`` has no picture yet, as while the thumbnail
    is still being produced.
    """
    palette = build_palette(tokens)
    model = QtGui.QStandardItemModel()
    item = QtGui.QStandardItem("Page 12")
    if rendered:
        picture = QtGui.QImage(60, 80, QtGui.QImage.Format.Format_RGB32)
        picture.fill(PICTURE_COLOUR)
        item.setData(picture, QtCore.Qt.ItemDataRole.DecorationRole)
    item.setData(current, IsCurrentRole)
    model.appendRow(item)

    delegate = ThumbnailDelegate(THUMBNAIL)
    cell = QtCore.QRect(
        QtCore.QPoint(0, 0),
        delegate.sizeHint(QtWidgets.QStyleOptionViewItem(), model.index(0, 0)),
    )
    image = QtGui.QImage(cell.size(), QtGui.QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(palette.color(QtGui.QPalette.ColorRole.Window))

    option = QtWidgets.QStyleOptionViewItem()
    option.rect = cell  # type: ignore[attr-defined]
    option.palette = palette  # type: ignore[attr-defined]
    if selected:
        option.state |= QtWidgets.QStyle.StateFlag.State_Selected  # type: ignore[attr-defined]
    painter = QtGui.QPainter(image)
    delegate.paint(painter, option, model.index(0, 0))
    painter.end()
    return image, palette, cell


@pytest.mark.parametrize("ratio", [1.0, 1.25, 1.5, 2.0])
def test_a_picture_made_for_the_screen_is_drawn_pixel_for_pixel(ratio):
    cell = QtCore.QSize(61, 81)
    box = device_size(cell, ratio)
    noise = np.random.default_rng(1).integers(0, 256, (box.height(), box.width()))
    pixels = noise.astype(np.uint8).tobytes()
    picture = QtGui.QImage(
        pixels,
        box.width(),
        box.height(),
        box.width(),
        QtGui.QImage.Format.Format_Grayscale8,
    )
    model = QtGui.QStandardItemModel()
    item = QtGui.QStandardItem()
    item.setData(picture, QtCore.Qt.ItemDataRole.DecorationRole)
    model.appendRow(item)
    delegate = ThumbnailDelegate(cell)
    screen = QtGui.QImage(
        device_size(delegate.cell_size() + QtCore.QSize(5, 5), ratio),
        QtGui.QImage.Format.Format_RGB32,
    )
    screen.setDevicePixelRatio(ratio)
    screen.fill(QtCore.Qt.GlobalColor.white)
    option = QtWidgets.QStyleOptionViewItem()
    option.rect = QtCore.QRect(QtCore.QPoint(3, 3), delegate.cell_size())  # type: ignore[attr-defined]

    painter = QtGui.QPainter(screen)
    delegate.paint(painter, option, model.index(0, 0))
    painter.end()

    screen.setDevicePixelRatio(1.0)
    shown = screen.convertToFormat(QtGui.QImage.Format.Format_Grayscale8)
    start = round((3 + _PADDING) * ratio)
    assert any(
        shown.copy(QtCore.QRect(QtCore.QPoint(x, y), box)) == picture
        for x in range(start - 1, start + 2)
        for y in range(start - 1, start + 2)
    )


def _paint_marked(
    status: PageStatus,
    *,
    deviant: bool = False,
    cell: tuple[int, int] = (250, 160),
    picture: tuple[int, int] = (60, 80),
    ratio: float = 1.0,
) -> np.ndarray:
    """Paint a white page on white, with its marks.

    Args:
        status (PageStatus): Status of the page.
        deviant (bool): Whether the page stands out from the others.
        cell (tuple[int, int]): Box the picture is fitted in, in logical pixels.
        picture (tuple[int, int]): Shape of the picture.
        ratio (float): Device pixels per logical pixel.

    Returns:
        np.ndarray: Darkness of each device pixel above the caption as (height, width),
        0 where nothing is drawn.
    """
    page = QtGui.QImage(*picture, QtGui.QImage.Format.Format_RGB32)
    page.fill(QtCore.Qt.GlobalColor.white)
    model = QtGui.QStandardItemModel()
    item = QtGui.QStandardItem()
    item.setData(page, QtCore.Qt.ItemDataRole.DecorationRole)
    item.setData(status, StatusRole)
    item.setData(deviant, DeviantRole)
    model.appendRow(item)
    delegate = ThumbnailDelegate(QtCore.QSize(*cell))
    screen = QtGui.QImage(
        device_size(delegate.cell_size(), ratio), QtGui.QImage.Format.Format_RGB32
    )
    screen.setDevicePixelRatio(ratio)
    screen.fill(QtCore.Qt.GlobalColor.white)
    option = QtWidgets.QStyleOptionViewItem()
    option.rect = QtCore.QRect(QtCore.QPoint(0, 0), delegate.cell_size())  # type: ignore[attr-defined]
    painter = QtGui.QPainter(screen)
    delegate.paint(painter, option, model.index(0, 0))
    painter.end()
    pixels = np.frombuffer(screen.constBits(), np.uint8)
    pixels = pixels.reshape(screen.height(), screen.width(), 4)
    above_caption = pixels[: round((_PADDING + cell[1]) * ratio), :, :3]
    return (255 - above_caption.astype(int)).sum(axis=2)


MARKED = (PageStatus.MISSING, PageStatus.OUT_OF_DATE)


@pytest.mark.parametrize("status", MARKED)
def test_a_mark_is_as_heavy_on_screen_at_every_scaling(status):
    once, twice = (_paint_marked(status, ratio=ratio).sum() for ratio in (1.0, 2.0))

    assert twice / 4 == pytest.approx(once, rel=0.1)


@pytest.mark.parametrize("status", MARKED)
@pytest.mark.parametrize("cell", [(100, 64), (250, 160), (1000, 640)])
@pytest.mark.parametrize("picture", [(60, 80), (80, 60), (20, 80)])
def test_a_mark_fills_the_drawn_picture_and_stays_inside_it(status, cell, picture):
    ink = _paint_marked(status, cell=cell, picture=picture) > 100
    scale = min(cell[0] / picture[0], cell[1] / picture[1])
    drawn = scale * picture[0], scale * picture[1]
    rows, columns = np.nonzero(ink)

    for found, extent, middle in (
        (columns, drawn[0], _PADDING + cell[0] / 2),
        (rows, drawn[1], _PADDING + cell[1] / 2),
    ):
        assert np.ptp(found) + 1 <= extent
        assert np.ptp(found) + 1 >= 0.55 * min(drawn)
        assert (found.min() + found.max()) / 2 == pytest.approx(middle, abs=1.5)


@pytest.mark.parametrize("status", MARKED)
@pytest.mark.parametrize("cell", [(100, 64), (250, 160), (1000, 640)])
def test_the_page_shows_through_the_strokes_of_a_mark(status, cell):
    ink = _paint_marked(status, cell=cell)
    rows = np.nonzero(ink.any(axis=1))[0]
    across = ink[rows.min() + np.ptp(rows) // 3]
    first, second = np.nonzero((across[1:] > 100) & (across[:-1] <= 100))[0][:2]

    # The row crosses the stroke on the left, of which only the edges are drawn.
    assert second - first < 0.13 * cell[1]
    assert across[first:second].min() < 100


@pytest.mark.parametrize("cell", [(100, 64), (250, 160), (1000, 640)])
def test_the_arrows_leave_room_for_the_mark_of_a_page_that_stands_out(cell):
    arrows, asterisk, both = (
        _paint_marked(status, deviant=deviant, cell=cell) > 60
        for status, deviant in (
            (PageStatus.OUT_OF_DATE, False),
            (PageStatus.UP_TO_DATE, True),
            (PageStatus.OUT_OF_DATE, True),
        )
    )

    assert not (arrows & asterisk).any()
    assert np.array_equal(both, arrows | asterisk)


def test_a_mark_is_drawn_once_and_kept_between_paints():
    icons.hollow_glyph.cache_clear()

    for _paint in range(3):
        _paint_marked(PageStatus.OUT_OF_DATE)

    assert icons.hollow_glyph.cache_info().misses == 1


def _blend(top: QtGui.QColor, base: QtGui.QColor) -> QtGui.QColor:
    alpha = top.alphaF()
    return QtGui.QColor.fromRgbF(
        top.redF() * alpha + base.redF() * (1 - alpha),
        top.greenF() * alpha + base.greenF() * (1 - alpha),
        top.blueF() * alpha + base.blueF() * (1 - alpha),
    )


def _distance(a: QtGui.QColor, b: QtGui.QColor) -> int:
    return max(
        abs(a.red() - b.red()), abs(a.green() - b.green()), abs(a.blue() - b.blue())
    )


@pytest.fixture(params=[LIGHT, DARK], ids=["light", "dark"])
def tokens(request: pytest.FixtureRequest) -> Tokens:
    return request.param


def test_selected_cell_fills_the_inset_frame_with_the_translucent_highlight(
    qapp: QtWidgets.QApplication, tokens: Tokens
):
    image, palette, _cell = _paint_cell(tokens, selected=True, current=False)
    window = palette.color(QtGui.QPalette.ColorRole.Window)
    expected = _blend(palette.color(QtGui.QPalette.ColorRole.Highlight), window)
    # One pixel left of the picture is inside the frame margin and outside the image.
    sample = image.pixelColor(_PADDING - 1, _PADDING + THUMBNAIL.height() // 2)

    assert _distance(sample, expected) <= TOLERANCE
    assert _distance(sample, window) > TOLERANCE


def test_unselected_cell_leaves_the_background_untouched(
    qapp: QtWidgets.QApplication, tokens: Tokens
):
    image, palette, _cell = _paint_cell(tokens, selected=False, current=False)
    window = palette.color(QtGui.QPalette.ColorRole.Window)

    sample = image.pixelColor(_PADDING - 1, _PADDING + THUMBNAIL.height() // 2)

    assert _distance(sample, window) <= TOLERANCE


def test_rendered_cell_draws_its_picture_inside_the_frame(
    qapp: QtWidgets.QApplication, tokens: Tokens
):
    image, palette, _cell = _paint_cell(tokens, selected=False, current=False)
    window = palette.color(QtGui.QPalette.ColorRole.Window)
    centre = image.pixelColor(
        _PADDING + THUMBNAIL.width() // 2, _PADDING + THUMBNAIL.height() // 2
    )
    corner = image.pixelColor(_PADDING + 2, _PADDING + 2)
    outside = image.pixelColor(_PADDING - 3, _PADDING + THUMBNAIL.height() // 2)

    assert _distance(centre, PICTURE_COLOUR) <= TOLERANCE
    assert _distance(corner, PICTURE_COLOUR) <= TOLERANCE
    assert _distance(outside, window) <= TOLERANCE


def test_cell_without_a_picture_shows_an_empty_outline_and_no_picture(
    qapp: QtWidgets.QApplication, tokens: Tokens
):
    image, palette, _cell = _paint_cell(
        tokens, selected=False, current=False, rendered=False
    )
    window = palette.color(QtGui.QPalette.ColorRole.Window)
    middle = _PADDING + THUMBNAIL.height() // 2
    centre = image.pixelColor(_PADDING + THUMBNAIL.width() // 2, middle)
    outline = [image.pixelColor(x, middle) for x in (_PADDING - 1, _PADDING)]

    assert _distance(centre, window) <= TOLERANCE
    assert max(_distance(c, window) for c in outline) > TOLERANCE


def test_cell_without_a_picture_still_marks_the_current_page(
    qapp: QtWidgets.QApplication, tokens: Tokens
):
    image, palette, _cell = _paint_cell(
        tokens, selected=True, current=True, rendered=False
    )
    accent = palette.color(QtGui.QPalette.ColorRole.Accent)
    middle = _PADDING + THUMBNAIL.height() // 2

    on_frame = image.pixelColor(_PADDING - _FRAME_MARGIN - 1, middle)

    assert _distance(on_frame, accent) <= TOLERANCE


def test_current_page_gets_an_accent_frame_around_the_selection_fill(
    qapp: QtWidgets.QApplication, tokens: Tokens
):
    image, palette, _cell = _paint_cell(tokens, selected=True, current=True)
    accent = palette.color(QtGui.QPalette.ColorRole.Accent)
    middle = _PADDING + THUMBNAIL.height() // 2

    on_frame = image.pixelColor(_PADDING - _FRAME_MARGIN - 1, middle)
    inside_frame = image.pixelColor(_PADDING - 1, middle)

    assert _distance(on_frame, accent) <= TOLERANCE
    assert _distance(inside_frame, accent) > TOLERANCE


def test_caption_is_drawn_in_the_text_colour_below_the_frame(
    qapp: QtWidgets.QApplication, tokens: Tokens
):
    image, palette, _cell = _paint_cell(tokens, selected=True, current=False)
    window = palette.color(QtGui.QPalette.ColorRole.Window)
    text = palette.color(QtGui.QPalette.ColorRole.Text)
    top = _PADDING + THUMBNAIL.height() + _FRAME_MARGIN
    pixels = [
        image.pixelColor(x, y)
        for y in range(top, top + _caption_height())
        for x in range(_PADDING, _PADDING + THUMBNAIL.width())
    ]
    inked = [c for c in pixels if _distance(c, window) > TOLERANCE]

    assert inked, "the caption drew nothing on the plain background"
    # Small anti-aliased text may never cover a whole pixel, so ask for one pixel
    # nine tenths of the way from the background to the text colour.
    assert min(_distance(c, text) for c in inked) <= _distance(window, text) / 10
    assert all(
        _distance(c, window) <= TOLERANCE
        or _distance(c, text) < _distance(window, text)
        for c in inked
    )
