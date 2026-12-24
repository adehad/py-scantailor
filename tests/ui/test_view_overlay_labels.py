"""What the Output view lays over its page: labels, and a spinner while a tab waits."""

from collections.abc import Iterator

import numpy as np
import pytest
import shiboken6
from PySide6 import QtCore, QtGui, QtWidgets
from pytestqt.qtbot import QtBot

from scantailor.app.ui import theme
from scantailor.app.ui.image_views.output import (
    ImageViewTab,
    OutputImageView,
    ViewZone,
    ZoneKind,
)
from scantailor.app.ui.theme.tokens import DARK, LIGHT, Tokens
from scantailor.app.ui.widgets.busy_note import BusyNote
from scantailor.core.models import Dpi
from scantailor.core.transformation import ImageTransformation
from scantailor.filters.output.params import DistortionModelSpec

PAGE_SIZE = 400


@pytest.fixture(params=[("light", LIGHT), ("dark", DARK)], ids=["light", "dark"])
def scheme(
    request: pytest.FixtureRequest,
    qapp: QtWidgets.QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Tokens]:
    """The application in one colour scheme, restored afterwards."""
    name, tokens = request.param
    monkeypatch.delenv(theme.THEME_ENV_VAR, raising=False)
    style = qapp.style().name()
    palette = qapp.palette()
    font = qapp.font()
    theme.apply_theme(qapp, name)
    yield tokens
    controller = qapp.findChild(QtCore.QObject, "scantailorThemeController")
    if controller is not None:
        shiboken6.delete(controller)
    qapp.setStyleSheet("")
    qapp.setStyle(style)
    qapp.setPalette(palette)
    qapp.setFont(font)


@pytest.fixture
def view(scheme: Tokens, qtbot: QtBot) -> OutputImageView:
    """An Output view on the Dewarping tab, zoomed so a black page fills it."""
    widget = OutputImageView()
    qtbot.addWidget(widget)
    widget.resize(QtCore.QSize(500, 500))
    widget.show()
    qtbot.waitExposed(widget)
    # A black page, so that a transparent label would show black.
    widget.set_image(
        np.zeros((PAGE_SIZE, PAGE_SIZE), dtype=np.uint8),
        transformation=ImageTransformation.from_size(
            PAGE_SIZE, PAGE_SIZE, Dpi.uniform(300)
        ),
    )
    widget.set_tabs(list(ImageViewTab), ImageViewTab.DEWARPING)
    # Zoomed in, the page fills the view, under the note along its bottom too.
    widget.set_zoom(3.0)
    return widget


def _corner_colour(view: OutputImageView, label: QtWidgets.QLabel) -> str:
    """The colour just inside the label's top left corner, clear of its text."""
    corner = label.geometry().topLeft() + QtCore.QPoint(1, 1)
    return view.grab().toImage().pixelColor(corner).name()


def test_the_dewarping_note_hides_the_page_under_it(
    qtbot: QtBot, view: OutputImageView, scheme: Tokens
) -> None:
    view.set_dewarp_note("2 of 33 lines kept, no page edge.")
    note = view.findChild(QtWidgets.QLabel, "dewarpMetricsNote")
    assert note is not None
    qtbot.waitUntil(note.isVisible)

    assert _corner_colour(view, note) == QtGui.QColor(scheme.viewport).name()


def test_a_tab_message_hides_the_page_under_it(
    qtbot: QtBot, view: OutputImageView, scheme: Tokens
) -> None:
    view.set_tab_message(
        ImageViewTab.DEWARPING, "Picture zones are only available in Mixed mode."
    )
    message = view.findChild(QtWidgets.QLabel, "outputTabMessage")
    assert message is not None
    qtbot.waitUntil(message.isVisible)

    assert _corner_colour(view, message) == QtGui.QColor(scheme.viewport).name()


@pytest.fixture
def note(view: OutputImageView) -> BusyNote:
    """The spinner of a Dewarping tab that has waited long enough to show it."""
    view.set_tab_waiting(ImageViewTab.DEWARPING, True)
    view._wait_delay.timeout.emit()
    return view._busy_note


def test_the_spinner_waits_for_the_delay_and_goes_with_the_wait(view):
    note = view._busy_note
    view.set_tab_waiting(ImageViewTab.DEWARPING, True)
    assert view.is_waiting()
    assert view._wait_delay.isActive()
    assert not note.isVisible()

    view._wait_delay.timeout.emit()
    assert note.isVisible()
    assert note.ring.is_turning
    assert note.ring.accessibleName() == "Rendering page…"

    view.set_current_tab(ImageViewTab.OUTPUT)
    assert not note.isVisible()
    assert not note.ring.is_turning

    view.set_current_tab(ImageViewTab.DEWARPING)
    assert view._wait_delay.isActive()
    view.set_tab_waiting(ImageViewTab.DEWARPING, False)
    assert not view._wait_delay.isActive()


def test_the_grid_cannot_be_dragged_while_its_tab_waits(qtbot, view):
    corners = ((100.0, 100.0), (300.0, 100.0))
    view.set_distortion_model(
        DistortionModelSpec(top=corners, bottom=((100.0, 300.0), (300.0, 300.0))), 2.0
    )
    changed: list[object] = []
    view.distortion_model_changed.connect(changed.append)
    button = QtCore.Qt.MouseButton.LeftButton

    def drag() -> None:
        # The first corner may have moved with the picture, so look it up.
        point = view.image_to_widget().map(view.control_points()[0][0]).toPoint()
        away = point + QtCore.QPoint(20, 20)
        qtbot.mousePress(view.viewport(), button, pos=point)
        qtbot.mouseMove(view.viewport(), away)
        qtbot.mouseRelease(view.viewport(), button, pos=away)

    view.set_tab_waiting(ImageViewTab.DEWARPING, True)
    drag()
    assert changed == []

    view.set_tab_waiting(ImageViewTab.DEWARPING, False)
    drag()
    assert len(changed) == 1


def test_a_zone_cannot_be_deleted_while_its_tab_waits(qtbot, view):
    view.set_current_tab(ImageViewTab.PICTURE_ZONES)
    square = QtGui.QPolygonF(QtCore.QRectF(100, 100, 200, 200))
    view.set_zones([ViewZone(ZoneKind.PICTURE, square)])

    def click_and_delete() -> None:
        inside = view.virtual_to_widget_point(QtCore.QPointF(200, 200)).toPoint()
        button = QtCore.Qt.MouseButton.LeftButton
        qtbot.mouseClick(view.viewport(), button, pos=inside)
        qtbot.keyClick(view.viewport(), QtCore.Qt.Key.Key_Delete)

    view.set_tab_waiting(ImageViewTab.PICTURE_ZONES, True)
    click_and_delete()
    assert len(view.zones()) == 1

    view.set_tab_waiting(ImageViewTab.PICTURE_ZONES, False)
    click_and_delete()
    assert view.zones() == []


def test_the_mouse_reaches_the_page_through_the_spinner(view, note):
    middle = note.mapTo(view, note.rect().center())

    assert view.childAt(middle) is view.viewport()


def test_the_spinner_stops_while_the_view_is_hidden(view, note):
    view.hide()
    assert not note.ring.is_turning

    view.show()
    assert note.ring.is_turning


def test_a_waiting_page_is_faded_below_the_tab_bar(view, scheme, note):
    background = QtGui.QColor(scheme.viewport)
    top = view.viewport().geometry().top()

    shot = view.grab().toImage()

    # The page is black, so the veil alone gives the colour.
    faded = shot.pixelColor(5, top + 5)
    share = OutputImageView.WAIT_VEIL_ALPHA / 255
    for got, full in zip(faded.getRgb()[:3], background.getRgb()[:3]):
        assert got == pytest.approx(full * share, abs=2)
    patch = note.mapTo(view, QtCore.QPoint(note.width() // 2, 3))
    assert shot.pixelColor(patch).name() == background.name()
    assert note.mapTo(view, QtCore.QPoint(0, 0)).y() > top
    middle = view.viewport().rect().center() - note.geometry().center()
    assert middle.manhattanLength() <= 2


def test_the_label_of_the_spinner_is_drawn_in_the_text_colour(view, scheme, note):
    label = note._label
    shot = view.grab(QtCore.QRect(label.mapTo(view, QtCore.QPoint()), label.size()))
    image = shot.toImage()
    lightness = [
        image.pixelColor(x, y).lightness()
        for x in range(image.width())
        for y in range(image.height())
    ]

    text = QtGui.QColor(scheme.text).lightness()
    assert min(abs(value - text) for value in lightness) < 20


class _PaintCounter(QtCore.QObject):
    """Counts the paint events of the widgets it watches."""

    def __init__(self, *widgets: QtWidgets.QWidget) -> None:
        super().__init__()
        self.painted: list[QtCore.QObject] = []
        for widget in widgets:
            widget.installEventFilter(self)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.Type.Paint:
            self.painted.append(watched)
        return False


def test_a_step_of_the_spinner_repaints_neither_page_nor_label(qapp, qtbot, view, note):
    ring = note.ring
    ring._timer.stop()
    qapp.processEvents()
    before = ring.grab().toImage()
    qapp.processEvents()
    counter = _PaintCounter(view.viewport(), note, note._label, ring)

    ring._timer.timeout.emit()
    qtbot.waitUntil(lambda: bool(counter.painted))

    assert counter.painted == [ring]
    assert ring.grab().toImage() != before


def test_a_long_label_wraps_in_a_narrow_view(qapp, view, note):
    height = note.height()
    note.show_text("Eine sehr lange Beschriftung für das Rendern dieser Seite")

    view.resize(160, 400)
    qapp.processEvents()

    assert view.viewport().rect().contains(note.geometry())
    assert note.height() > height
    assert note._label.height() >= note._label.heightForWidth(note._label.width())
