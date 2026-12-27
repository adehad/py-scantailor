"""Tests for the stage list: its rows, their look, and moving plugins."""

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from scantailor.app.ui import icons, theme
from scantailor.app.ui.theme.tokens import DARK, LIGHT
from scantailor.app.ui.widgets.stage_list_view import (
    FIRST_STEP_ROW,
    StageListView,
    StepRow,
)
from scantailor.core.stage_sequence import StageSequence
from tests.ui.conftest import flush_events


@pytest.fixture
def stage_list(qtbot) -> StageListView:
    view = StageListView()
    # The stylesheet finds the list by this name.
    view.setObjectName("filterList")
    qtbot.addWidget(view)
    view.set_stages(StageSequence())
    view.resize(320, view.height())
    view.show()
    qtbot.waitExposed(view)
    return view


def displayed_text(view: StageListView, row: int) -> str:
    index = view.model().index(row, 0)
    option = QtWidgets.QStyleOptionViewItem()
    view.itemDelegateForColumn(0).initStyleOption(option, index)
    return option.text


def test_each_row_shows_its_number_before_the_name_in_one_cell(stage_list):
    assert not stage_list.verticalHeader().isVisible()
    assert displayed_text(stage_list, 0) == "1\u2007\u2007Fix Orientation"
    assert displayed_text(stage_list, 5) == "6\u2007\u2007Output"


def test_stage_numbers_use_tabular_figures(stage_list):
    index = stage_list.model().index(2, 0)
    option = QtWidgets.QStyleOptionViewItem()
    stage_list.itemDelegateForColumn(0).initStyleOption(option, index)
    assert option.font.isFeatureSet(QtGui.QFont.Tag("tnum"))


def test_rows_and_the_play_button_grow_with_the_font(stage_list, qtbot):
    stage_list.set_batch_processing_possible(True)
    stage_list.selectRow(1)
    row_before = stage_list.rowHeight(0)
    button = stage_list._launch_btn
    assert button is not None
    button_before = button.height()
    assert button_before >= 24

    font = stage_list.font()
    font.setPointSizeF(font.pointSizeF() + 4)
    stage_list.setFont(font)
    flush_events()

    assert stage_list.rowHeight(0) > row_before
    assert button.height() > button_before
    assert stage_list.height() >= 6 * stage_list.rowHeight(0)


@pytest.mark.parametrize("scheme", theme.SCHEMES)
def test_the_selected_stage_is_a_neutral_fill_with_an_accent_bar(qapp, qtbot, scheme):
    theme.apply_theme(qapp, scheme)
    tokens = DARK if scheme == "dark" else LIGHT
    view = StageListView()
    view.setObjectName("filterList")
    qtbot.addWidget(view)
    view.set_stages(StageSequence())
    view.resize(320, view.height())
    view.show()
    qtbot.waitExposed(view)
    view.selectRow(3)
    flush_events()

    image = view.viewport().grab().toImage()
    row = view.rowViewportPosition(3) + view.rowHeight(3) // 2
    inside = view.columnWidth(0) - 20
    fill = image.pixelColor(inside, row)
    bar = image.pixelColor(1, row)
    unselected = image.pixelColor(inside, view.rowViewportPosition(0) + 4)
    accent = QtGui.QColor(tokens.accent)

    assert abs(fill.hue() - accent.hue()) > 60 or fill.saturation() < 40
    assert fill != unselected
    assert bar == accent


@pytest.fixture
def step_list(stage_list, qtbot) -> StageListView:
    """Return a list with three plugins, the last of which cannot run."""
    stage_list.set_steps(
        [
            StepRow("A", "Finds words"),
            StepRow("B", "Finds words"),
            StepRow("C", "Turned off", "The plugin C is turned off."),
        ]
    )
    flush_events()
    # A button that an earlier test left pressed would turn moves into drags.
    qtbot.mouseRelease(stage_list.viewport(), QtCore.Qt.MouseButton.LeftButton)
    return stage_list


def row_centre(view: StageListView, step: int) -> QtCore.QPoint:
    index = view.model().index(FIRST_STEP_ROW + step, 0)
    return view.visualRect(index).center()


def shown_arrows(view: StageListView) -> dict[int, tuple[bool, bool]]:
    """Return for each plugin with arrows whether it can go up and down."""
    arrows = {}
    for up in view.findChildren(QtWidgets.QToolButton, "moveStepUp"):
        if up.isVisible():
            pair = up.parentWidget()
            down = pair.findChild(QtWidgets.QToolButton, "moveStepDown")
            row = view.rowAt(pair.geometry().center().y())
            arrows[row - FIRST_STEP_ROW] = (up.isEnabled(), down.isEnabled())
    return arrows


def test_only_the_selected_and_the_hovered_plugin_have_arrows(step_list, qtbot):
    assert shown_arrows(step_list) == {}

    step_list.selectRow(FIRST_STEP_ROW)
    qtbot.mouseMove(step_list.viewport(), row_centre(step_list, 2))
    assert shown_arrows(step_list) == {0: (False, True), 2: (True, False)}

    qtbot.mouseMove(step_list.viewport(), row_centre(step_list, 1))
    assert shown_arrows(step_list) == {0: (False, True), 1: (True, True)}

    step_list.set_steps_movable(False)
    assert shown_arrows(step_list) == {0: (False, False), 1: (False, False)}

    step_list.set_steps([StepRow("A", "Finds words")])
    assert shown_arrows(step_list) == {}


def test_the_arrows_go_when_the_plugin_under_the_mouse_is_removed(step_list, qtbot):
    qtbot.mouseMove(step_list.viewport(), row_centre(step_list, 2))
    step_list.set_steps([StepRow("A", "Finds words"), StepRow("B", "Finds words")])

    assert shown_arrows(step_list) == {}


def test_the_arrows_are_large_enough_to_hit_and_leave_the_name_free(step_list, qtbot):
    step_list.selectRow(FIRST_STEP_ROW + 1)
    buttons = [
        step_list.findChild(QtWidgets.QToolButton, name)
        for name in ("moveStepUp", "moveStepDown")
    ]
    index = step_list.model().index(FIRST_STEP_ROW + 1, 0)
    option = QtWidgets.QStyleOptionViewItem()
    step_list.initViewItemOption(option)
    option.rect = step_list.visualRect(index)
    name_left = step_list.itemDelegateForColumn(0).name_left(option, index)

    assert all(button.width() >= 24 for button in buttons)
    height = sum(button.height() for button in buttons)
    # The line below the row takes the last pixel.
    assert height >= step_list.rowHeight(index.row()) - 1
    assert buttons[0].parentWidget().geometry().right() < name_left


@pytest.mark.parametrize(
    ("key", "selected", "moves"),
    [("Up", 1, [(1, 0)]), ("Down", 1, [(1, 2)]), ("Up", 0, []), ("Down", 2, [])],
)
def test_alt_and_an_arrow_key_move_the_selected_plugin(
    step_list, qtbot, key, selected, moves
):
    asked = []
    step_list.move_step_requested.connect(lambda *move: asked.append(move))
    step_list.selectRow(FIRST_STEP_ROW + selected)

    qtbot.keyClick(
        step_list,
        getattr(QtCore.Qt.Key, f"Key_{key}"),
        QtCore.Qt.KeyboardModifier.AltModifier,
    )

    assert asked == moves


@pytest.mark.parametrize(
    ("dragged", "over", "below", "move"),
    [
        (0, 2, 5, (0, 2)),
        (0, 1, 5, (0, 1)),
        (2, 0, -5, (2, 0)),
        (1, 1, 5, None),
        (1, -1, 0, None),
    ],
    ids=[
        "to the end",
        "past the next one",
        "to the start",
        "to its own place",
        "on the heading",
    ],
)
def test_a_plugin_can_be_dragged_only_among_the_plugins(
    step_list, monkeypatch, dragged, over, below, move
):
    asked = []
    step_list.move_step_requested.connect(lambda *to: asked.append(to))
    point = QtCore.QPointF(row_centre(step_list, over) + QtCore.QPoint(0, below))

    def drop(drag: QtGui.QDrag, _action: QtCore.Qt.DropAction) -> QtCore.Qt.DropAction:
        """Stand in for the loop in which the system follows the mouse."""
        event = QtGui.QDropEvent(
            point,
            QtCore.Qt.DropAction.MoveAction,
            drag.mimeData(),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        step_list.dropEvent(event)
        accepted = event.isAccepted()
        actions = QtCore.Qt.DropAction
        return actions.MoveAction if accepted else actions.IgnoreAction

    monkeypatch.setattr(QtGui.QDrag, "exec", drop)
    step_list.selectRow(FIRST_STEP_ROW + dragged)
    step_list.startDrag(QtCore.Qt.DropAction.MoveAction)

    assert asked == ([move] if move else [])


def test_only_plugins_can_be_dragged(step_list):
    model = step_list.model()
    draggable = [
        bool(model.index(row, 0).flags() & QtCore.Qt.ItemFlag.ItemIsDragEnabled)
        for row in range(model.rowCount())
    ]
    assert draggable == [False] * FIRST_STEP_ROW + [True] * 3


def luminance(colour: QtGui.QColor) -> float:
    linear = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in colour.getRgbF()[:3]
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


@pytest.mark.parametrize("scheme", theme.SCHEMES)
def test_a_warning_is_readable_on_a_row_that_is_selected_and_hovered(
    qapp, request, qtbot, scheme
):
    theme.apply_theme(qapp, scheme)
    view = request.getfixturevalue("step_list")
    # The rows are translucent, so they need the window's own fill below them.
    window = QtWidgets.QWidget()
    qtbot.addWidget(window)
    QtWidgets.QVBoxLayout(window).addWidget(view)
    window.show()
    qtbot.waitExposed(window)
    view.selectRow(FIRST_STEP_ROW + 2)
    qtbot.mouseMove(view.viewport(), row_centre(view, 2))
    flush_events()

    image = window.grab().toImage()
    rect = view.visualRect(view.model().index(FIRST_STEP_ROW + 2, 0))
    inside = rect.topRight() + QtCore.QPoint(-20, 4)
    fill = image.pixelColor(view.viewport().mapTo(window, inside))
    view.setParent(None)
    ink = icons.mode_color(QtGui.QIcon.Mode.Normal, "warning")
    dark, light = sorted((luminance(fill), luminance(ink)))
    assert (light + 0.05) / (dark + 0.05) >= 4.5


def test_a_plugin_that_cannot_run_says_so_to_a_screen_reader(step_list):
    index = step_list.model().index(FIRST_STEP_ROW + 2, 0)

    spoken = index.data(QtCore.Qt.ItemDataRole.AccessibleTextRole)

    assert spoken == "C, Warning: The plugin C is turned off."
