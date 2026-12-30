"""Tests for the stage list: how its rows look and how the user changes their order."""

from functools import partial

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from scantailor.app.ui import theme
from scantailor.app.ui.stage_list_change import ChangeKind
from scantailor.app.ui.theme import fonts
from scantailor.app.ui.theme.tokens import DARK, LIGHT, Tokens
from scantailor.app.ui.widgets.left_out_stages import LeftOutStages
from scantailor.app.ui.widgets.stage_list_view import StageListEditing, StageListView
from scantailor.core import pipeline
from scantailor.core.project import Project, StageListEntry
from scantailor.core.stage_list import StageList, propose_stage_list
from scantailor.core.stage_sequence import StageSequence
from tests.ui.conftest import flush_events


@pytest.fixture
def stage_list(qtbot) -> StageListView:
    view = StageListView()
    qtbot.addWidget(view)
    view.set_stages(StageList.of(Project(), StageSequence()).rows)
    view.resize(320, view.height())
    view.show()
    qtbot.waitExposed(view)
    return view


@pytest.fixture
def editable(stage_list) -> StageListView:
    """Return the list of a new project, which lets the user change it."""
    set_editable(stage_list, Project())
    return stage_list


def set_editable(view: StageListView, project: Project) -> None:
    """Show the stages of a project and let the user change them.

    Args:
        view (StageListView): The list.
        project (Project): The project.
    """
    stages = StageSequence()
    propose = partial(propose_stage_list, project, stages)
    rows = StageList.of(project, stages).rows
    view.set_stages(rows, StageListEditing(project.stages, propose))


@pytest.fixture
def asked(editable) -> list[tuple[ChangeKind, str, list[str]]]:
    """Record the changes the list asks for, as kind, stage and names in order."""
    changes = []
    editable.change_requested.connect(
        lambda change: changes.append(
            (change.kind, change.stage.name, [_short(e.id) for e in change.entries])
        )
    )
    return changes


def _short(stage_id: str) -> str:
    return stage_id.removeprefix("st-")


def send_mouse(
    view: StageListView,
    kind: QtCore.QEvent.Type,
    row: int,
    x: int = 120,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
) -> None:
    """Send a mouse event to a row, at half its height.

    Args:
        view (StageListView): The list.
        kind (QtCore.QEvent.Type): Press, move or release of the button.
        row (int): Zero-based row.
        x (int): Distance from the left edge of the list.
        button (Qt.MouseButton): The button.
    """
    at = QtCore.QPointF(x, (row + 0.5) * view.row_height())
    none = Qt.MouseButton.NoButton
    moves = kind == QtCore.QEvent.Type.MouseMove
    released = kind == QtCore.QEvent.Type.MouseButtonRelease
    event = QtGui.QMouseEvent(
        kind,
        at,
        view.viewport().mapToGlobal(at),
        none if moves else button,
        none if released else button,
        Qt.KeyboardModifier.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(view.viewport(), event)


def drag_to(view: StageListView, row: int, slot: int) -> None:
    """Press a row and hold it over another place.

    Args:
        view (StageListView): The list.
        row (int): Zero-based row.
        slot (int): Zero-based place.
    """
    send_mouse(view, QtCore.QEvent.Type.MouseButtonPress, row)
    send_mouse(view, QtCore.QEvent.Type.MouseMove, slot)


def displayed_text(view: StageListView, row: int) -> str:
    index = view.model().index(row, 0)
    option = QtWidgets.QStyleOptionViewItem()
    option.rect = view.visualRect(index)
    view.itemDelegateForColumn(0).initStyleOption(option, index)
    return option.text


def test_each_row_shows_its_number_before_the_name_in_one_cell(stage_list):
    assert not stage_list.verticalHeader().isVisible()
    assert (
        displayed_text(stage_list, 0)
        == "\u20071\u2007\u2007\u2007\u2007Fix Orientation"
    )
    assert displayed_text(stage_list, 5) == "\u20076\u2007\u2007\u2007\u2007Output"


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
    view.set_stages(StageList.of(Project(), StageSequence()).rows)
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


@pytest.mark.parametrize("scheme", theme.SCHEMES)
def test_a_stage_that_cannot_run_is_written_in_the_disabled_ink(qapp, qtbot, scheme):
    theme.apply_theme(qapp, scheme)
    tokens = DARK if scheme == "dark" else LIGHT
    view = StageListView()
    view.setObjectName("filterList")
    qtbot.addWidget(view)
    project = Project()
    project.stages.insert(1, StageListEntry(id="st-ocr"))
    view.set_stages(StageList.of(project, StageSequence()).rows)
    view.resize(320, view.height())
    view.show()
    qtbot.waitExposed(view)
    flush_events()
    image = view.viewport().grab().toImage()

    def colours(row: int) -> set[str]:
        top = view.rowViewportPosition(row)
        return {
            image.pixelColor(x, y).name()
            for x in range(4, view.columnWidth(0) - 4)
            for y in range(top + 4, top + view.rowHeight(row) - 4)
        }

    normal = QtGui.QColor(tokens.text).name()
    disabled = QtGui.QColor(tokens.text_disabled).name()
    inks = [colours(row) & {normal, disabled} for row in range(3)]
    assert inks == [{normal}, {disabled}, {disabled}]


def test_the_selected_row_has_arrows_for_a_number_and_moves_no_name(editable, qapp):
    fonts.apply_fonts(qapp)
    editable.setFont(qapp.font())
    editable.selectRow(3)
    flush_events()

    up, down = editable.up_button, editable.down_button
    row = editable.visualRect(editable.model().index(3, 0))
    assert displayed_text(editable, 3).split() == ["Select", "Content"]
    assert displayed_text(editable, 2).split() == ["3", "Deskew"]
    gutter = QtGui.QFontMetrics(editable.font()).horizontalAdvance("\u2007" * 6)
    assert gutter >= up.width() + down.width()
    for button in (up, down, editable.leave_out_button):
        assert button.isVisible()
        assert min(button.width(), button.height()) >= 24
        assert row.top() <= button.y() <= button.geometry().bottom() <= row.bottom()
    assert up.isEnabled()
    assert up.toolTip().splitlines()[0] == "Move up (Alt+Up)"
    assert not down.isEnabled()
    assert down.toolTip() == "Select Content has to stay above Output."
    assert (
        QtGui.QAccessible.queryAccessibleInterface(down).text(
            QtGui.QAccessible.Text.Description
        )
        == down.toolTip()
    )


def _inks(picture: QtGui.QPixmap, tokens: Tokens = LIGHT) -> set[str]:
    """Return the names of the theme colours in a picture."""
    image = picture.toImage()
    names = ("accent", "warning", "danger", "positive", "text_dim", "text")
    drawn = {
        image.pixelColor(x, y).name()
        for x in range(image.width())
        for y in range(image.height())
    }
    return {name for name in names if getattr(tokens, name) in drawn}


def _glyph(button: QtWidgets.QToolButton) -> QtGui.QPixmap:
    """Return the glyph of a button, large enough to have pixels of the pure colour."""
    return button.icon().pixmap(96, 96)


def test_the_buttons_of_a_row_have_the_colour_of_what_they_bring(editable, qapp):
    theme.apply_theme(qapp, "light")
    project = Project()
    set_editable(editable, project)
    editable.selectRow(3)
    flush_events()
    assert _inks(_glyph(editable.up_button)) == {"warning"}
    assert "comes out looser" in editable.up_button.toolTip()
    assert _inks(_glyph(editable.leave_out_button)) == {"danger"}
    assert _inks(_glyph(editable._launch_btn)) == {"accent"}
    theme.apply_theme(qapp, "dark")
    assert _inks(_glyph(editable.up_button), DARK) == {"warning"}
    theme.apply_theme(qapp, "light")

    first, split, turn, content, margins, output = project.stages
    project.stages = [first, split, content, turn, margins, output]
    set_editable(editable, project)
    editable.selectRow(3)
    flush_events()
    assert _inks(_glyph(editable.up_button)) == {"accent"}
    assert editable.up_button.toolTip() == "Move up (Alt+Up)"


def test_the_section_of_left_out_stages_is_faded_and_folds_with_its_heading(
    qapp, qtbot
):
    theme.apply_theme(qapp, "light")
    section = LeftOutStages()
    qtbot.addWidget(section)
    section.resize(320, 200)
    section.set_stages([pipeline.deskew.named])
    qtbot.waitExposed(section)

    (row,) = section.buttons
    assert _inks(row.grab()) == {"text_dim"}
    assert _inks(_glyph(row)) == {"positive"}
    qtbot.mouseClick(section.header(), Qt.MouseButton.LeftButton)
    assert not row.isVisible()

    section.set_stages([pipeline.deskew.named, pipeline.split_pages.named])
    assert not any(button.isVisible() for button in section.buttons)
    qtbot.mouseClick(section.header(), Qt.MouseButton.LeftButton)
    assert all(button.isVisible() for button in section.buttons)


def test_a_resize_does_not_work_out_again_what_the_arrows_bring(stage_list):
    project, stages, asked = Project(), StageSequence(), []

    def propose(entries):
        asked.append(entries)
        return propose_stage_list(project, stages, entries)

    rows = StageList.of(project, stages).rows
    stage_list.set_stages(rows, StageListEditing(project.stages, propose))
    stage_list.selectRow(3)
    assert len(asked) == 1

    stage_list.resize(400, stage_list.height())
    flush_events()

    assert len(asked) == 1


def test_only_the_selected_row_gives_up_width_for_its_buttons(editable):
    editable.selectRow(3)
    flush_events()

    names = [editable.visualRect(editable.model().index(r, 0)) for r in range(6)]
    middle = editable.leave_out_button.geometry().center().x()
    assert [row for row in range(6) if names[row].right() < middle] == [3]


@pytest.mark.parametrize(
    ("row", "slot", "colour", "says", "cursor"),
    [
        (3, 0, "danger", "Move Select Content below Split Pages.", "ForbiddenCursor"),
        (3, 2, "warning", "comes out looser", "ClosedHandCursor"),
        (2, 3, "warning", "comes out looser", "ClosedHandCursor"),
        (2, 4, "warning", "Margins runs after Deskew.", "ClosedHandCursor"),
    ],
    ids=["refused", "worse", "worse from above", "worse with a note"],
)
def test_a_dragged_row_says_what_a_drop_would_bring(
    editable, row, slot, colour, says, cursor
):
    drag_to(editable, row, slot)

    note = editable._drag_note
    assert says in note.label.text()
    assert note._tone == QtGui.QColor(getattr(LIGHT, colour))
    assert editable.viewport().cursor().shape() == Qt.CursorShape[cursor]
    image = editable.viewport().grab().toImage()
    box = [image.pixelColor(120, y * editable.row_height() + 1) for y in range(6)]
    assert [y for y in range(6) if box[y] == QtGui.QColor(getattr(LIGHT, colour))] == [
        slot
    ]


def test_a_stage_that_only_runs_later_than_listed_is_dragged_with_the_normal_mark(
    editable,
):
    project = Project()
    first, split, turn, content, margins, output = project.stages
    project.stages = [first, split, content, turn, margins, output]
    set_editable(editable, project)

    drag_to(editable, 4, 3)

    note = editable._drag_note
    assert note.label.text() == "Margins runs after Deskew."
    assert note._tone == QtGui.QColor(LIGHT.accent)


def test_a_drop_asks_for_the_order_shown_and_escape_or_the_old_place_for_nothing(
    editable, asked, qtbot
):
    drag_to(editable, 3, 2)
    qtbot.keyClick(editable, Qt.Key.Key_Escape)
    send_mouse(editable, QtCore.QEvent.Type.MouseButtonRelease, 2)
    drag_to(editable, 3, 2)
    send_mouse(editable, QtCore.QEvent.Type.MouseMove, 3)
    send_mouse(editable, QtCore.QEvent.Type.MouseButtonRelease, 3)
    assert asked == []
    assert editable._drag_picture is None

    drag_to(editable, 3, 2)
    send_mouse(editable, QtCore.QEvent.Type.MouseButtonRelease, 2)

    ((kind, stage, order),) = asked
    assert (kind, stage) == (ChangeKind.MOVE, "Select Content")
    assert order[2:4] == ["select-content", "deskew"]


@pytest.mark.parametrize(
    ("row", "x"), [(4, -30), (4, 900), (-3, 120), (40, 120)], ids=str
)
def test_a_row_let_go_outside_with_no_move_there_stays_where_it_was(
    editable, asked, row, x
):
    drag_to(editable, 3, 4)

    send_mouse(editable, QtCore.QEvent.Type.MouseButtonRelease, row, x)

    assert asked == []


@pytest.mark.parametrize(
    ("row", "x"), [(4, -30), (4, 900), (-3, 120), (40, 120)], ids=str
)
def test_a_row_released_outside_the_list_stays_where_it_was(editable, asked, row, x):
    drag_to(editable, 3, 4)
    send_mouse(editable, QtCore.QEvent.Type.MouseMove, row, x)
    assert editable._drag_picture._slot == 3
    assert not editable._drag_note.isVisible()

    send_mouse(editable, QtCore.QEvent.Type.MouseButtonRelease, row, x)

    assert asked == []


def test_another_button_neither_drops_a_dragged_row_nor_ends_the_drag(editable, asked):
    drag_to(editable, 3, 2)

    for kind in ("MouseButtonPress", "MouseButtonRelease"):
        middle = Qt.MouseButton.MiddleButton
        send_mouse(editable, QtCore.QEvent.Type[kind], 2, button=middle)
    assert asked == []
    assert editable._drag_picture is not None

    send_mouse(editable, QtCore.QEvent.Type.MouseButtonRelease, 2)
    assert [kind for kind, *_ in asked] == [ChangeKind.MOVE]


def test_after_escape_the_held_button_selects_nothing_until_it_is_pressed_again(
    editable, qtbot
):
    drag_to(editable, 3, 2)
    qtbot.keyClick(editable, Qt.Key.Key_Escape)

    send_mouse(editable, QtCore.QEvent.Type.MouseMove, 1)
    assert editable._selected_row() == 3
    send_mouse(editable, QtCore.QEvent.Type.MouseButtonRelease, 1)
    drag_to(editable, 1, 2)
    assert editable._selected_row() == 1
    assert editable._drag_picture._slot == 2


def test_a_name_too_long_for_its_row_is_shortened_and_told_in_the_tooltip(
    editable, monkeypatch
):
    shown = []
    monkeypatch.setattr(
        QtWidgets.QToolTip, "showText", lambda _at, text, _view: shown.append(text)
    )
    stage = StageListEntry(id="st-" + "recognition of " * 9 + "words", version=1)
    set_editable(editable, Project(stages=[stage, *Project().stages]))

    for row in range(2):
        at = editable.visualRect(editable.model().index(row, 0)).center()
        help_event = QtGui.QHelpEvent(
            QtCore.QEvent.Type.ToolTip, at, editable.viewport().mapToGlobal(at)
        )
        QtWidgets.QApplication.sendEvent(editable.viewport(), help_event)

    assert displayed_text(editable, 0).endswith("\u2026")
    ((name, reason),) = [text.splitlines() for text in shown]
    assert name.endswith("recognition of words")
    assert reason.startswith("This version cannot run this stage.")


def test_the_keys_and_the_menu_do_what_the_buttons_do(editable, asked, qtbot):
    refused = []
    editable.refused.connect(refused.extend)
    editable.selectRow(3)

    qtbot.keyClick(editable, Qt.Key.Key_Up, Qt.KeyboardModifier.AltModifier)
    qtbot.keyClick(editable, Qt.Key.Key_Delete)
    qtbot.keyClick(editable, Qt.Key.Key_Down, Qt.KeyboardModifier.AltModifier)
    middle = editable.visualRect(editable.model().index(3, 0)).center()
    reason = QtGui.QContextMenuEvent.Reason.Keyboard
    editable.contextMenuEvent(
        QtGui.QContextMenuEvent(reason, middle, editable.mapToGlobal(middle))
    )
    (menu,) = editable.findChildren(QtWidgets.QMenu)
    up, down, leave_out = menu.actions()
    up.trigger()
    leave_out.trigger()
    menu.close()
    editable.up_button.click()
    editable.leave_out_button.click()

    assert asked[:2] == asked[2:4] == asked[4:]
    assert [kind for kind, *_ in asked[:2]] == [ChangeKind.MOVE, ChangeKind.LEAVE_OUT]
    assert "select-content" not in asked[1][2]
    assert not down.isEnabled()
    assert len(refused) == 1


def test_a_list_that_cannot_be_changed_now_has_numbers_and_takes_no_drag(
    editable, asked, qtbot
):
    editable.selectRow(3)
    editable.set_batch_processing_in_progress(True)

    drag_to(editable, 3, 2)
    send_mouse(editable, QtCore.QEvent.Type.MouseButtonRelease, 2)
    qtbot.keyClick(editable, Qt.Key.Key_Delete)

    assert asked == []
    assert displayed_text(editable, 3).split() == ["4", "Select", "Content"]
    assert not editable.up_button.isVisible()
    assert not editable.leave_out_button.isVisible()
