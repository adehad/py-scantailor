"""The list of a project's stages, where the user picks one and puts them in order.

Each name carries its stage number in the same cell, so the number shares the font,
colour and selection of the name. The selected row has arrows in place of its number.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

from PySide6.QtCore import (
    QAbstractTableModel,
    QEvent,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    QRect,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QContextMenuEvent,
    QFont,
    QFontMetrics,
    QHelpEvent,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHeaderView,
    QMenu,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QToolButton,
    QToolTip,
    QWidget,
)

from scantailor.app.ui.icons import icon
from scantailor.app.ui.stage_list_change import ChangeKind, StageListChange
from scantailor.app.ui.stage_texts import (
    findings_text,
    tint_of,
    tone_of,
    translated_stage_name,
    why_it_cannot_run,
)
from scantailor.app.ui.theme.fonts import tabular
from scantailor.app.ui.theme.stylesheet import RADIUS_CONTROL, SPACE_S, SPACE_XS
from scantailor.app.ui.widgets.message_card import MessageCard
from scantailor.core.project import StageListEntry
from scantailor.core.stage_findings import Finding
from scantailor.core.stage_list import ListedStage, move_stage
from scantailor.core.stages import Plan

_ROW_LEADING = 20
"""Vertical space around the stage name, which gives 36 px rows at 13 px Inter."""

_BEFORE_NUMBER = "\u2007"
_AFTER_NUMBER = "\u2007\u2007\u2007\u2007"
"""Gaps around the stage numbers, which leave room for the arrows.

A figure space is as wide as a digit, so the names line up behind the numbers.
"""

NAME_INDENT = f"{_BEFORE_NUMBER}\u2007{_AFTER_NUMBER}"
"""What is as wide as the number of a stage with its gaps."""

_ARROW_WIDTH = 24
_LEAVE_OUT_WIDTH = 24
_BUTTON_MARGIN = 2
_BOX_FILL_ALPHA = 28
_ELLIPSIS = "\u2026"


def stage_row_height(font: QFont) -> int:
    """Return the height of a stage row, which grows with the font.

    Args:
        font (QFont): Font of the stage name.

    Returns:
        int: Height in logical pixels.
    """
    return QFontMetrics(font).height() + _ROW_LEADING


@dataclass(frozen=True)
class StageListEditing:
    """What the view needs to let the user change the list."""

    entries: Sequence[StageListEntry]
    """The project's list, one entry per row."""
    propose: Callable[[Sequence[StageListEntry]], Plan]
    """Tells what a change to another list would bring."""


class StageListModel(QAbstractTableModel):
    """Model for the stage list table."""

    def __init__(
        self, stages: Sequence[ListedStage] = (), parent: QWidget | None = None
    ) -> None:
        """Initialize the model.

        Args:
            stages (Sequence[ListedStage]): The stages, first to last. One that
                cannot run has a greyed row.
            parent (QWidget | None): Parent object.
        """
        super().__init__(parent)
        self.stages = tuple(stages)

    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()
    ) -> int:
        """Get row count.

        Args:
            parent: Parent index (unused for table).

        Returns:
            Number of stages.
        """
        return 0 if parent.isValid() else len(self.stages)

    def columnCount(
        self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()
    ) -> int:
        """Get column count.

        Args:
            parent: Parent index (unused for table).

        Returns:
            Always 2 (name column + button column).
        """
        if parent.isValid():
            return 0
        return 2

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ):
        """Get data for a cell.

        Args:
            index: Cell index.
            role: Data role.

        Returns:
            Data for the requested role.
        """
        if not index.isValid():
            return None

        listed = self.stages[index.row()]
        col = index.column()

        if role == Qt.ItemDataRole.DisplayRole and col == 0:
            return translated_stage_name(listed.named)

        elif role == Qt.ItemDataRole.ToolTipRole:
            return why_it_cannot_run(listed)

        elif role == Qt.ItemDataRole.AccessibleDescriptionRole:
            return why_it_cannot_run(listed)

        elif role == Qt.ItemDataRole.AccessibleTextRole and col == 0:
            return f"{index.row() + 1} {translated_stage_name(listed.named)}"

        elif role == Qt.ItemDataRole.TextAlignmentRole:
            if col == 0:
                return Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            else:
                return Qt.AlignmentFlag.AlignCenter

        return None


class StageListDelegate(QStyledItemDelegate):
    """Delegate for stage list items."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the delegate.

        Args:
            parent: Parent widget.
        """
        super().__init__(parent)
        self.row_without_number: int | None = None
        """The row that shows arrows instead."""
        self.place_shown: int | None = None
        """A place to number the painted row by, in place of its own."""

    def initStyleOption(
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        """Prefix the stage name with its number, and shorten it to the cell.

        Args:
            option: Style options to fill.
            index: Model index.
        """
        super().initStyleOption(option, index)
        if index.column() == 0 and option.text:
            # QStyleOptionViewItem fields are typed as `...` in the PySide6 stubs
            # (PYSIDE-3034).
            row = index.row() if self.place_shown is None else self.place_shown
            number = "\u2007" if row == self.row_without_number else row + 1
            text = f"{_BEFORE_NUMBER}{number}{_AFTER_NUMBER}{option.text}"
            # pyrefly: ignore[bad-argument-type]
            font = tabular(option.font)
            # pyrefly: ignore[bad-assignment]
            option.font, option.text = font, _shortened(text, font, option)

    def helpEvent(
        self,
        event: QHelpEvent,
        view: QAbstractItemView,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> bool:
        """Show the full name of a stage whose name is shortened in the tooltip.

        Args:
            event (QHelpEvent): The request.
            view (QAbstractItemView): The list.
            option (QStyleOptionViewItem): Style options of the item.
            index (QModelIndex | QPersistentModelIndex): Model index.
        """
        shown = QStyleOptionViewItem(option)
        self.initStyleOption(shown, index)
        # pyrefly: ignore[missing-attribute]
        is_short = shown.text.endswith(_ELLIPSIS)
        if event.type() != QEvent.Type.ToolTip or not is_short:
            return super().helpEvent(event, view, option, index)
        reason = index.data(Qt.ItemDataRole.ToolTipRole)
        lines = [index.data(), *([reason] if reason else [])]
        QToolTip.showText(event.globalPos(), "\n".join(lines), view)
        return True

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        """Paint the item without focus indicator, greyed when it cannot run.

        Args:
            painter: The painter.
            option: Style options.
            index: Model index.
        """
        # Remove focus state to prevent focus rectangle
        opt = QStyleOptionViewItem(option)
        # QStyleOption.state is typed as `...` in the PySide6 stubs (PYSIDE-3034)
        # pyrefly: ignore[bad-assignment, unsupported-operation]
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        if index.data(Qt.ItemDataRole.ToolTipRole) is not None:
            # pyrefly: ignore[bad-assignment, unsupported-operation]
            opt.state &= ~QStyle.StateFlag.State_Enabled
        super().paint(painter, opt, index)


def _shortened(text: str, font: QFont, option: QStyleOptionViewItem) -> str:
    """Return the text of an item, cut with an ellipsis where its cell ends."""
    widget = cast(QWidget | None, option.widget)
    style = widget.style() if widget else QApplication.style()
    room = style.subElementRect(
        QStyle.SubElement.SE_ItemViewItemText, option, widget
    ).width()
    margin = style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, option, widget)
    return QFontMetrics(font).elidedText(
        text, Qt.TextElideMode.ElideRight, room - 2 * (margin + 1)
    )


@dataclass
class _Drag:
    """A row on its way to another place."""

    row: int
    start: QPoint
    slot: int | None = None
    """The place the row would take; None until the pointer has moved far enough."""


class _DragPicture(QWidget):
    """The rows in the order a drop would give, with a box around the moved one."""

    def __init__(self, view: StageListView, row: int) -> None:
        """Cover the list.

        Args:
            view (StageListView): The list.
            row (int): The dragged row.
        """
        super().__init__(view.viewport())
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._view = view
        self._row = row
        self._slot = row
        self._findings: Sequence[Finding] = ()
        self.resize(view.viewport().size())
        self.show()

    def show_at(self, slot: int, findings: Sequence[Finding]) -> None:
        """Put the row in a place.

        Args:
            slot (int): Zero-based place.
            findings (Sequence[Finding]): What a drop there would bring.
        """
        self._slot, self._findings = slot, findings
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw the rows, each with the number of its place.

        Args:
            event (QPaintEvent): The paint event.
        """
        view = self._view
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), self.palette().base())
        order = [row for row in range(view.model().rowCount()) if row != self._row]
        order.insert(self._slot, self._row)
        height = view.row_height()
        option = QStyleOptionViewItem()
        view.initViewItemOption(option)
        # pyrefly: ignore[bad-assignment]
        option.viewItemPosition = QStyleOptionViewItem.ViewItemPosition.Beginning
        for place, row in enumerate(order):
            # pyrefly: ignore[bad-assignment]
            option.rect = QRect(0, place * height, self.width(), height)
            view.names.place_shown = place
            view.names.paint(painter, option, view.model().index(row, 0))
        view.names.place_shown = None
        tone = tone_of(*self._findings)
        painter.setPen(QPen(tone, 2))
        tone.setAlpha(_BOX_FILL_ALPHA)
        painter.setBrush(tone)
        box = QRect(1, self._slot * height + 1, self.width() - 2, height - 2)
        painter.drawRoundedRect(box, RADIUS_CONTROL, RADIUS_CONTROL)


class StageListView(QTableView):
    """The stages of a project, with the play button on the selected row.

    While :meth:`set_stages` gives it the means, the user can also put the stages in
    another order and leave one out. The view asks for such a change and shows it once
    the stages are set again.
    """

    launch_batch_processing = Signal()
    """Emitted when batch processing is requested."""
    change_requested = Signal(object)
    """The user wants another list. Carries a :class:`StageListChange`."""
    refused = Signal(object)
    """The user tried what the list does not allow. Carries a tuple of
    :class:`~scantailor.core.stage_findings.Finding`."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the stage list view.

        Args:
            parent: Parent widget.
        """
        super().__init__(parent)

        self._model: StageListModel | None = None
        self._editing: StageListEditing | None = None
        self._drag: _Drag | None = None
        self._ignores_moves = False
        self._drag_picture: _DragPicture | None = None
        self._drag_note: MessageCard | None = None
        self._batch_processing_possible = False
        self._batch_processing_in_progress = False

        # Configure view
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QTableView.SelectionMode.SingleSelection)

        # Set up delegates to remove focus indicators
        self.names = StageListDelegate(self)
        self.setItemDelegateForColumn(0, self.names)
        self.setItemDelegateForColumn(1, StageListDelegate(self))

        # Configure headers
        h_header = self.horizontalHeader()
        h_header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        h_header.hide()

        v_header = self.verticalHeader()
        v_header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        v_header.setSectionsMovable(False)
        v_header.hide()

        self.up_button = self._row_button()
        self.up_button.clicked.connect(lambda: self._move_selected(up=True))
        self.down_button = self._row_button()
        self.down_button.clicked.connect(lambda: self._move_selected(up=False))
        self.leave_out_button = self._row_button()
        self.leave_out_button.setIcon(icon("minus", tint="danger"))
        self.leave_out_button.clicked.connect(self._leave_out_selected)
        self._launch_btn = QToolButton(self.viewport())
        self._launch_btn.setIcon(icon("play", tint="accent"))
        self._launch_btn.hide()
        self._launch_btn.clicked.connect(self.launch_batch_processing.emit)

        # Set size policy
        size_policy = QSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum
        )
        size_policy.setVerticalStretch(1)
        self.setSizePolicy(size_policy)
        self._apply_row_height()

    def _row_button(self) -> QToolButton:
        button = QToolButton(self.viewport())
        button.setProperty("rowButton", True)
        # A click leaves the focus in the list, where the keys work.
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.hide()
        return button

    def row_height(self) -> int:
        """Return the height of one stage row, as :func:`stage_row_height` has it.

        Returns:
            int: Height in logical pixels.
        """
        return stage_row_height(self.font())

    def _apply_row_height(self) -> None:
        row = self.row_height()
        self.verticalHeader().setDefaultSectionSize(row)
        self._launch_btn.setFixedSize(row - SPACE_S, row - SPACE_S)
        self.leave_out_button.setFixedSize(_LEAVE_OUT_WIDTH, row - SPACE_S)
        for arrow in (self.up_button, self.down_button):
            arrow.setFixedSize(_ARROW_WIDTH, row - SPACE_S)
        if self._model is not None:
            # The glyphs have space around them, which a long name may use.
            buttons = self._launch_btn.width() + _LEAVE_OUT_WIDTH
            self.horizontalHeader().resizeSection(1, buttons - SPACE_XS)
            height = self.verticalHeader().length()
            height += self.height() - self.viewport().height()
            self.setFixedHeight(height)
        self._update_row_buttons()

    def changeEvent(self, event: QEvent) -> None:
        """Resize the rows when the font changes.

        Args:
            event: The change event.
        """
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._apply_row_height()

    def set_stages(
        self, stages: Sequence[ListedStage], editing: StageListEditing | None = None
    ) -> None:
        """Set the stages to display.

        Args:
            stages (Sequence[ListedStage]): The stages, first to last.
            editing (StageListEditing | None): What it takes to change the list; None
                shows it only.
        """
        self._end_drag()
        # Delete old model if exists
        if self._model:
            self._model.deleteLater()

        # Create and set new model
        self._editing = editing
        self._model = StageListModel(stages, self)
        self.setModel(self._model)

        # Configure column widths
        h_header = self.horizontalHeader()
        h_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        h_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)

        self._apply_row_height()
        self.updateGeometry()

    def set_batch_processing_possible(self, possible: bool) -> None:
        """Set whether batch processing is possible.

        Args:
            possible: True if batch processing can be launched.
        """
        if self._batch_processing_possible == possible:
            return

        self._batch_processing_possible = possible
        self._update_row_buttons()

    def set_batch_processing_in_progress(self, in_progress: bool) -> None:
        """Set whether batch processing is in progress.

        Args:
            in_progress: True if batch processing is running.
        """
        if self._batch_processing_in_progress == in_progress:
            return

        self._batch_processing_in_progress = in_progress
        self._end_drag()
        self._describe_row_buttons()
        self._update_row_buttons()

    def selectionChanged(self, selected, deselected) -> None:
        """Handle selection changes.

        Args:
            selected: Newly selected items.
            deselected: Newly deselected items.
        """
        super().selectionChanged(selected, deselected)
        self._describe_row_buttons()
        self._update_row_buttons()

    def _selected_row(self) -> int | None:
        selection = self.selectionModel()
        if not selection or not selection.hasSelection():
            return None
        return selection.currentIndex().row()

    def _editing_now(self) -> StageListEditing | None:
        return None if self._batch_processing_in_progress else self._editing

    def _update_row_buttons(self) -> None:
        """Put the buttons on the selected row and show those that apply."""
        row, model, editing = self._selected_row(), self._model, self._editing_now()
        self.clearSpans()
        for other in range(len(model.stages) if model else 0):
            if other != row:
                self.setSpan(other, 0, 1, 2)
        shown = row is not None and model is not None and self._drag_picture is None
        editable = shown and editing is not None
        for button in (self.up_button, self.down_button, self.leave_out_button):
            button.setVisible(editable)
        self.names.row_without_number = row if editable else None
        self.viewport().update()
        if not shown:
            self._launch_btn.hide()
            return
        assert row is not None and model is not None
        self._launch_btn.setToolTip(self.tr("Launch batch processing"))
        self._launch_btn.setVisible(
            self._batch_processing_possible
            and not self._batch_processing_in_progress
            and model.stages[row].runs
        )
        name_cell, button_cell = (
            self.visualRect(model.index(row, column)) for column in range(2)
        )
        launch_at = button_cell.width() - _BUTTON_MARGIN - self._launch_btn.width()
        self._put(self._launch_btn, button_cell, launch_at)
        self._put(self.leave_out_button, button_cell, launch_at - _LEAVE_OUT_WIDTH)
        self._put(self.up_button, name_cell, SPACE_XS)
        self._put(self.down_button, name_cell, SPACE_XS + _ARROW_WIDTH)

    def _describe_row_buttons(self) -> None:
        """Say in the buttons of the selected row what each would bring."""
        row, model, editing = self._selected_row(), self._model, self._editing_now()
        if row is None or model is None or editing is None:
            return
        for button, up in ((self.up_button, True), (self.down_button, False)):
            moved = move_stage(editing.entries, row, up=up)
            stuck = isinstance(moved, Finding)
            name = self.tr("Move up") if up else self.tr("Move down")
            keys = _MOVE_UP if up else _MOVE_DOWN
            found = (moved,) if stuck else _worth_saying(editing.propose(moved))
            says = [findings_text(*found)] if found else []
            tip = "\n".join(says if stuck else [_with_keys(name, keys), *says])
            button.setIcon(
                icon("chevron-up" if up else "chevron-down", tint=tint_of(*found))
            )
            button.setEnabled(not stuck)
            button.setToolTip(tip)
            button.setAccessibleName(name)
            button.setAccessibleDescription(tip)
        name = self.tr("Leave out {stage}").format(
            stage=translated_stage_name(model.stages[row].named)
        )
        self.leave_out_button.setToolTip(_with_keys(name, _LEAVE_OUT))
        self.leave_out_button.setAccessibleName(name)

    def _put(self, button: QToolButton, cell: QRect, x: int) -> None:
        """Put a button at a distance from the side of a cell where reading starts."""
        y = cell.center().y() + 1 - button.height() // 2
        at = QRect(QPoint(cell.left() + x, y), button.size())
        button.move(QStyle.visualRect(self.layoutDirection(), cell, at).topLeft())

    def _move_selected(self, *, up: bool) -> None:
        row, editing = self._selected_row(), self._editing_now()
        if row is None or editing is None:
            return
        moved = move_stage(editing.entries, row, up=up)
        if isinstance(moved, Finding):
            self.refused.emit((moved,))
        else:
            self._request(ChangeKind.MOVE, row, moved)

    def _leave_out_selected(self) -> None:
        row, editing = self._selected_row(), self._editing_now()
        if row is not None and editing is not None:
            rest = [e for number, e in enumerate(editing.entries) if number != row]
            self._request(ChangeKind.LEAVE_OUT, row, rest)

    def _request(
        self, kind: ChangeKind, row: int, entries: Sequence[StageListEntry]
    ) -> None:
        assert self._model is not None
        stage = self._model.stages[row].named
        self.change_requested.emit(StageListChange(kind, stage, entries))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Move or leave out the selected stage, or give up a drag.

        Args:
            event (QKeyEvent): The key press.
        """
        if self._drag is not None and event.key() == Qt.Key.Key_Escape:
            self._end_drag()
            return
        pressed = QKeySequence(event.keyCombination())
        if pressed == _MOVE_UP:
            self._move_selected(up=True)
        elif pressed == _MOVE_DOWN:
            self._move_selected(up=False)
        elif pressed == _LEAVE_OUT:
            self._leave_out_selected()
        else:
            super().keyPressEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        """Offer what can be done with the selected stage.

        Args:
            event (QContextMenuEvent): The request, from the mouse or the keyboard.
        """
        row = self._selected_row()
        if row is None or self._editing_now() is None:
            return
        menu = QMenu(self)
        for button, keys, act in (
            (self.up_button, _MOVE_UP, lambda: self._move_selected(up=True)),
            (self.down_button, _MOVE_DOWN, lambda: self._move_selected(up=False)),
            (self.leave_out_button, _LEAVE_OUT, self._leave_out_selected),
        ):
            action = menu.addAction(button.icon(), button.accessibleName(), act)
            action.setShortcut(keys)
            action.setShortcutVisibleInContextMenu(True)
            action.setEnabled(button.isEnabled())
        by_mouse = event.reason() == QContextMenuEvent.Reason.Mouse
        at = event.pos() if by_mouse else self.visualRect(self.currentIndex()).center()
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(self.viewport().mapToGlobal(at))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Select the row, which can then be dragged with the left button.

        Args:
            event (QMouseEvent): The press. Another button does nothing in a drag.
        """
        if self._drag is not None and event.button() != Qt.MouseButton.LeftButton:
            return
        self._ignores_moves = False
        super().mousePressEvent(event)
        row = self.rowAt(event.position().toPoint().y())
        left = event.button() == Qt.MouseButton.LeftButton
        if left and row >= 0 and self._editing_now() is not None:
            self._drag = _Drag(row, event.position().toPoint())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Take the pressed row along, or put it back while outside the list.

        Args:
            event (QMouseEvent): The move.
        """
        if self._ignores_moves:
            return
        drag = self._drag
        if drag is None:
            super().mouseMoveEvent(event)
            return
        at = event.position().toPoint()
        moved = (at - drag.start).manhattanLength()
        if drag.slot is None and moved < QApplication.startDragDistance():
            return
        inside = self.viewport().rect().contains(at)
        last = self.model().rowCount() - 1
        slot = min(at.y() // self.row_height(), last) if inside else drag.row
        if slot != drag.slot:
            drag.slot = slot
            self._show_drag(drag.row, slot)

    def _show_drag(self, row: int, slot: int) -> None:
        editing = self._editing
        assert editing is not None
        plan = editing.propose(_reordered(editing.entries, row, slot))
        findings = _worth_saying(plan)
        if self._drag_picture is None:
            self._drag_picture = _DragPicture(self, row)
            self._drag_note = MessageCard(self.window())
            self._update_row_buttons()
        self._drag_picture.show_at(slot, findings)
        self.viewport().setCursor(
            Qt.CursorShape.ForbiddenCursor
            if plan.refusals
            else Qt.CursorShape.ClosedHandCursor
        )
        note = self._drag_note
        assert note is not None
        if not findings:
            note.hide()
            return
        note.show_text(findings_text(*findings), tone_of(*findings))
        window = self.window()
        corner = self.mapTo(window, QPoint(self.width() + SPACE_S, 0))
        if corner.x() + note.width() > window.width():
            corner.setX(self.mapTo(window, QPoint(0, 0)).x() - note.width() - SPACE_S)
        middle = self.viewport().mapTo(window, QPoint(0, slot * self.row_height())).y()
        corner.setY(middle + (self.row_height() - note.height()) // 2)
        note.move(corner)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Drop the dragged row where it is shown, unless that is outside the list.

        Args:
            event (QMouseEvent): The release. Only the left button ends a drag.
        """
        if self._drag is not None and event.button() != Qt.MouseButton.LeftButton:
            return
        drag, editing = self._drag, self._editing
        self._end_drag()
        self._ignores_moves = False
        super().mouseReleaseEvent(event)
        if drag is None or editing is None or drag.slot is None:
            return
        inside = self.viewport().rect().contains(event.position().toPoint())
        if drag.slot == drag.row or not inside:
            return
        entries = _reordered(editing.entries, drag.row, drag.slot)
        self._request(ChangeKind.MOVE, drag.row, entries)

    def _end_drag(self) -> None:
        """Show the list as it is; the button may still be held down."""
        # The base class would select the rows a held button passes.
        self._ignores_moves |= self._drag is not None
        self._drag = None
        for widget in (self._drag_picture, self._drag_note):
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._drag_picture = self._drag_note = None
        self.viewport().unsetCursor()
        self._update_row_buttons()

    def focusOutEvent(self, event) -> None:
        """Give up a drag when another window takes over.

        Args:
            event (QFocusEvent): The focus change.
        """
        super().focusOutEvent(event)
        self._end_drag()

    def resizeEvent(self, event) -> None:
        """Handle resize event.

        Args:
            event: Resize event.
        """
        super().resizeEvent(event)
        self._update_row_buttons()

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        """Handle scrolling.

        Args:
            dx: Horizontal scroll delta.
            dy: Vertical scroll delta.
        """
        super().scrollContentsBy(dx, dy)
        self._update_row_buttons()


_MOVE_UP = QKeySequence("Alt+Up")
_MOVE_DOWN = QKeySequence("Alt+Down")
_LEAVE_OUT = QKeySequence("Del")


def _worth_saying(plan: Plan) -> Sequence[Finding]:
    """Return the first refusal of a change, or else all there is to say about it."""
    return plan.refusals[:1] or plan.findings


def _with_keys(text: str, keys: QKeySequence) -> str:
    return f"{text} ({keys.toString(QKeySequence.SequenceFormat.NativeText)})"


def _reordered(
    entries: Sequence[StageListEntry], row: int, slot: int
) -> list[StageListEntry]:
    moved = list(entries)
    moved.insert(slot, moved.pop(row))
    return moved
