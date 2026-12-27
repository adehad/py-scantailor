"""Custom table view for displaying filter stages in the main window.

This view displays the 6 filter stages as a table with stage names and
a batch processing launch button. Each name carries its stage number in the
same cell, so the number shares the font, colour and selection of the name.
The project's plugins, which run after the last stage, follow under a heading that
has a button to add one. The user can put them in another order.
"""

from collections.abc import Sequence
from typing import NamedTuple, cast

from PySide6.QtCore import (
    QAbstractTableModel,
    QCoreApplication,
    QEvent,
    QMimeData,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    QRect,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QDrag,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QHoverEvent,
    QIcon,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QPalette,
)
from PySide6.QtWidgets import (
    QHeaderView,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from scantailor.app.ui.icons import icon, mode_color
from scantailor.app.ui.theme.fonts import tabular
from scantailor.app.ui.theme.stylesheet import SELECTED_BAR, SPACE_S, SPACE_XL, SPACE_XS
from scantailor.core.stage_sequence import StageSequence

# Vertical space around the stage name: 36 px rows at 13 px Inter.
_ROW_LEADING = 20
# Figure space: as wide as a digit, so the names line up behind the numbers.
_NUMBER_GAP = "\u2007\u2007"
_STAGES = 6
_HEADING_ROW = _STAGES
FIRST_STEP_ROW = _STAGES + 1
_DETAIL_ROLE = Qt.ItemDataRole.UserRole
_PROBLEM_ROLE = Qt.ItemDataRole.UserRole + 1
_SMALL = 0.85
_LINE_ALPHA = 50
_DETAIL_ALPHA = 180
# Space above the name and below the detail of a plugin.
_STEP_PADDING = 7
_DROP_LINE = 2


class StepRow(NamedTuple):
    """What the row of a plugin says.

    Attributes:
        name: The plugin's name.
        detail: What it does, or in a few words why it does not work.
        problem: Why it does not work, or empty.
    """

    name: str
    detail: str
    problem: str = ""


class StageListModel(QAbstractTableModel):
    """Model for the stage list table."""

    def __init__(
        self, stages: StageSequence | None = None, parent: QWidget | None = None
    ) -> None:
        """Initialize the model.

        Args:
            stages: The stage sequence.
            parent: Parent object.
        """
        super().__init__(parent)
        self._stages = stages
        self._steps: list[StepRow] | None = None

    def set_steps(self, steps: Sequence[StepRow] | None) -> None:
        """Show the project's plugins below the stages.

        Args:
            steps (Sequence[StepRow] | None): One per plugin, or None to hide their
                heading too.
        """
        before = self.rowCount()
        after = _STAGES if steps is None else FIRST_STEP_ROW + len(steps)
        new = None if steps is None else list(steps)
        if after > before:
            self.beginInsertRows(QModelIndex(), before, after - 1)
            self._steps = new
            self.endInsertRows()
        elif after < before:
            self.beginRemoveRows(QModelIndex(), after, before - 1)
            self._steps = new
            self.endRemoveRows()
        else:
            self._steps = new
        if new:
            self.dataChanged.emit(
                self.index(FIRST_STEP_ROW, 0), self.index(after - 1, 0)
            )

    def flags(self, index: QModelIndex | QPersistentModelIndex) -> Qt.ItemFlag:
        """Keep the heading from being selected, and let only plugins be dragged.

        Args:
            index: Cell index.

        Returns:
            The cell's flags.
        """
        if index.row() == _HEADING_ROW:
            return Qt.ItemFlag.NoItemFlags
        if index.row() >= FIRST_STEP_ROW:
            return super().flags(index) | Qt.ItemFlag.ItemIsDragEnabled
        return super().flags(index)

    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()
    ) -> int:
        """Get row count.

        Args:
            parent: Parent index (unused for table).

        Returns:
            Number of stages, plus the heading and the plugins while they are shown.
        """
        if parent.isValid():
            return 0
        return _STAGES if self._steps is None else FIRST_STEP_ROW + len(self._steps)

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
        if not index.isValid() or not self._stages:
            return None

        row = index.row()
        col = index.column()

        if role == Qt.ItemDataRole.DisplayRole and col == 0:
            # Get stage name
            stage_names = [
                QCoreApplication.translate(
                    "fix_orientation::Filter", "Fix Orientation"
                ),
                QCoreApplication.translate("page_split::Filter", "Split Pages"),
                QCoreApplication.translate("deskew::Filter", "Deskew"),
                QCoreApplication.translate("select_content::Filter", "Select Content"),
                QCoreApplication.translate("page_layout::Filter", "Margins"),
                QCoreApplication.translate("output::Filter", "Output"),
                self.tr("Plugins"),
                *(step.name for step in self._steps or ()),
            ]
            if 0 <= row < len(stage_names):
                return stage_names[row]

        elif self._steps and row >= FIRST_STEP_ROW and col == 0:
            step = self._steps[row - FIRST_STEP_ROW]
            if role == _DETAIL_ROLE:
                return step.detail
            if role == _PROBLEM_ROLE:
                return step.problem
            if role == Qt.ItemDataRole.ToolTipRole:
                return step.problem or None
            if role == Qt.ItemDataRole.AccessibleTextRole:
                if step.problem:
                    warning = self.tr("Warning: {problem}")
                    return f"{step.name}, {warning.format(problem=step.problem)}"
                return f"{step.name}, {step.detail}"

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

    def initStyleOption(
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        """Prefix the stage name with its number, in tabular figures.

        Args:
            option: Style options to fill.
            index: Model index.
        """
        super().initStyleOption(option, index)
        if index.column() == 0 and index.row() < _STAGES and option.text:
            # QStyleOptionViewItem fields are typed as `...` in the PySide6 stubs
            # (PYSIDE-3034).
            # pyrefly: ignore[bad-assignment]
            option.text = f"{index.row() + 1}{_NUMBER_GAP}{option.text}"
            # pyrefly: ignore[bad-assignment, bad-argument-type]
            option.font = tabular(option.font)
        elif index.row() == _HEADING_ROW:
            # pyrefly: ignore[bad-assignment]
            option.font = _small(cast(QFont, option.font))
        elif index.data(_DETAIL_ROLE):
            # `paint` draws the two lines of a plugin itself.
            # pyrefly: ignore[bad-assignment]
            option.text = ""

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        """Paint the item without focus indicator.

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
        hover = QStyle.StateFlag.State_MouseOver
        view = option.widget
        if (
            isinstance(view, StageListView)
            and index.row() == view.hovered_row
            and index.row() != _HEADING_ROW
            # pyrefly: ignore[unsupported-operation]
            and not opt.state & hover
        ):
            # Qt marks only the cell under the mouse, and none below a button.
            # pyrefly: ignore[bad-assignment, unsupported-operation]
            opt.state |= hover
            row = QStyle.PrimitiveElement.PE_PanelItemViewRow
            view.style().drawPrimitive(row, opt, painter, view)
        super().paint(painter, opt, index)
        # Typed as `...` in the stubs, like the fields above.
        rect, font, palette = (
            cast(QRect, option.rect),
            cast(QFont, option.font),
            cast(QPalette, option.palette),
        )
        ink = palette.color(QPalette.ColorRole.Text)
        if index.row() == _HEADING_ROW:
            ink.setAlpha(_LINE_ALPHA)
            painter.setPen(ink)
            painter.drawLine(rect.topLeft(), rect.topRight())
        detail = index.data(_DETAIL_ROLE)
        if detail:
            space = rect.adjusted(0, _STEP_PADDING, 0, -_STEP_PADDING)
            space.setLeft(self.name_left(option, index))
            painter.save()
            painter.setFont(font)
            painter.setPen(ink)
            _draw_line(painter, space, Qt.AlignmentFlag.AlignTop, index.data())
            painter.setFont(_small(font))
            if index.data(_PROBLEM_ROLE):
                size = painter.fontMetrics().height()
                sign = QRect(space.left(), space.bottom() + 1 - size, size, size)
                icon("triangle-alert", tint="warning").paint(painter, sign)
                space.setLeft(sign.right() + 1 + SPACE_XS)
                painter.setPen(mode_color(QIcon.Mode.Normal, "warning"))
            else:
                ink.setAlpha(_DETAIL_ALPHA)
                painter.setPen(ink)
            _draw_line(painter, space, Qt.AlignmentFlag.AlignBottom, detail)
            painter.restore()

    def name_left(
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> int:
        """Say where the names of the stages start, so those of plugins do too.

        Args:
            option: Style options of any row.
            index: Its model index.

        Returns:
            The distance from the left edge of the view, in pixels.
        """
        stage = QStyleOptionViewItem(option)
        self.initStyleOption(stage, index.model().index(0, 0))
        widget = cast(QWidget, option.widget)
        style = widget.style()
        text = style.subElementRect(
            QStyle.SubElement.SE_ItemViewItemText, stage, widget
        )
        margin = style.pixelMetric(
            QStyle.PixelMetric.PM_FocusFrameHMargin, stage, widget
        )
        number = QFontMetrics(cast(QFont, stage.font)).horizontalAdvance(
            f"1{_NUMBER_GAP}"
        )
        return text.left() + margin + 1 + number


def _draw_line(
    painter: QPainter, space: QRect, edge: Qt.AlignmentFlag, text: str
) -> None:
    shown = painter.fontMetrics().elidedText(
        text, Qt.TextElideMode.ElideRight, space.width()
    )
    painter.drawText(space, edge, shown)


def _small(font: QFont) -> QFont:
    small = QFont(font)
    if font.pixelSize() > 0:
        small.setPixelSize(round(font.pixelSize() * _SMALL))
    else:
        small.setPointSizeF(font.pointSizeF() * _SMALL)
    return small


class _MoveArrows(QWidget):
    """The two buttons at the start of a plugin's row that move it.

    Signals:
        move_requested: Args: the step (int), its new place (int).
    """

    move_requested = Signal(int, int)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._step = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._up = self._button("chevron-up", self.tr("Move up"), "Alt+Up", -1)
        self._up.setObjectName("moveStepUp")
        self._down = self._button("chevron-down", self.tr("Move down"), "Alt+Down", 1)
        self._down.setObjectName("moveStepDown")
        layout.addWidget(self._up)
        layout.addWidget(self._down)
        self.hide()

    def _button(self, glyph: str, text: str, keys: str, by: int) -> QToolButton:
        button = QToolButton(self)
        button.setIcon(icon(glyph))
        button.setAccessibleName(text)
        button.setToolTip(f"{text} ({keys})")
        # The keys above work in the list, so it keeps the focus.
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(
            lambda: self.move_requested.emit(self._step, self._step + by)
        )
        return button

    def show_at(self, step: int, count: int, place: QRect, movable: bool) -> None:
        """Cover the start of a row.

        Args:
            step (int): The step in that row.
            count (int): How many steps there are.
            place (QRect): Where to be, in the viewport.
            movable (bool): Whether steps can be moved now.
        """
        self._step = step
        self._up.setEnabled(movable and step > 0)
        self._down.setEnabled(movable and step < count - 1)
        self._up.setFixedHeight(place.height() // 2)
        self._down.setFixedHeight(place.height() - place.height() // 2)
        self.setGeometry(place)
        self.show()


class StageListView(QTableView):
    """Custom table view for displaying filter stages.

    This view shows the 6 processing stages and the project's plugins. It has a batch
    processing launch button, and one that adds a plugin.

    Signals:
        launch_batch_processing: Emitted when batch processing is requested.
        add_step_requested: Emitted when the user wants to add a plugin.
        move_step_requested: Emitted when the user moves a plugin. Args: its place
            among the plugins (int), its new place (int).
    """

    launch_batch_processing = Signal()
    add_step_requested = Signal()
    move_step_requested = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the stage list view.

        Args:
            parent: Parent widget.
        """
        super().__init__(parent)

        self._model: StageListModel | None = None
        self._steps: list[StepRow] | None = None
        self._launch_btn: QToolButton | None = None
        self._batch_processing_possible = False
        self._batch_processing_in_progress = False

        # Configure view
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QTableView.SelectionMode.SingleSelection)

        # Set up delegates to remove focus indicators
        self.setItemDelegateForColumn(0, StageListDelegate(self))
        self.setItemDelegateForColumn(1, StageListDelegate(self))

        # Configure headers
        h_header = self.horizontalHeader()
        h_header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        h_header.hide()

        v_header = self.verticalHeader()
        v_header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        v_header.setSectionsMovable(False)
        v_header.hide()

        # Create launch button (initially hidden)
        self._launch_btn = QToolButton(self.viewport())
        self._launch_btn.setIcon(icon("play"))
        self._launch_btn.setToolTip(self.tr("Launch batch processing"))
        self._launch_btn.hide()
        self._launch_btn.clicked.connect(self.launch_batch_processing.emit)

        self._add_btn = QToolButton(self.viewport())
        self._add_btn.setObjectName("addPluginStep")
        self._add_btn.setIcon(icon("plus"))
        self._add_btn.setToolTip(self.tr("Add a plugin step"))
        self._add_btn.setAccessibleName(self.tr("Add a plugin step"))
        self._add_btn.hide()
        self._add_btn.clicked.connect(self.add_step_requested.emit)

        self._steps_movable = True
        # The row under the mouse, or -1.
        self.hovered_row = -1
        self._dragged_step: int | None = None
        self._drop_place: int | None = None
        self._selected_arrows = _MoveArrows(self.viewport())
        self._hovered_arrows = _MoveArrows(self.viewport())
        for arrows in (self._selected_arrows, self._hovered_arrows):
            arrows.move_requested.connect(self._request_move)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setDragDropMode(QTableView.DragDropMode.InternalMove)
        # Qt marks a cell. `paintEvent` draws a line between two rows.
        self.setDropIndicatorShown(False)

        # Set size policy
        size_policy = QSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum
        )
        size_policy.setVerticalStretch(1)
        self.setSizePolicy(size_policy)
        self._apply_row_height()

    def row_height(self) -> int:
        """Return the height of one stage row, which grows with the font.

        Returns:
            int: Height in logical pixels.
        """
        return QFontMetrics(self.font()).height() + _ROW_LEADING

    def _apply_row_height(self) -> None:
        row = self.row_height()
        self.verticalHeader().setDefaultSectionSize(row)
        if self._launch_btn is not None:
            self._launch_btn.setFixedSize(row - SPACE_S, row - SPACE_S)
        self._add_btn.setFixedSize(row - SPACE_S, row - SPACE_S)
        if self._model is not None:
            lines = QFontMetrics(self.font()).height()
            lines += QFontMetrics(_small(self.font())).height()
            for step in range(FIRST_STEP_ROW, self._model.rowCount()):
                self.setRowHeight(step, lines + 2 * _STEP_PADDING)
            self.horizontalHeader().resizeSection(1, row)
            height = self.verticalHeader().length()
            height += self.height() - self.viewport().height()
            self.setFixedHeight(height)
        self._update_launch_button()

    def changeEvent(self, event: QEvent) -> None:
        """Resize the rows when the font changes.

        Args:
            event: The change event.
        """
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._apply_row_height()

    def set_stages(self, stages: StageSequence) -> None:
        """Set the stage sequence to display.

        Args:
            stages: The stage sequence.
        """
        # Delete old model if exists
        if self._model:
            self._model.deleteLater()

        # Create and set new model
        self._model = StageListModel(stages, self)
        self._model.set_steps(self._steps)
        self.setModel(self._model)

        # Configure column widths
        h_header = self.horizontalHeader()
        h_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        h_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)

        self._apply_row_height()
        self.updateGeometry()

    def set_steps(self, steps: Sequence[StepRow] | None) -> None:
        """Show the project's plugins below the stages.

        Args:
            steps (Sequence[StepRow] | None): One per plugin, or None to hide their
                heading too.
        """
        self._steps = None if steps is None else list(steps)
        if self._model is not None:
            self._model.set_steps(self._steps)
            self._apply_row_height()

    def set_steps_movable(self, movable: bool) -> None:
        """Allow or forbid moving plugins.

        Args:
            movable (bool): False while one of them runs.
        """
        self._steps_movable = movable
        self._update_arrows()

    def _request_move(self, step: int, place: int) -> None:
        count = len(self._steps or ())
        if self._steps_movable and place != step and 0 <= place < count:
            self.move_step_requested.emit(step, place)

    def _step_rect(self, step: int) -> QRect:
        assert self._model is not None
        cells = (self._model.index(FIRST_STEP_ROW + step, column) for column in (0, 1))
        name, button = (self.visualRect(cell) for cell in cells)
        return name.united(button)

    def _update_arrows(self) -> None:
        """Put arrows on the selected and on the hovered plugin."""
        count = len(self._steps or ())
        selected = self.currentIndex().row()
        hovered = self.hovered_row if self.hovered_row != selected else -1
        for arrows, row in (
            (self._selected_arrows, selected),
            (self._hovered_arrows, hovered),
        ):
            is_step = FIRST_STEP_ROW <= row < FIRST_STEP_ROW + count
            if self._model is None or count < 2 or not is_step:
                arrows.hide()
                continue
            option = QStyleOptionViewItem()
            self.initViewItemOption(option)
            rect = self._step_rect(row - FIRST_STEP_ROW)
            # pyrefly: ignore[bad-assignment]
            option.rect = rect
            delegate = cast(StageListDelegate, self.itemDelegateForColumn(0))
            right = delegate.name_left(option, self._model.index(row, 0)) - SPACE_XS
            left = min(rect.left() + SELECTED_BAR, right - SPACE_XL)
            place = QRect(left, rect.top(), right - left, rect.height())
            arrows.show_at(row - FIRST_STEP_ROW, count, place, self._steps_movable)

    def viewportEvent(self, event: QEvent) -> bool:
        """Follow the mouse, also while it is on a button of a row.

        Args:
            event: Any event of the viewport.

        Returns:
            Whether the event was handled.
        """
        if isinstance(event, QHoverEvent):
            left = event.type() == QEvent.Type.HoverLeave
            row = -1 if left else self.rowAt(event.position().toPoint().y())
            if row != self.hovered_row:
                self.hovered_row = row
                self._update_arrows()
                self.viewport().update()
        return super().viewportEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Move the selected plugin with Alt and an arrow key.

        Args:
            event: The key press.
        """
        by = {Qt.Key.Key_Up: -1, Qt.Key.Key_Down: 1}.get(Qt.Key(event.key()))
        # macOS counts the arrow keys as part of the keypad.
        held = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if by is None or held != Qt.KeyboardModifier.AltModifier:
            super().keyPressEvent(event)
            return
        step = self.currentIndex().row() - FIRST_STEP_ROW
        if step >= 0:
            self._request_move(step, step + by)

    def startDrag(self, _actions: Qt.DropAction) -> None:
        """Let the user drag the selected plugin to another place.

        Args:
            _actions: What the model supports.
        """
        step = self.currentIndex().row() - FIRST_STEP_ROW
        if step < 0 or not self._steps_movable:
            return
        rect = self._step_rect(step)
        drag = QDrag(self)
        drag.setMimeData(QMimeData())
        drag.setPixmap(self.viewport().grab(rect))
        drag.setHotSpot(QPoint(SPACE_S, rect.height() // 2))
        self._dragged_step = step
        dropped = drag.exec(Qt.DropAction.MoveAction) == Qt.DropAction.MoveAction
        place = self._drop_place
        self._dragged_step = None
        self._show_drop_line(None)
        if dropped and place is not None:
            # Taking the step out moves the places after it.
            self._request_move(step, place - (place > step))

    def _show_drop_line(self, place: int | None) -> None:
        self._drop_place = place
        self.viewport().update()

    def _find_drop_place(self, y: int) -> int | None:
        """Return before which plugin a drop goes, or None outside their rows."""
        count = len(self._steps or ())
        if self._dragged_step is None or y < self._step_rect(0).top():
            return None
        return sum(y > self._step_rect(step).center().y() for step in range(count))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """Take only a plugin of this list.

        Args:
            event: The drag.
        """
        self.dragMoveEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        """Show where the plugin would go.

        Args:
            event: The drag.
        """
        self._show_drop_line(self._find_drop_place(event.position().toPoint().y()))
        # A refused enter event would keep the later moves from arriving.
        inside = isinstance(event, QDragEnterEvent) and self._dragged_step is not None
        event.setAccepted(self._drop_place is not None or inside)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        """Hide the line.

        Args:
            event: The drag.
        """
        self._show_drop_line(None)

    def dropEvent(self, event: QDropEvent) -> None:
        """Accept the drop, which `startDrag` then carries out.

        Args:
            event: The drop.
        """
        self._drop_place = self._find_drop_place(event.position().toPoint().y())
        event.setAccepted(self._drop_place is not None)

    def paintEvent(self, event: QPaintEvent) -> None:
        """Paint the rows, and a line where a dragged plugin would go.

        Args:
            event: The paint event.
        """
        super().paintEvent(event)
        if self._drop_place is None:
            return
        last = len(self._steps or ()) - 1
        rect = self._step_rect(min(self._drop_place, last))
        y = rect.top() if self._drop_place <= last else rect.bottom() + 1
        line = QRect(rect.left(), 0, rect.width(), _DROP_LINE)
        line.moveTop(min(y, self.viewport().height() - 1) - _DROP_LINE // 2)
        painter = QPainter(self.viewport())
        painter.fillRect(line, self.palette().accent())
        painter.end()

    def set_batch_processing_possible(self, possible: bool) -> None:
        """Set whether batch processing is possible.

        Args:
            possible: True if batch processing can be launched.
        """
        if self._batch_processing_possible == possible:
            return

        self._batch_processing_possible = possible
        self._update_launch_button()

    def set_batch_processing_in_progress(self, in_progress: bool) -> None:
        """Set whether batch processing is in progress.

        Args:
            in_progress: True if batch processing is running.
        """
        if self._batch_processing_in_progress == in_progress:
            return

        self._batch_processing_in_progress = in_progress
        self._update_launch_button()

    def selectionChanged(self, selected, deselected) -> None:
        """Handle selection changes.

        Args:
            selected: Newly selected items.
            deselected: Newly deselected items.
        """
        super().selectionChanged(selected, deselected)
        self._update_launch_button()

    def _place(self, button: QToolButton, row: int) -> None:
        """Centre a button in the second column of a row.

        Args:
            button (QToolButton): The button.
            row (int): The row. The button is hidden when there is none.
        """
        index = self._model.index(row, 1) if self._model else QModelIndex()
        if index.isValid():
            rect = self.visualRect(index)
            button.move(
                rect.x() + (rect.width() - button.width()) // 2,
                rect.y() + (rect.height() - button.height()) // 2,
            )
            button.raise_()
        button.setVisible(index.isValid())

    def _update_launch_button(self) -> None:
        """Update the visibility and position of the buttons."""
        self._place(self._add_btn, _HEADING_ROW)
        self._update_arrows()
        if not self._launch_btn:
            return

        # Show button if batch processing is possible and not in progress
        show_button = (
            self._batch_processing_possible and not self._batch_processing_in_progress
        )

        # Get selected row
        selection = self.selectionModel()
        if not selection or not selection.hasSelection():
            show_button = False
        else:
            selected_row = selection.currentIndex().row()
            if selected_row < 0:
                show_button = False

        if show_button:
            self._place(self._launch_btn, selection.currentIndex().row())
        else:
            self._launch_btn.hide()

    def resizeEvent(self, event) -> None:
        """Handle resize event.

        Args:
            event: Resize event.
        """
        super().resizeEvent(event)
        self._update_launch_button()

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        """Handle scrolling.

        Args:
            dx: Horizontal scroll delta.
            dy: Vertical scroll delta.
        """
        super().scrollContentsBy(dx, dy)
        self._update_launch_button()
