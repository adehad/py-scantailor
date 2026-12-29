"""Question asked before opening a project with parts this version does not know."""

import html
import re
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from scantailor.__about__ import APP_NAME, __version__
from scantailor.app.ui.icons import IconLabel, Tint, icon
from scantailor.app.ui.widgets.stage_list_view import translated_stage_names
from scantailor.core.known_values import Loss
from scantailor.core.project_migrations import PROJECT_FORMAT
from scantailor.core.stage_sequence import FilterStage
from scantailor.core.unknown_parts import Place, UnknownPart

_WIDTH = 660
_ROW_HEIGHT = 28
_MOST_ROWS = 10
_TITLE_SCALE = 1.2
_GAP = 12
_NAME_WIDTH = 270
_PAGES_WIDTH = 80
_NAME, _RESULT, _PAGES = range(3)
_KEPT_GLYPH = "archive-restore"
_LOST_GLYPH = "trash-2"
_PARENTS_ROLE = QtCore.Qt.ItemDataRole.UserRole
_TO_THE_RIGHT = (
    QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
)


class UnknownPartsDialog(QtWidgets.QDialog):
    """Lists what this version does not know in a project and asks to go on.

    Accepting it means opening the project anyway. Cancel is the default.
    """

    def __init__(
        self,
        file_name: str,
        parts: list[UnknownPart],
        written_by: str | None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Build the dialog.

        Args:
            file_name (str): Name of the project file.
            parts (list[UnknownPart]): What
                :func:`~scantailor.core.unknown_parts.find_unknown_parts` found.
            written_by (str | None): The version that saved the project, if known.
            parent (QtWidgets.QWidget | None): Owner of the dialog.
        """
        super().__init__(parent)
        self.setWindowTitle(self.tr("Open Project"))
        self.setFixedWidth(_WIDTH)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(_GAP)
        layout.addWidget(self._title(file_name, written_by))
        layout.addWidget(
            _wrapped(
                self.tr(
                    "This version, {version}, cannot read the parts below. "
                    "The rest opens as usual."
                ).format(version=__version__)
            )
        )
        layout.addWidget(_PartsTree(parts, self))
        layout.addLayout(
            _note(
                "eye",
                self.tr(
                    "<b>Opening is safe.</b> The file stays as it is. Auto-save is "
                    "disabled until your first manual save."
                ),
            )
        )
        some_kept = any(part.kept for part in parts)
        if some_kept:
            layout.addLayout(
                _note(
                    _KEPT_GLYPH,
                    self.tr(
                        "<b>Stages marked as kept stay in the file.</b> This version "
                        "does not run them, and saves their settings unchanged."
                    ),
                )
            )
        if not all(part.kept for part in parts):
            loss = (
                self.tr("Saving removes the other parts for good.")
                if some_kept
                else self.tr("Saving removes these parts for good.")
            )
            advice = f"<b>{loss}</b> {self._advice(written_by)}"
            layout.addLayout(_note(_LOST_GLYPH, advice, "danger"))
        layout.addWidget(self._buttons())
        # A size hint supposes narrower text than this, so more lines of it.
        self.setFixedHeight(layout.totalHeightForWidth(_WIDTH))

    def _title(self, file_name: str, written_by: str | None) -> QtWidgets.QLabel:
        text = (
            self.tr("{file} is from a newer version")
            if written_by and _release(written_by) > _release(__version__)
            else self.tr("{file} has parts this version cannot read")
        )
        title = _wrapped(text.format(file=file_name))
        font = title.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * _TITLE_SCALE)
        title.setFont(font)
        return title

    def _advice(self, written_by: str | None) -> str:
        if not written_by:
            return self.tr(
                "To keep them, use the version that wrote the file or copy the file "
                "first."
            )
        return self.tr("To keep them, use {writer} or copy the file first.").format(
            writer=html.escape(f"{APP_NAME} {written_by}")
        )

    def _buttons(self) -> QtWidgets.QDialogButtonBox:
        buttons = QtWidgets.QDialogButtonBox(self)
        open_button = buttons.addButton(
            self.tr("Open Anyway"), QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
        )
        open_button.setAutoDefault(False)
        cancel = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        cancel.setDefault(True)
        cancel.setFocus()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        return buttons


class _PartsTree(QtWidgets.QTreeWidget):
    """The unknown parts, grouped by the stage they belong to."""

    def __init__(self, parts: list[UnknownPart], parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setHeaderLabels(
            [self.tr("Setting"), self.tr("In this version"), self.tr("Pages")]
        )
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setItemDelegate(_RowDelegate(self))
        self.headerItem().setTextAlignment(_PAGES, _TO_THE_RIGHT)
        header = self.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(_RESULT, QtWidgets.QHeaderView.ResizeMode.Stretch)
        header.resizeSection(_NAME, _NAME_WIDTH)
        header.resizeSection(_PAGES, _PAGES_WIDTH)
        self._groups: dict[str, QtWidgets.QTreeWidgetItem] = {}
        for part in parts:
            self._add(part)
        rows = len(parts) + len(self._groups)
        self.setFixedHeight(
            header.sizeHint().height()
            + min(rows, _MOST_ROWS) * _ROW_HEIGHT
            + 2 * self.frameWidth()
        )

    def _add(self, part: UnknownPart) -> None:
        if part.place is Place.UNKNOWN_STAGE:
            row = self._add_group(_capitalised(part.names[-1]))
            result = (
                self.tr("Unknown stage, kept")
                if part.kept
                else self.tr("Unknown stage, left out")
            )
            self._fill(row, part, result, part.count)
            return
        in_project = isinstance(part.place, Place)
        group = (
            self.tr("Whole project")
            if in_project
            else translated_stage_names()[FilterStage(part.place)]
        )
        if group not in self._groups:
            self._groups[group] = self._add_group(group)
        row = QtWidgets.QTreeWidgetItem(self._groups[group])
        *parents, name = part.names or (self.tr("File format"),)
        row.setText(_NAME, _capitalised(name))
        row.setData(_NAME, _PARENTS_ROLE, _capitalised(", ".join(parents)))
        row.setToolTip(_NAME, _plain_tooltip(str(part)))
        pages = None if in_project else part.count
        self._fill(row, part, self._result_of(part), pages)
        if part.loss is not Loss.REJECTED_VALUE:
            row.setForeground(_RESULT, self.palette().placeholderText())

    def _add_group(self, name: str) -> QtWidgets.QTreeWidgetItem:
        group = QtWidgets.QTreeWidgetItem(self, [name])
        font = self.font()
        font.setBold(True)
        group.setFont(_NAME, font)
        group.setForeground(_RESULT, self.palette().placeholderText())
        group.setExpanded(True)
        return group

    @staticmethod
    def _fill(
        row: QtWidgets.QTreeWidgetItem,
        part: UnknownPart,
        result: str,
        pages: int | None,
    ) -> None:
        fate = icon(_KEPT_GLYPH) if part.kept else icon(_LOST_GLYPH, tint="danger")
        row.setIcon(_RESULT, fate)
        row.setText(_RESULT, result)
        row.setToolTip(_RESULT, _plain_tooltip(result))
        row.setText(_PAGES, "" if pages is None else str(pages))
        row.setTextAlignment(_PAGES, _TO_THE_RIGHT)

    def _result_of(self, part: UnknownPart) -> str:
        if part.place is Place.FILE_FORMAT:
            return self.tr("{number}, this version reads up to {known}").format(
                number=part.value, known=PROJECT_FORMAT
            )
        if part.loss is Loss.UNKNOWN_NAME:
            return self.tr("Left out")
        if part.loss is Loss.REJECTED_ENTRY:
            return self.tr("Unreadable entry left out")
        if part.value is None:
            return self.tr("Replaced by the default")
        return self.tr("{value}, replaced by the default").format(value=part.value)


class _RowDelegate(QtWidgets.QStyledItemDelegate):
    """Draws a dimmed note after the name: the names around that setting."""

    def sizeHint(
        self,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> QtCore.QSize:
        return QtCore.QSize(super().sizeHint(option, index).width(), _ROW_HEIGHT)

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> None:
        super().paint(painter, option, index)
        parents = index.data(_PARENTS_ROLE)
        if not parents:
            return
        # PySide declares no types for the attributes of an option.
        drawn: Any = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(drawn, index)
        space = drawn.widget.style().subElementRect(
            QtWidgets.QStyle.SubElement.SE_ItemViewItemText, drawn, drawn.widget
        )
        name_width = drawn.fontMetrics.horizontalAdvance(drawn.text)
        space.setLeft(space.left() + name_width + _GAP)
        note = drawn.fontMetrics.elidedText(
            parents, QtCore.Qt.TextElideMode.ElideRight, space.width()
        )
        painter.save()
        painter.setFont(drawn.font)
        painter.setPen(drawn.widget.palette().placeholderText().color())
        painter.drawText(space, QtCore.Qt.AlignmentFlag.AlignVCenter, note)
        painter.restore()


def _wrapped(text: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def _note(glyph: str, text: str, tint: Tint | None = None) -> QtWidgets.QHBoxLayout:
    label = _wrapped(text)
    label.setTextFormat(QtCore.Qt.TextFormat.RichText)
    line = QtWidgets.QHBoxLayout()
    line.setSpacing(_GAP)
    line.addWidget(IconLabel(glyph, 18, tint=tint), 0, QtCore.Qt.AlignmentFlag.AlignTop)
    line.addWidget(label, 1)
    return line


def _plain_tooltip(text: str) -> str:
    """Show ``text`` as it is: Qt reads a tooltip that looks like HTML as HTML."""
    return f"<p>{html.escape(text)}</p>"


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _release(version: str) -> tuple[int, ...]:
    """Read the leading numbers of a version, which is enough to compare two."""
    numbers = re.match(r"\d{1,9}(\.\d{1,9})*", version)
    return tuple(map(int, numbers[0].split("."))) if numbers else ()
