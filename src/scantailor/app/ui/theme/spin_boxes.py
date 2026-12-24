"""Keeps spin box text clear of the field border.

Qt 6.12 lays out the editor of a style-sheeted spin box at the left edge of the
field, ignoring its padding and border, so the digits touch the frame. Earlier Qt
versions place the editor inside the padding. The margin is worked out from where
the editor actually sits, so it adds nothing on a Qt that honours the padding.
"""

from collections.abc import Callable

from PySide6 import QtCore, QtWidgets

from .stylesheet import FIELD_BORDER, FIELD_PADDING_X

_TEXT_INSET = FIELD_BORDER + FIELD_PADDING_X


def _indent(editor: QtWidgets.QLineEdit) -> None:
    """Set the editor's left text margin so the text starts at the field padding.

    Args:
        editor (QtWidgets.QLineEdit): The editor inside a spin box.
    """
    left = max(0, _TEXT_INSET - editor.x())
    margins = editor.textMargins()
    if margins.left() != left:
        margins.setLeft(left)
        editor.setTextMargins(margins)


def _indent_polished_spin_box(watched: QtCore.QObject) -> None:
    if isinstance(watched, QtWidgets.QAbstractSpinBox):
        _indent(watched.lineEdit())


def _indent_moved_editor(watched: QtCore.QObject) -> None:
    if isinstance(watched, QtWidgets.QLineEdit) and isinstance(
        watched.parent(), QtWidgets.QAbstractSpinBox
    ):
        _indent(watched)


EVENT_HANDLERS: dict[QtCore.QEvent.Type, Callable[[QtCore.QObject], None]] = {
    QtCore.QEvent.Type.Polish: _indent_polished_spin_box,
    QtCore.QEvent.Type.Move: _indent_moved_editor,
    QtCore.QEvent.Type.Resize: _indent_moved_editor,
}
