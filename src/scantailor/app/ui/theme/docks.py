"""Keeps the options dock wide enough for the control sizes."""

from collections.abc import Callable

from PySide6 import QtCore, QtWidgets

OPTIONS_DOCK_MIN_WIDTH = 340
_SIZED = "_scantailor_dock_sized"


def widen_options_dock(watched: QtCore.QObject) -> None:
    """Raise the minimum width of an options dock the first time it shows.

    Args:
        watched (QtCore.QObject): Object being shown; only docks other than the
            thumbnail one are changed.
    """
    if isinstance(watched, QtWidgets.QDockWidget) and not watched.property(_SIZED):
        watched.setProperty(_SIZED, True)
        if watched.objectName() != "thumbnailsDockWidget":
            watched.setMinimumWidth(OPTIONS_DOCK_MIN_WIDTH)


EVENT_HANDLERS: dict[QtCore.QEvent.Type, Callable[[QtCore.QObject], None]] = {
    QtCore.QEvent.Type.Show: widen_options_dock,
}
