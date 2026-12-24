"""Qt's own messages in the log of the window application."""

import contextlib
from collections.abc import Callable
from typing import Final

from loguru import logger
from PySide6 import QtCore

_QT_LEVELS: Final = {
    QtCore.QtMsgType.QtDebugMsg: "DEBUG",
    QtCore.QtMsgType.QtInfoMsg: "INFO",
    QtCore.QtMsgType.QtWarningMsg: "WARNING",
    QtCore.QtMsgType.QtCriticalMsg: "ERROR",
    QtCore.QtMsgType.QtFatalMsg: "CRITICAL",
}


def qt_message_level(message_type: QtCore.QtMsgType) -> str:
    """Translate a Qt message type to a loguru level name.

    Args:
        message_type (QtCore.QtMsgType): The type Qt gave the message.

    Returns:
        str: The loguru level; Qt's critical is ERROR and fatal is CRITICAL.
    """
    return _QT_LEVELS.get(message_type, "WARNING")


def forward_qt_message(
    message_type: QtCore.QtMsgType,
    context: QtCore.QMessageLogContext,
    message: str,
) -> None:
    """Qt message handler that writes Qt's own messages to the log.

    Args:
        message_type (QtCore.QtMsgType): Debug, info, warning, critical or fatal.
        context (QtCore.QMessageLogContext): Carries the logging category.
        message (str): The text Qt logged.
    """
    # Qt calls this from C++, during a fatal abort too; an exception escaping
    # it there cannot be handled.
    with contextlib.suppress(Exception):
        category = getattr(context, "category", None) or "default"
        logger.log(qt_message_level(message_type), "qt[{}] {}", category, message)


def install_qt_message_handler() -> Callable[[], None]:
    """Route Qt's messages to the log.

    Install it before the QApplication exists: Qt reports a missing platform
    plugin while the application object is being created.

    Returns:
        Callable[[], None]: Restores the handler that was installed before.
            Connect it to ``aboutToQuit`` so no Python handler runs during
            interpreter shutdown.
    """
    previous = QtCore.qInstallMessageHandler(forward_qt_message)

    def restore() -> None:
        QtCore.qInstallMessageHandler(previous)

    return restore
