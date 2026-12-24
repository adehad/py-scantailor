"""Qt's own messages reach the log."""

import pytest
from loguru import logger
from PySide6 import QtCore

from scantailor.app import qt_messages


class TestQtMessages:
    @pytest.mark.parametrize(
        ("message_type", "level"),
        [
            (QtCore.QtMsgType.QtDebugMsg, "DEBUG"),
            (QtCore.QtMsgType.QtInfoMsg, "INFO"),
            (QtCore.QtMsgType.QtWarningMsg, "WARNING"),
            (QtCore.QtMsgType.QtCriticalMsg, "ERROR"),
            (QtCore.QtMsgType.QtFatalMsg, "CRITICAL"),
        ],
    )
    def test_qt_types_map_to_loguru_levels(
        self, message_type: QtCore.QtMsgType, level: str
    ):
        assert qt_messages.qt_message_level(message_type) == level

    def test_qt_messages_are_logged_with_their_category_until_restored(self):
        records: list[tuple[str, str]] = []
        sink = logger.add(
            lambda message: records.append(
                (message.record["level"].name, message.record["message"])
            ),
            level="DEBUG",
        )
        restore = qt_messages.install_qt_message_handler()
        try:
            QtCore.qWarning("plugin missing")
            QtCore.qCritical("connect failed")
        finally:
            restore()
        QtCore.qWarning("after restore")
        logger.remove(sink)

        assert records == [
            ("WARNING", "qt[default] plugin missing"),
            ("ERROR", "qt[default] connect failed"),
        ]

    def test_the_handler_never_raises(self, monkeypatch: pytest.MonkeyPatch):
        def broken_log(*_args: object) -> None:
            raise RuntimeError("sink failed")

        monkeypatch.setattr(qt_messages.logger, "log", broken_log)

        qt_messages.forward_qt_message(
            QtCore.QtMsgType.QtWarningMsg, QtCore.QMessageLogContext(), "text"
        )
