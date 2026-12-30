"""The message in the main area while no page can be shown."""

from PySide6 import QtCore, QtWidgets

from scantailor.app.ui.theme.stylesheet import SPACE_M


class NotReady(QtWidgets.QWidget):
    """Says why no page can be shown, with a step that helps."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Create the widget without a message.

        Args:
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(parent)
        self._label = QtWidgets.QLabel()
        self._label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._label.setWordWrap(True)
        self.reset_button = QtWidgets.QPushButton()
        self.reset_button.hide()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(SPACE_M)
        layout.addStretch()
        layout.addWidget(self._label)
        layout.addWidget(
            self.reset_button, alignment=QtCore.Qt.AlignmentFlag.AlignHCenter
        )
        layout.addStretch()

    def text(self) -> str:
        """Return the message."""
        return self._label.text()

    def setText(self, text: str) -> None:
        """Show a message.

        Args:
            text (str): The message.
        """
        self._label.setText(text)
