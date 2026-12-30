"""Small cards that say something over the window without moving what is in it."""

from collections.abc import Callable

from PySide6 import QtCore, QtGui, QtWidgets

from scantailor.app.ui.theme.stylesheet import RADIUS_CONTROL, SPACE_M, SPACE_S
from scantailor.app.ui.theme.tokens import active_tokens, qcolor

STRIPE = 4
"""Width of the coloured stripe beside a text, in logical pixels."""
_TEXT_WIDTH = 340
_NARROWEST_TEXT = 80
_CLOSE_SIZE = 28


class MessageCard(QtWidgets.QFrame):
    """A text on an opaque card with a coloured stripe along its left edge."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        """Create the card, hidden.

        Args:
            parent (QtWidgets.QWidget): The widget it is laid over.
        """
        super().__init__(parent)
        self._tone = QtGui.QColor()
        self.label = QtWidgets.QLabel(self)
        self.label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        self.row = QtWidgets.QHBoxLayout(self)
        self.row.setContentsMargins(STRIPE + SPACE_M, SPACE_S, SPACE_S, SPACE_S)
        self.row.setSpacing(SPACE_S)
        self.row.addWidget(self.label)
        self.hide()

    def show_text(self, text: str, tone: QtGui.QColor) -> None:
        """Show the card with a text and read it to a screen reader.

        Args:
            text (str): The text.
            tone (QtGui.QColor): The colour of the stripe.
        """
        self._tone = tone
        self.label.setText(text)
        self.fit_text(_TEXT_WIDTH)
        self.show()
        self.raise_()
        self.update()
        announcement = QtGui.QAccessibleAnnouncementEvent(self, text)
        QtGui.QAccessible.updateAccessibility(announcement)

    def fit_text(self, widest: int) -> None:
        """Size the card to its text.

        Args:
            widest (int): The width at which the text wraps, in logical pixels.
        """
        natural = self.label.fontMetrics().horizontalAdvance(self.label.text()) + 2
        self.label.setFixedWidth(min(natural, widest))
        self.label.setFixedHeight(self.label.heightForWidth(self.label.width()))
        self.adjustSize()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Draw the card and its stripe.

        Args:
            event (QtGui.QPaintEvent): The paint event.
        """
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        outline = QtGui.QPainterPath()
        edge = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        outline.addRoundedRect(edge, RADIUS_CONTROL, RADIUS_CONTROL)
        painter.fillPath(outline, self.palette().color(QtGui.QPalette.ColorRole.Base))
        painter.save()
        painter.setClipPath(outline)
        painter.fillRect(0, 0, STRIPE, self.height(), self._tone)
        painter.restore()
        painter.strokePath(outline, QtGui.QPen(qcolor(active_tokens().field_border)))


class MessageBar(MessageCard):
    """A message at the bottom of a widget, with something to do about it.

    It stays until the user closes it or something else is said.
    """

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        """Create the bar, hidden.

        Args:
            parent (QtWidgets.QWidget): The widget it stays at the bottom of.
        """
        super().__init__(parent)
        self.action_button = QtWidgets.QPushButton(self)
        self.action_button.setAutoDefault(False)
        self.action_button.clicked.connect(self._act)
        self._close_button = QtWidgets.QToolButton(self)
        self._close_button.setText("\u00d7")
        self._close_button.setFixedSize(_CLOSE_SIZE, _CLOSE_SIZE)
        self._close_button.setProperty("rowButton", True)
        self._close_button.clicked.connect(self.hide)
        self.row.addWidget(self.action_button)
        self.row.addWidget(self._close_button)
        self._action: Callable[[], None] | None = None
        self._area = parent
        self.translate_own_text()
        parent.installEventFilter(self)

    def translate_own_text(self) -> None:
        """Name the close button in the language of the window."""
        self._close_button.setToolTip(self.tr("Close"))
        self._close_button.setAccessibleName(self.tr("Close"))

    def say(
        self,
        text: str,
        tone: QtGui.QColor,
        action: tuple[str, Callable[[], None]] | None = None,
    ) -> None:
        """Show a message.

        Args:
            text (str): The message.
            tone (QtGui.QColor): Its colour.
            action (tuple[str, Callable[[], None]] | None): The text of the button
                and what it does. The message closes first.
        """
        self._action = None
        if action is not None:
            name, self._action = action
            self.action_button.setText(name)
        self.action_button.setVisible(action is not None)
        self.show_text(text, tone)
        self._place()

    def _act(self) -> None:
        action = self._action
        self.hide()
        if action is not None:
            action()

    def _place(self) -> None:
        area = self._area.rect()
        beside_text = self.sizeHint().width() - self.label.width()
        room = area.width() - 2 * SPACE_S - beside_text
        self.fit_text(max(_NARROWEST_TEXT, min(_TEXT_WIDTH, room)))
        left = max(SPACE_S, (area.width() - self.width()) // 2)
        self.move(left, area.height() - self.height() - SPACE_M)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Stay at the bottom when the parent gets another size.

        Args:
            watched (QtCore.QObject): The parent.
            event (QtCore.QEvent): Its event, which goes on to it.
        """
        if event.type() == QtCore.QEvent.Type.Resize and not self.isHidden():
            self._place()
        return super().eventFilter(watched, event)
