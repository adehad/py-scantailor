"""A spinning ring over a line of text, for a view that waits for its picture."""

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from scantailor.app.ui.theme.stylesheet import RADIUS_CONTROL, SPACE_M, SPACE_S

_BACKGROUND = QtGui.QPalette.ColorRole.Dark


class SpinnerRing(QtWidgets.QWidget):
    """A ring with a bright quarter that turns while the ring is on screen.

    The ring fills its own background, so a step does not repaint what lies
    under it.
    """

    SIZE = 44
    STROKE = 5
    STEPS_PER_TURN = 25
    STEP_MS = 40
    TRACK_ALPHA = 56

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Create the ring.

        Args:
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(parent)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self._step = 0
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(self.STEP_MS)
        self._timer.timeout.connect(self._advance)

    @property
    def is_turning(self) -> bool:
        """Whether the ring's timer runs."""
        return self._timer.isActive()

    def _advance(self) -> None:
        self._step = (self._step + 1) % self.STEPS_PER_TURN
        self.update()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """Start turning, unless the user asked the system for less motion.

        Args:
            event (QtGui.QShowEvent): The show event.
        """
        super().showEvent(event)
        hints = QtGui.QGuiApplication.styleHints()
        if (
            hints.accessibility().motionPreference()
            != Qt.MotionPreference.ReducedMotion
        ):
            self._timer.start()

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        """Stop turning.

        Args:
            event (QtGui.QHideEvent): The hide event.
        """
        self._timer.stop()
        super().hideEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Draw the background, the faint ring and its bright quarter.

        Args:
            event (QtGui.QPaintEvent): The paint event.
        """
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), self.palette().color(_BACKGROUND))
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        inset = self.STROKE / 2
        circle = QtCore.QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        accent = self.palette().color(QtGui.QPalette.ColorRole.Accent)
        track = QtGui.QColor(accent)
        track.setAlpha(self.TRACK_ALPHA)
        painter.setPen(QtGui.QPen(track, self.STROKE))
        painter.drawEllipse(circle)
        painter.setPen(
            QtGui.QPen(
                accent, self.STROKE, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap
            )
        )
        # Qt counts sixteenths of a degree, anticlockwise from three o'clock.
        start = 135 - 360 * self._step / self.STEPS_PER_TURN
        painter.drawArc(circle, round(start * 16), -90 * 16)


class BusyNote(QtWidgets.QWidget):
    """A spinner and what it stands for, on a rounded patch of the view's colour."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        """Create the note, hidden.

        Args:
            parent (QtWidgets.QWidget): The widget it is laid over; clicks and
                the wheel pass through to it.
        """
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.ring = SpinnerRing(self)
        self._label = QtWidgets.QLabel(self)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setWordWrap(True)
        # On a viewport's dark role a label would inherit light text.
        self._label.setForegroundRole(QtGui.QPalette.ColorRole.WindowText)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(SPACE_M, SPACE_M, SPACE_M, SPACE_M)
        layout.setSpacing(SPACE_S)
        layout.addWidget(self.ring, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self._label, 0, Qt.AlignmentFlag.AlignHCenter)
        self.hide()

    def show_text(self, text: str) -> None:
        """Show the note with a text, in the middle of its parent.

        Args:
            text (str): The label, also the spinner's accessible name.
        """
        self._label.setText(text)
        self.ring.setAccessibleName(text)
        self.place()
        self.show()

    def place(self) -> None:
        """Centre the note in its parent, wrapping the text if that is narrow."""
        parent = self.parentWidget()
        assert parent is not None
        area = parent.rect()
        natural = self._label.fontMetrics().horizontalAdvance(self._label.text()) + 2
        room = area.width() - 2 * (SPACE_M + SPACE_S)
        self._label.setFixedWidth(max(self.ring.SIZE, min(natural, room)))
        self.adjustSize()
        self.move(area.center() - self.rect().center())

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Draw the rounded patch.

        Args:
            event (QtGui.QPaintEvent): The paint event.
        """
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.palette().color(_BACKGROUND))
        painter.drawRoundedRect(self.rect(), RADIUS_CONTROL, RADIUS_CONTROL)
