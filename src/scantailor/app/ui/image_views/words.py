"""The words a plugin found: a box around each on the page, and their text below."""

import bisect
from collections.abc import Sequence
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt
from scantailor_plugin import Line, Word

from scantailor.app.ui.image_views.base import ImageViewBase, numpy_to_qimage
from scantailor.app.ui.theme.tokens import themed_color, view_color
from scantailor.core.image_io import ImageLoadError, load_image
from scantailor.core.models import ImageId

# Lets the print and the text show through whatever colour a plugin picks.
_TINT_ALPHA = 64
_PAGE_SHARE, _TEXT_SHARE = 3, 1


class WordsImageView(ImageViewBase):
    """Shows an output page with a box around each word that was found.

    Words are named by their place in the list given to ``set_words``.

    Signals:
        word_clicked: The user clicked a box without dragging. Args: the word (int).
    """

    word_clicked = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the view without a page.

        Args:
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(parent=parent)
        self._words: list[tuple[Word, QRectF]] = []
        self._marked: int | None = None
        self._pressed_at: QPointF | None = None

    def set_words(self, words: Sequence[Word]) -> None:
        """Mark words on the page.

        Args:
            words (Sequence[Word]): The words, with boxes in image pixels.
        """
        self._words = [
            (
                word,
                QRectF(
                    QPointF(word.box.left, word.box.top),
                    QPointF(word.box.right, word.box.bottom),
                ),
            )
            for word in words
        ]
        self._marked = None
        self.update()

    @property
    def marked(self) -> int | None:
        """The word whose box stands out."""
        return self._marked

    def mark(self, word: int | None) -> None:
        """Make the box of one word stand out, and scroll to it.

        Args:
            word (int | None): The word, or None for no word.
        """
        self._marked = word
        if word is not None:
            box = self.image_to_widget().mapRect(self._words[word][1])
            shown = self._available_rect()
            across, down = self.horizontalScrollBar(), self.verticalScrollBar()
            if box.left() < shown.left() or box.right() > shown.right():
                off = box.center().x() - shown.center().x()
                across.setValue(across.value() + round(off))
            if box.top() < shown.top() or box.bottom() > shown.bottom():
                off = box.center().y() - shown.center().y()
                down.setValue(down.value() + round(off))
        self.update()

    def word_at(self, pos: QPointF) -> int | None:
        """Find the word under a point.

        Args:
            pos (QPointF): A point of the viewport.

        Returns:
            int | None: The topmost word there.
        """
        point = self.widget_to_image().map(pos)
        for number in reversed(range(len(self._words))):
            if self._words[number][1].contains(point):
                return number
        return None

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Remember where a click may have begun.

        Args:
            event (QtGui.QMouseEvent): The mouse event.
        """
        left = event.button() == Qt.MouseButton.LeftButton
        self._pressed_at = event.position() if left else None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Report a click on a word, unless the page was dragged.

        Args:
            event (QtGui.QMouseEvent): The mouse event.
        """
        super().mouseReleaseEvent(event)
        start, self._pressed_at = self._pressed_at, None
        if start is None:
            return
        moved = (event.position() - start).manhattanLength()
        word = self.word_at(event.position())
        if word is not None and moved < QtWidgets.QApplication.startDragDistance():
            self.word_clicked.emit(word)

    def _paint_overlay(self, painter: QtGui.QPainter) -> None:
        to_widget = self.image_to_widget()
        for number, (word, box) in enumerate(self._words):
            color, tint = _color_of(word), _color_of(word, _TINT_ALPHA)
            outline = view_color("word_border") if color is None else color
            if number == self._marked:
                outline.setAlpha(255)
            pen = QtGui.QPen(outline, 3 if number == self._marked else 1.5)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush if tint is None else tint)
            painter.drawRect(to_widget.mapRect(box))

    def _status_tip_at(
        self, widget_pos: QPointF, modifiers: Qt.KeyboardModifier
    ) -> str:
        number = self.word_at(widget_pos)
        if number is None:
            return ""
        word = self._words[number][0]
        if word.confidence is None:
            return word.text
        return self.tr("{word}, {percent}% sure").format(
            word=word.text, percent=round(word.confidence * 100)
        )


class _LoadSignals(QtCore.QObject):
    done = QtCore.Signal(object, object)


class _LoadTask(QtCore.QRunnable):
    def __init__(self, path: Path, signals: _LoadSignals) -> None:
        super().__init__()
        self._path = path
        self._signals = signals

    def run(self) -> None:
        try:
            pixels, _ = load_image(ImageId(file_path=self._path))
            image = numpy_to_qimage(pixels, bgr=pixels.ndim == 3)
        except (OSError, ImageLoadError) as error:
            image = error
        try:
            self._signals.done.emit(self._path, image)
        except RuntimeError:
            pass  # The view was deleted while the file loaded.


class WordsPageView(QtWidgets.QSplitter):
    """An output page above the text found on it.

    Selecting a word in one of them marks it in the other.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the view without a page.

        Args:
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(Qt.Orientation.Vertical, parent)
        self.image_view = WordsImageView(self)
        self.image_view.hide()
        self.text = QtWidgets.QTextEdit(self)
        self.text.setObjectName("foundText")
        self.text.setReadOnly(True)
        self.text.setAccessibleName(self.tr("Text of the page"))
        # Where each word starts and ends in the text.
        self._spans: list[tuple[int, int]] = []
        self.image_view.word_clicked.connect(self._select_in_text)
        self.text.cursorPositionChanged.connect(self._mark_on_page)
        self.text.viewport().installEventFilter(self)
        self.addWidget(self.image_view)
        self.addWidget(self.text)
        self.setStretchFactor(0, _PAGE_SHARE)
        self.setStretchFactor(1, _TEXT_SHARE)
        self.setChildrenCollapsible(False)
        self._lines: Sequence[Line] = ()
        self._file: Path | None = None
        self._signals = _LoadSignals(self)
        self._signals.done.connect(self._on_loaded)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Mark a clicked word although the text cursor was there already.

        Args:
            watched (QtCore.QObject): What shows the text.
            event (QtCore.QEvent): What happened to it.

        Returns:
            bool: Whether to hide the event from the text.
        """
        if event.type() == QtCore.QEvent.Type.MouseButtonRelease:
            self._mark_on_page()
        return super().eventFilter(watched, event)

    def changeEvent(self, event: QtCore.QEvent) -> None:
        """Colour the text again when the look changes.

        Args:
            event (QtCore.QEvent): The event.
        """
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.PaletteChange and getattr(
            self, "_lines", None
        ):
            self.show_lines(self._lines)

    def show_page(self, file: Path | None) -> None:
        """Load an output file in the background and show it.

        Args:
            file (pathlib.Path | None): The file, or None for no page.
        """
        if file != self._file:
            self.image_view.hide()
        self._file = file
        self._clear()
        if file is None:
            return
        task = _LoadTask(file, self._signals)
        QtCore.QThreadPool.globalInstance().start(task)

    def show_lines(self, lines: Sequence[Line]) -> None:
        """Show the words found on the page.

        Args:
            lines (Sequence[Line]): The lines in reading order.
        """
        self._clear()
        self._lines = lines
        self.image_view.set_words([word for line in lines for word in line.words])
        cursor = self.text.textCursor()
        spans = []
        for number, line in enumerate(lines):
            if number:
                cursor.insertBlock()
            for place, word in enumerate(line.words):
                if place:
                    cursor.insertText(" ", QtGui.QTextCharFormat())
                start = cursor.position()
                cursor.insertText(word.text, _format_of(word))
                spans.append((start, cursor.position()))
        self.text.moveCursor(QtGui.QTextCursor.MoveOperation.Start)
        self._spans = spans

    def show_note(self, note: str) -> None:
        """Say why no words are shown.

        Args:
            note (str): A sentence for the user.
        """
        self._clear()
        self.text.setCurrentCharFormat(QtGui.QTextCharFormat())
        self.text.setPlainText(note)

    def _clear(self) -> None:
        self._lines = ()
        self._spans = []
        self.image_view.set_words([])
        self.text.clear()

    def _select_in_text(self, word: int) -> None:
        start, end = self._spans[word]
        cursor = self.text.textCursor()
        cursor.setPosition(start)
        cursor.setPosition(end, QtGui.QTextCursor.MoveMode.KeepAnchor)
        self.text.setTextCursor(cursor)
        self.image_view.mark(word)

    def _mark_on_page(self) -> None:
        """Mark the word the text cursor is in or beside."""
        position = self.text.textCursor().position()
        place = bisect.bisect_right(self._spans, position, key=lambda span: span[0]) - 1
        found = place >= 0 and position <= self._spans[place][1]
        self.image_view.mark(place if found else None)

    def _on_loaded(self, file: Path, image: QtGui.QImage | Exception) -> None:
        if file != self._file:
            return
        if isinstance(image, Exception):
            self.image_view.hide()
            self.show_note(str(image))
            return
        self.image_view.set_image(image)
        self.image_view.show()


def _color_of(word: Word, alpha: int = 255) -> QtGui.QColor | None:
    """Return the colour its plugin gave a word for the active look."""
    if word.color is None:
        return None
    if isinstance(word.color, str):
        color = view_color(f"word_{word.color}")
    else:
        color = themed_color(word.color.light, word.color.dark)
    color.setAlpha(alpha)
    return color


def _format_of(word: Word) -> QtGui.QTextCharFormat:
    form = QtGui.QTextCharFormat()
    if (tint := _color_of(word, _TINT_ALPHA)) is not None:
        form.setBackground(tint)
    return form
