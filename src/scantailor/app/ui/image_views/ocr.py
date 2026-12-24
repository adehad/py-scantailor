"""The view of the OCR block: the words on the page, and their text below it."""

import enum
from collections.abc import Sequence
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt
from scantailor_plugin import Line, Word

from scantailor.app.ui.image_views.base import ImageViewBase, numpy_to_qimage
from scantailor.app.ui.theme.tokens import view_color
from scantailor.core.image_io import ImageLoadError, load_image
from scantailor.core.models import ImageId

_SURE = 0.8
_DOUBTFUL = 0.6
_PAGE_SHARE, _TEXT_SHARE = 3, 1


class Certainty(enum.Enum):
    """How sure a plugin is of a word; the value names the overlay colours."""

    SURE = "word_sure"
    DOUBTFUL = "word_doubtful"
    UNSURE = "word_unsure"

    @classmethod
    def of(cls, word: Word) -> Certainty:
        """Judge a word, trusting a plugin that gives no confidence.

        Args:
            word (Word): The word.

        Returns:
            Certainty: How sure the plugin is.
        """
        if word.confidence is None or word.confidence >= _SURE:
            return cls.SURE
        return cls.DOUBTFUL if word.confidence >= _DOUBTFUL else cls.UNSURE

    def fill(self) -> QtGui.QColor:
        """Return the tint behind the word."""
        return view_color(f"{self.value}_fill")

    def border(self) -> QtGui.QColor:
        """Return the outline of the word."""
        return view_color(f"{self.value}_border")


class OcrImageView(ImageViewBase):
    """Shows an output page with a box around each word that was found."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the view without a page.

        Args:
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(parent=parent)
        self._words: list[tuple[Word, QRectF]] = []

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
        self.update()

    def word_at(self, pos: QPointF) -> Word | None:
        """Find the word under a point.

        Args:
            pos (QPointF): A point of the viewport.

        Returns:
            Word | None: The topmost word there.
        """
        point = self.widget_to_image().map(pos)
        for word, box in reversed(self._words):
            if box.contains(point):
                return word
        return None

    def _paint_overlay(self, painter: QtGui.QPainter) -> None:
        to_widget = self.image_to_widget()
        for word, box in self._words:
            certainty = Certainty.of(word)
            pen = QtGui.QPen(certainty.border(), 1.5)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(certainty.fill())
            painter.drawRect(to_widget.mapRect(box))

    def _status_tip_at(
        self, widget_pos: QPointF, modifiers: Qt.KeyboardModifier
    ) -> str:
        word = self.word_at(widget_pos)
        if word is None:
            return ""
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


class OcrPageView(QtWidgets.QSplitter):
    """An output page above the text recognised on it."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the view without a page.

        Args:
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(Qt.Orientation.Vertical, parent)
        self.image_view = OcrImageView(self)
        self.image_view.hide()
        self.text = QtWidgets.QTextEdit(self)
        self.text.setObjectName("ocrText")
        self.text.setReadOnly(True)
        self.text.setAccessibleName(self.tr("Recognised text"))
        self.addWidget(self.image_view)
        self.addWidget(self.text)
        self.setStretchFactor(0, _PAGE_SHARE)
        self.setStretchFactor(1, _TEXT_SHARE)
        self.setChildrenCollapsible(False)
        self._file: Path | None = None
        self._signals = _LoadSignals(self)
        self._signals.done.connect(self._on_loaded)

    def show_page(self, file: Path | None) -> None:
        """Load an output file in the background and show it.

        Args:
            file (pathlib.Path | None): The file, or None for no page.
        """
        if file != self._file:
            self.image_view.hide()
        self._file = file
        self.image_view.set_words([])
        if file is None:
            return
        task = _LoadTask(file, self._signals)
        QtCore.QThreadPool.globalInstance().start(task)

    def show_lines(self, lines: Sequence[Line]) -> None:
        """Show the words found on the page.

        Args:
            lines (Sequence[Line]): The lines in reading order.
        """
        self.image_view.set_words([word for line in lines for word in line.words])
        self.text.clear()
        cursor = self.text.textCursor()
        for number, line in enumerate(lines):
            if number:
                cursor.insertBlock()
            for place, word in enumerate(line.words):
                if place:
                    cursor.insertText(" ", QtGui.QTextCharFormat())
                cursor.insertText(word.text, _format_of(word))

    def show_note(self, note: str) -> None:
        """Say why no words are shown.

        Args:
            note (str): A sentence for the user.
        """
        self.image_view.set_words([])
        self.text.clear()
        self.text.setCurrentCharFormat(QtGui.QTextCharFormat())
        self.text.setPlainText(note)

    def _on_loaded(self, file: Path, image: QtGui.QImage | Exception) -> None:
        if file != self._file:
            return
        if isinstance(image, Exception):
            self.image_view.hide()
            self.show_note(str(image))
            return
        self.image_view.set_image(image)
        self.image_view.show()


def _format_of(word: Word) -> QtGui.QTextCharFormat:
    form = QtGui.QTextCharFormat()
    certainty = Certainty.of(word)
    if certainty is not Certainty.SURE:
        form.setBackground(certainty.fill())
    return form
