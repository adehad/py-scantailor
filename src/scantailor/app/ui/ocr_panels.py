"""The options and page view shown while the OCR block is selected."""

from pathlib import Path
from typing import Any

from loguru import logger
from PySide6 import QtCore, QtWidgets
from scantailor_plugin import PluginError

from scantailor.app.ui.image_views.ocr import OcrPageView
from scantailor.app.ui.options_widgets.ocr import OcrOptions
from scantailor.app.ui.project_ocr import ProjectOcr
from scantailor.core.plugins.ocr_runner import OcrProgress
from scantailor.core.project import OcrBlock


class OcrPanels(QtCore.QObject):
    """Shows the project's OCR and the words on the current page.

    Signals:
        block_changed: The project's choice changed.
        recognise_requested: The user wants the words of the shown page.
    """

    block_changed = QtCore.Signal()
    recognise_requested = QtCore.Signal()

    def __init__(self, ocr: ProjectOcr, parent: QtWidgets.QWidget) -> None:
        """Build both widgets.

        Args:
            ocr (ProjectOcr): The open project's OCR.
            parent (QtWidgets.QWidget): The window.
        """
        super().__init__(parent)
        self.ocr = ocr
        self.options = OcrOptions(parent)
        self.view = OcrPageView(parent)
        self._file: Path | None = None
        self.options.block_changed.connect(self._on_block_changed)
        self.options.settings_changed.connect(self._on_settings_changed)
        self.options.recognise_requested.connect(self.recognise_requested)
        self.options.stop_requested.connect(ocr.stop)
        ocr.progress.connect(self._on_progress)
        self.show_plugin()

    def show_plugin(self) -> None:
        """Show the project's choice and what the user could choose instead."""
        block = self.ocr.block
        manifest = None if block is None else self.ocr.manifest()
        self.options.show_block(
            block,
            self.ocr.choices(),
            manifest,
            {} if manifest is None else self.ocr.settings(),
            "" if block is None else self.ocr.problem(),
        )
        self.options.set_reading(self.ocr.is_running)

    def show_page(self, file: Path | None) -> None:
        """Show an output page.

        Args:
            file (pathlib.Path | None): The page's output file, or None while the
                page has none.
        """
        self._file = file
        self.view.show_page(file)
        self.show_words()

    def show_words(self) -> None:
        """Show what was found on the page, or why there is nothing."""
        self.options.set_reading(self.ocr.is_running)
        if self.ocr.block is None:
            self.view.show_note(self.tr("Choose a plugin to recognise text."))
        elif self._file is None:
            self.view.show_note(
                self.tr("This page has no output yet. Start the batch to make it.")
            )
        elif (lines := self.ocr.lines_of(self._file)) is None:
            self.view.show_note(self.ocr.note_of(self._file))
        elif not lines:
            self.view.show_note(self.tr("No words were found on this page."))
        else:
            self.view.show_lines(lines)

    def _on_block_changed(self, block: OcrBlock | None) -> None:
        self.ocr.set_block(block)
        self.show_plugin()
        self.show_words()
        self.block_changed.emit()

    def _on_settings_changed(self, values: dict[str, Any], replace_text: bool) -> None:
        try:
            self.ocr.change_settings(values, replace_text)
        except (PluginError, OSError) as error:
            logger.warning("Cannot store the plugin's settings: {}", error)
            self.show_plugin()
            return
        self.options.show_problem(self.ocr.problem())
        self.show_words()
        self.block_changed.emit()

    def _on_progress(self, progress: OcrProgress) -> None:
        if progress.starting:
            text = self.tr("Starting {plugin}").format(plugin=self.ocr.name())
            self.view.show_note(text)
