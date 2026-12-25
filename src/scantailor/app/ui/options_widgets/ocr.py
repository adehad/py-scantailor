"""Options of the OCR block: which plugin runs and with which settings."""

from collections.abc import Mapping, Sequence
from typing import Any

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import QSignalBlocker, Qt
from scantailor_plugin.manifest import Manifest

from scantailor.app.ui.options_widgets.plugin_form import PluginForm
from scantailor.app.ui.widgets.collapsible_group_box import CollapsibleGroupBox
from scantailor.core.project import OcrBlock


class OcrOptions(QtWidgets.QWidget):
    """Chooses the project's OCR plugin and its settings.

    Signals:
        block_changed: The user chose a plugin. Args: block (OcrBlock | None).
        settings_changed: The user changed a setting. Args: values (dict[str, Any]),
            those that differ from their default, and replace_text (bool).
        recognise_requested: The user wants the words of the shown page.
        stop_requested: The user wants that to stop.
        settings_requested: The user wants to see the installed plugins.
    """

    block_changed = QtCore.Signal(object)
    settings_changed = QtCore.Signal(object, bool)
    recognise_requested = QtCore.Signal()
    stop_requested = QtCore.Signal()
    settings_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the panel without a plugin.

        Args:
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(parent)
        self._form: PluginForm | None = None
        self._reading = False

        self._plugin_box = QtWidgets.QComboBox(self)
        self._plugin_box.setObjectName("ocrPluginBox")
        self._plugin_box.setAccessibleName(self.tr("OCR plugin"))
        self._plugin_box.currentIndexChanged.connect(self._on_plugin_chosen)
        self._problem = QtWidgets.QLabel(self)
        self._problem.setObjectName("ocrProblem")
        self._problem.setTextFormat(Qt.TextFormat.PlainText)
        self._problem.setWordWrap(True)
        self._open_settings = QtWidgets.QPushButton(self.tr("Open plugin settings"))
        self._open_settings.clicked.connect(self.settings_requested)

        self._group = CollapsibleGroupBox(self.tr("Settings"), self)
        self._group.setObjectName("ocrGroupBox")
        self._group_layout = QtWidgets.QVBoxLayout(self._group)
        # The group remembers the children it hid, so the form it holds must not be one.
        self._form_holder = QtWidgets.QWidget(self._group)
        self._form_layout = QtWidgets.QVBoxLayout(self._form_holder)
        self._form_layout.setContentsMargins(0, 0, 0, 0)
        self._group_layout.addWidget(self._form_holder)
        self._replace = QtWidgets.QCheckBox(self.tr("Replace existing text"))
        self._replace.setObjectName("ocrReplaceText")
        self._replace.setToolTip(
            self.tr("Also recognise pages that have text in their source PDF")
        )
        self._replace.toggled.connect(self._on_edited)
        self._group_layout.addWidget(self._replace)
        self._recognise = QtWidgets.QPushButton(self)
        self._recognise.setObjectName("ocrRecognisePage")
        self._recognise.clicked.connect(self._on_button)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for widget in (
            self._plugin_box,
            self._problem,
            self._open_settings,
            self._recognise,
            self._group,
        ):
            layout.addWidget(widget)
        layout.addStretch()
        self.show_block(None, [], None, {}, "")

    def show_block(
        self,
        block: OcrBlock | None,
        plugins: Sequence[tuple[str, str]],
        manifest: Manifest | None,
        settings: Mapping[str, Any],
        problem: str,
    ) -> None:
        """Show the project's choice.

        Args:
            block (OcrBlock | None): The choice, or None for no OCR.
            plugins (Sequence[tuple[str, str]]): Id and name of each plugin that can
                be chosen. The block's own is added when it is not among them.
            manifest (Manifest | None): The chosen plugin's manifest, if readable.
            settings (Mapping[str, Any]): Its settings that differ from their default.
            problem (str): Why the chosen plugin cannot run, or empty.
        """
        entries = [("", self.tr("No OCR")), *plugins]
        if block is not None and block.plugin not in dict(entries):
            entries.append((block.plugin, block.plugin))
        with QSignalBlocker(self._plugin_box):
            self._plugin_box.clear()
            for plugin_id, name in entries:
                self._plugin_box.addItem(name, plugin_id)
            chosen = "" if block is None else block.plugin
            self._plugin_box.setCurrentIndex(self._plugin_box.findData(chosen))
        self._show_form(block, manifest, settings)
        self.show_problem(problem)
        self._recognise.setVisible(block is not None and not problem)
        self.set_reading(False)

    def show_problem(self, problem: str) -> None:
        """Say why the chosen plugin cannot run, or offer to run it.

        Args:
            problem (str): The reason, or empty.
        """
        self._problem.setText(problem)
        self._problem.setVisible(bool(problem))
        self._open_settings.setVisible(bool(problem))
        self._recognise.setVisible(not problem)

    def set_reading(self, reading: bool) -> None:
        """Offer to stop, instead of to start, while a page is being read.

        Args:
            reading (bool): Whether the plugin is working on the shown page.
        """
        self._reading = reading
        self._recognise.setText(
            self.tr("Stop") if reading else self.tr("Recognise this page")
        )
        self._plugin_box.setEnabled(not reading)
        self._group.setEnabled(not reading)

    def _show_form(
        self,
        block: OcrBlock | None,
        manifest: Manifest | None,
        settings: Mapping[str, Any],
    ) -> None:
        if self._form is not None:
            self._form_layout.removeWidget(self._form)
            self._form.hide()
            self._form.deleteLater()
            self._form = None
        self._group.setVisible(block is not None and manifest is not None)
        if block is None or manifest is None:
            return
        self._form = PluginForm(manifest.settings, settings, self._form_holder)
        self._form.changed.connect(self._on_edited)
        self._form_layout.addWidget(self._form)
        with QSignalBlocker(self._replace):
            self._replace.setChecked(block.replace_text)

    def _on_plugin_chosen(self) -> None:
        plugin_id = self._plugin_box.currentData()
        self.block_changed.emit(OcrBlock(plugin=plugin_id) if plugin_id else None)

    def _on_edited(self) -> None:
        if self._form is not None:
            self.settings_changed.emit(self._form.values(), self._replace.isChecked())

    def _on_button(self) -> None:
        if self._reading:
            self.stop_requested.emit()
        else:
            self.recognise_requested.emit()
