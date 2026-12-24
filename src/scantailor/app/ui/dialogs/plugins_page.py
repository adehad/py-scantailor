"""The Plugins page of the Settings dialog."""

import re
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QSignalBlocker, Qt
from scantailor_plugin import PluginError
from scantailor_plugin.check import CheckReport, Finding

from scantailor.app.ui.pdf_worker import PdfJob
from scantailor.core.plugins.checking import check_plugin
from scantailor.core.plugins.environments import (
    ApplicationEnvironment,
    Environment,
    PythonEnvironment,
    Stopper,
    UvEnvironment,
)
from scantailor.core.plugins.registry import PluginRegistry, RegisteredPlugin

_LIST_WIDTH = 190
_COMMAND_LINES = 6
_BREAK_CHANCE = "\u200b"
_PLUGIN_ROLE = Qt.ItemDataRole.UserRole


class AddPluginDialog(QtWidgets.QDialog):
    """Asks for a plugin's folder and the Python that runs it."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the dialog.

        Args:
            parent (QtWidgets.QWidget | None): Owner of the dialog.
        """
        super().__init__(parent)
        self.setWindowTitle(self.tr("Add plugin"))
        self._folder = QtWidgets.QLineEdit(self)
        self._folder.setObjectName("pluginFolder")
        self._folder.textChanged.connect(self._on_folder_changed)
        self._uv = QtWidgets.QRadioButton(self.tr("Let uv install its packages"))
        self._uv.setObjectName("useUv")
        self._uv.setChecked(True)
        self._own = QtWidgets.QRadioButton(self.tr("Use this Python or .venv folder"))
        self._own.setObjectName("usePython")
        self._python = QtWidgets.QLineEdit(self)
        self._python.setObjectName("pythonPath")
        self._python.textChanged.connect(self._update)
        self._application = QtWidgets.QRadioButton(
            self.tr("Use the Python that runs ScanTailor")
        )
        self._application.setObjectName("useApplicationPython")
        self._application.setVisible(not getattr(sys, "frozen", False))
        self._own.toggled.connect(self._update)
        self._buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(self.tr("Plugin folder"), self))
        layout.addLayout(self._path_row(self._folder))
        layout.addWidget(self._uv)
        layout.addWidget(self._own)
        self._python_row = QtWidgets.QWidget(self)
        self._python_row.setLayout(self._path_row(self._python))
        layout.addWidget(self._python_row)
        layout.addWidget(self._application)
        layout.addWidget(self._buttons)
        self._update()

    def folder(self) -> Path:
        """Return the chosen plugin folder."""
        return Path(self._folder.text().strip())

    def environment(self) -> Environment:
        """Return the chosen Python."""
        if self._uv.isChecked():
            return UvEnvironment()
        if self._own.isChecked():
            return PythonEnvironment(path=Path(self._python.text().strip()).absolute())
        return ApplicationEnvironment()

    def _path_row(self, edit: QtWidgets.QLineEdit) -> QtWidgets.QHBoxLayout:
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        browse = QtWidgets.QPushButton(self.tr("Browse..."), self)
        browse.clicked.connect(lambda: self._browse(edit))
        row.addWidget(edit, 1)
        row.addWidget(browse)
        return row

    def _browse(self, edit: QtWidgets.QLineEdit) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.windowTitle(), edit.text()
        )
        if chosen:
            edit.setText(chosen)

    def _on_folder_changed(self) -> None:
        venv = self.folder() / ".venv"
        if self._folder.text().strip() and venv.is_dir():
            self._python.setText(str(venv))
        self._update()

    def _update(self) -> None:
        self._python_row.setEnabled(self._own.isChecked())
        complete = bool(self._folder.text().strip()) and (
            not self._own.isChecked() or bool(self._python.text().strip())
        )
        ok = self._buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        ok.setEnabled(complete)


class PluginsPage(QtWidgets.QWidget):
    """Lists the plugins, and shows, enables and tests the selected one.

    Changes are stored at once, as installing a plugin's packages cannot wait for
    the dialog to close.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the page from the stored plugins.

        Args:
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(parent)
        self._reports: dict[str, CheckReport | str] = {}
        self._stopper = Stopper()
        self._busy_with = ""
        # Adding to a list that cannot be read would replace it.
        self._readable = True
        self._job = PdfJob(self)
        self._job.finished.connect(self._on_job_finished)
        self._job.failed.connect(self._on_job_finished)

        warning = _label(
            self.tr(
                "Plugins have the same access to your files as ScanTailor. "
                "Enable only the ones you trust. Changes on this page apply at once."
            )
        )
        self._list = QtWidgets.QListWidget(self)
        self._list.setObjectName("pluginList")
        self._list.setAccessibleName(self.tr("Plugins"))
        self._list.setMaximumWidth(_LIST_WIDTH)
        self._list.currentRowChanged.connect(self._show_selected)
        add = QtWidgets.QPushButton(self.tr("Add..."), self)
        add.setObjectName("addPlugin")
        add.clicked.connect(self._add)
        self._add_button = add
        self._remove_button = QtWidgets.QPushButton(self.tr("Remove"), self)
        self._remove_button.setObjectName("removePlugin")
        self._remove_button.clicked.connect(self._remove)

        self._title = _label()
        bold = self._title.font()
        bold.setBold(True)
        self._title.setFont(bold)
        self._commands_title = _label(self.tr("Runs these commands:"), small=True)
        self._commands = QtWidgets.QPlainTextEdit(self)
        self._commands.setObjectName("pluginCommands")
        self._commands.setAccessibleName(self.tr("Commands"))
        self._commands.setReadOnly(True)
        # Paths have no spaces to break at.
        self._commands.setWordWrapMode(QtGui.QTextOption.WrapMode.WrapAnywhere)
        self._commands.setFixedHeight(
            _COMMAND_LINES * self._commands.fontMetrics().lineSpacing()
        )
        self._enabled = QtWidgets.QCheckBox(self.tr("Enabled"), self)
        self._enabled.setObjectName("pluginEnabled")
        self._enabled.toggled.connect(self._set_enabled)
        self._test = QtWidgets.QPushButton(self)
        self._test.setObjectName("testPlugin")
        self._test.clicked.connect(self._on_test_button)
        self._status = _label(small=True)
        self._status.setObjectName("pluginStatus")
        self._results = QtWidgets.QWidget(self)
        self._results.setObjectName("pluginResults")
        QtWidgets.QVBoxLayout(self._results).setContentsMargins(0, 0, 0, 0)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(self._remove_button)
        left = QtWidgets.QVBoxLayout()
        left.addWidget(self._list, 1)
        left.addLayout(buttons)
        test_row = QtWidgets.QHBoxLayout()
        test_row.addWidget(self._test)
        test_row.addWidget(self._status, 1)
        self._details = QtWidgets.QWidget()
        right = QtWidgets.QVBoxLayout(self._details)
        right.addWidget(self._title)
        right.addWidget(self._commands_title)
        right.addWidget(self._commands)
        right.addWidget(self._enabled)
        right.addLayout(test_row)
        right.addWidget(self._results)
        right.addStretch()
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._details)
        columns = QtWidgets.QHBoxLayout()
        columns.addLayout(left)
        columns.addWidget(scroll, 1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(warning)
        layout.addLayout(columns, 1)
        self._reload()

    @property
    def is_busy(self) -> bool:
        """Whether packages are being installed or a test is running."""
        return self._job.is_running

    def stop(self) -> None:
        """End a running installation or test and wait for it."""
        self._stopper.stop()
        self._job.wait()

    def _reload(self, select: str = "") -> None:
        """List the stored plugins again.

        Args:
            select (str): Id of the plugin to select, or empty for the first.
        """
        problem = ""
        try:
            plugins = PluginRegistry.load().plugins
        except PluginError as error:
            plugins, problem = [], str(error)
        with QSignalBlocker(self._list):
            self._list.clear()
            for plugin in plugins:
                name, _ = _name_and_version(plugin)
                text = name if plugin.enabled else self.tr("{0} (off)").format(name)
                item = QtWidgets.QListWidgetItem(text, self._list)
                item.setData(_PLUGIN_ROLE, plugin)
                if plugin.id == select:
                    self._list.setCurrentItem(item)
            if plugins and self._list.currentRow() < 0:
                self._list.setCurrentRow(0)
        self._readable = not problem
        self._show_selected()
        if problem:
            self._show_message(problem)

    def _selected(self) -> RegisteredPlugin | None:
        item = self._list.currentItem()
        return None if item is None else item.data(_PLUGIN_ROLE)

    def _show_selected(self) -> None:
        plugin = self._selected()
        for widget in (
            self._commands_title,
            self._commands,
            self._enabled,
            self._test,
            self._status,
        ):
            widget.setVisible(plugin is not None)
        self._remove_button.setEnabled(plugin is not None)
        self._clear_results()
        self._show_busy()
        if plugin is None:
            self._title.setText(self.tr("No plugins added."))
            return
        name, version = _name_and_version(plugin)
        self._title.setText(f"{name} {version}".strip())
        with QSignalBlocker(self._enabled):
            self._enabled.setChecked(plugin.enabled)
        try:
            commands = "\n".join(plugin.commands())
        except PluginError as error:
            commands = str(error)
        self._commands.setPlainText(commands)
        report = self._reports.get(plugin.id)
        if isinstance(report, str):
            self._show_message(report)
        elif report is not None:
            self._show_report(report)

    def _show_busy(self) -> None:
        """Lock the controls while something runs, except the button that stops it."""
        busy = self.is_busy
        self._list.setEnabled(not busy)
        self._add_button.setEnabled(not busy and self._readable)
        self._remove_button.setEnabled(not busy and self._selected() is not None)
        self._enabled.setEnabled(not busy)
        self._test.setText(self.tr("Stop") if busy else self.tr("Test"))
        self._status.setText(
            self._busy_with if busy else self.tr("Testing runs the plugin's code.")
        )

    def _start(
        self, text: str, plugin_id: str, work: Callable[[Stopper], object]
    ) -> None:
        """Run work in the background and show how it ends.

        Args:
            text (str): What to show meanwhile.
            plugin_id (str): The plugin it is about.
            work (Callable[[Stopper], object]): Returns a report, or None for none.
        """
        stopper = self._stopper = Stopper()
        self._busy_with = text
        self._reports.pop(plugin_id, None)

        def run(_report: object, _cancel: object) -> object:
            try:
                return work(stopper)
            except PluginError as error:
                return None if stopper.is_stopped else str(error)

        self._job.start(run)
        self._clear_results()
        self._show_busy()

    def _on_job_finished(self, outcome: CheckReport | str | None) -> None:
        plugin = self._selected()
        if plugin is None:
            return
        if outcome is not None:
            self._reports[plugin.id] = outcome
        self._reload(plugin.id)

    def _set_enabled(self, enabled: bool) -> None:
        plugin = self._selected()
        if plugin is None:
            return

        def store(stopper: Stopper) -> None:
            if enabled:
                PluginRegistry.enable(plugin.id, stopper)
            else:
                with PluginRegistry.changing() as registry:
                    registry.set_enabled(plugin.id, False)

        text = self.tr("Installing packages...") if enabled else self.tr("Saving...")
        self._start(text, plugin.id, store)

    def _on_test_button(self) -> None:
        plugin = self._selected()
        if self.is_busy:
            self._stopper.stop()
        elif plugin is not None:
            self._start(
                self.tr("Testing..."),
                plugin.id,
                lambda stopper: check_plugin(plugin, stopper=stopper),
            )

    def _add(self) -> None:
        dialog = AddPluginDialog(self)
        accepted = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
        folder, environment = dialog.folder(), dialog.environment()
        dialog.deleteLater()
        if not accepted:
            return
        try:
            with PluginRegistry.changing() as registry:
                plugin = registry.add(folder, environment)
        except (PluginError, OSError) as error:
            QtWidgets.QMessageBox.warning(self, self.tr("Add plugin"), str(error))
            return
        self._reload(plugin.id)

    def _remove(self) -> None:
        plugin = self._selected()
        if plugin is None:
            return
        try:
            with PluginRegistry.changing() as registry:
                registry.remove(plugin.id)
        except (PluginError, OSError) as error:
            QtWidgets.QMessageBox.warning(self, self.tr("Remove"), str(error))
            return
        self._reports.pop(plugin.id, None)
        self._reload()

    def _clear_results(self) -> None:
        layout = self._results.layout()
        assert layout is not None
        while (item := layout.takeAt(0)) is not None:
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    def _show_message(self, message: str) -> None:
        layout = self._results.layout()
        assert layout is not None
        layout.addWidget(_label(_breakable(message), status="failed"))

    def _show_report(self, report: CheckReport) -> None:
        layout = self._results.layout()
        assert layout is not None
        table = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(table)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setColumnStretch(1, 1)
        statuses = {
            "passed": self.tr("Passed"),
            "failed": self.tr("Failed"),
            "skipped": self.tr("Skipped"),
        }
        for step in report.steps:
            row = grid.rowCount()
            grid.addWidget(_label(step.name), row, 0)
            grid.addWidget(_label(statuses[step.status], status=step.status), row, 1)
            for finding in step.findings:
                text = _label(_describe(finding), small=True)
                grid.addWidget(text, grid.rowCount(), 0, 1, 2)
        layout.addWidget(table)


def _label(
    text: str = "", *, small: bool = False, status: str = ""
) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    if small:
        label.setProperty("textRole", "small")
    if status:
        label.setProperty("checkStatus", status)
    return label


def _describe(finding: Finding) -> str:
    text = finding.message
    if finding.file is not None:
        line = "" if finding.line is None else f":{finding.line}"
        text = f"{finding.file.name}{line}: {text}"
    return _breakable(text)


def _breakable(text: str) -> str:
    """Let a label wrap inside a path."""
    return re.sub(r"([\\/])", rf"\1{_BREAK_CHANCE}", text)


def _name_and_version(plugin: RegisteredPlugin) -> tuple[str, str]:
    try:
        manifest = plugin.manifest()
    except PluginError:
        return plugin.id, ""
    return manifest.name, manifest.version
