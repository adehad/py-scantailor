"""Options of a plugin step: its settings and the pages it runs on."""

from collections.abc import Mapping, Sequence
from typing import Any

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt
from scantailor_plugin.settings import Setting

from scantailor.app.ui.icons import IconLabel
from scantailor.app.ui.options_widgets.plugin_form import PluginForm
from scantailor.app.ui.theme.stylesheet import SPACE_S
from scantailor.app.ui.widgets.collapsible_group_box import CollapsibleGroupBox


class StepOptions(QtWidgets.QWidget):
    """Changes the settings and pages of one step, and runs or removes it.

    Signals:
        settings_changed: The user changed a setting. Args: values (dict[str, Any]),
            those that differ from their default.
        run_requested: The user wants the step to run on the selected pages.
        stop_requested: The user wants that to stop.
        pages_requested: The user wants to choose the step's pages.
        remove_requested: The user removes the step.
        plugins_requested: The user wants to see the added plugins.
    """

    settings_changed = QtCore.Signal(object)
    run_requested = QtCore.Signal()
    stop_requested = QtCore.Signal()
    pages_requested = QtCore.Signal()
    remove_requested = QtCore.Signal()
    plugins_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the panel without settings.

        Args:
            parent (QtWidgets.QWidget | None): Parent widget.
        """
        super().__init__(parent)
        self._form: PluginForm | None = None
        self._running = False
        self._selected = 1

        self._problem_row = QtWidgets.QWidget(self)
        sign = IconLabel("triangle-alert", tint="warning")
        sign.setAccessibleName(self.tr("Warning"))
        self._problem = QtWidgets.QLabel()
        self._problem.setObjectName("stepProblem")
        self._problem.setTextFormat(Qt.TextFormat.PlainText)
        self._problem.setWordWrap(True)
        self._problem.setProperty("warning", True)
        problem_layout = QtWidgets.QHBoxLayout(self._problem_row)
        problem_layout.setContentsMargins(0, 0, 0, 0)
        problem_layout.setSpacing(SPACE_S)
        problem_layout.addWidget(sign, 0, Qt.AlignmentFlag.AlignTop)
        problem_layout.addWidget(self._problem, 1)
        self._open_plugins = QtWidgets.QPushButton(self.tr("Open plugin settings"))
        self._open_plugins.clicked.connect(self.plugins_requested)
        self._run = QtWidgets.QPushButton(self)
        self._run.setObjectName("runStepOnPage")
        self._run.clicked.connect(self._on_run_button)

        self._pages = QtWidgets.QLabel(self)
        self._pages.setObjectName("stepPages")
        self._pages.setWordWrap(True)
        self._choose = QtWidgets.QPushButton(self.tr("Choose pages..."), self)
        self._choose.setObjectName("chooseStepPages")
        self._choose.clicked.connect(self.pages_requested)
        self._not_used = QtWidgets.QLabel(
            self.tr("This page is not one of them."), self
        )
        self._not_used.setObjectName("pageNotUsed")
        self._not_used.setProperty("textRole", "small")
        self._not_used.setWordWrap(True)
        pages_row = QtWidgets.QHBoxLayout()
        pages_row.addWidget(self._pages, 1)
        pages_row.addWidget(self._choose)

        self._group = CollapsibleGroupBox(self.tr("Settings"), self)
        self._group.setObjectName("stepSettings")
        group_layout = QtWidgets.QVBoxLayout(self._group)
        # The group remembers the children it hid, so the form it holds must not be one.
        self._form_holder = QtWidgets.QWidget(self._group)
        self._form_layout = QtWidgets.QVBoxLayout(self._form_holder)
        self._form_layout.setContentsMargins(0, 0, 0, 0)
        group_layout.addWidget(self._form_holder)

        self._remove = QtWidgets.QPushButton(self.tr("Remove this step"), self)
        self._remove.setObjectName("removeStep")
        self._remove.clicked.connect(self.remove_requested)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._problem_row)
        layout.addWidget(self._open_plugins)
        layout.addWidget(self._run)
        layout.addLayout(pages_row)
        layout.addWidget(self._not_used)
        layout.addWidget(self._group)
        layout.addWidget(self._remove)
        layout.addStretch()

    def show_step(
        self,
        fields: Sequence[Setting],
        values: Mapping[str, Any],
        problem: str,
        can_run: bool,
    ) -> None:
        """Show another step, or the same one after a change elsewhere.

        Args:
            fields (Sequence[Setting]): What can be set, none when that is not known.
            values (Mapping[str, Any]): Settings that differ from their default.
            problem (str): Why the plugin does not work, or empty.
            can_run (bool): Whether to offer to run it.
        """
        if self._form is not None:
            self._form_layout.removeWidget(self._form)
            self._form.hide()
            self._form.deleteLater()
            self._form = None
        self._group.setVisible(bool(fields))
        if fields:
            self._form = PluginForm(fields, values, self._form_holder)
            self._form.changed.connect(self.settings_changed)
            self._form_layout.addWidget(self._form)
        self._problem.setText(problem)
        self._problem_row.setVisible(bool(problem))
        self._open_plugins.setVisible(bool(problem))
        self._run.setVisible(can_run)

    def set_pages(
        self, used: int | None, total: int, waiting: int, page_is_used: bool
    ) -> None:
        """Say which pages the step runs on.

        Args:
            used (int | None): How many, or None when it is not limited.
            total (int): How many pages the project has.
            waiting (int): On how many of its pages it has yet to run.
            page_is_used (bool): Whether the shown page is one of them.
        """
        text = (
            self.tr("All pages")
            if used is None
            else self.tr("{count} of {total} pages").format(count=used, total=total)
        )
        if waiting:
            text = self.tr("{pages}, {count} not run yet").format(
                pages=text, count=waiting
            )
        self._pages.setText(text)
        self._not_used.setVisible(not page_is_used)

    def set_selected(self, count: int) -> None:
        """Say on how many pages the button runs the step.

        Args:
            count (int): How many pages are selected.
        """
        self._selected = count
        self._update_run()

    def set_running(self, running: bool) -> None:
        """Offer to stop, instead of to start, while the plugin runs.

        Args:
            running (bool): Whether it is working.
        """
        self._running = running
        self._update_run()
        self._choose.setEnabled(not running)
        self._group.setEnabled(not running)
        self._remove.setEnabled(not running)

    def _update_run(self) -> None:
        if self._running:
            text = self.tr("Stop")
        elif self._selected > 1:
            text = self.tr("Run on {count} selected pages").format(count=self._selected)
        else:
            text = self.tr("Run on this page")
        self._run.setText(text)

    def _on_run_button(self) -> None:
        if self._running:
            self.stop_requested.emit()
        else:
            self.run_requested.emit()
