"""The options and page view shown while a plugin step is selected."""

from pathlib import Path
from typing import Any

from loguru import logger
from PySide6 import QtCore, QtWidgets
from scantailor_plugin import PluginError

from scantailor.app.ui.image_views.words import WordsPageView
from scantailor.app.ui.options_widgets.plugin_step import StepOptions
from scantailor.app.ui.project_steps import ProjectSteps, StepPages
from scantailor.core.models import PageId
from scantailor.core.plugins.runner import StepProgress


class StepPanels(QtCore.QObject):
    """Shows one step of the project and what it found on the current page.

    Signals:
        run_requested: The user wants the step to run on the selected pages.
    """

    run_requested = QtCore.Signal()

    def __init__(
        self, steps: ProjectSteps, step: int, parent: QtWidgets.QWidget
    ) -> None:
        """Build both widgets.

        Args:
            steps (ProjectSteps): The open project's steps.
            step (int): The one to show.
            parent (QtWidgets.QWidget): The window.
        """
        super().__init__(parent)
        self._steps = steps
        self.step = step
        self.options = StepOptions(parent)
        self.view = WordsPageView(parent)
        self.pages = StepPages()
        self._page: PageId | None = None
        self._file: Path | None = None
        self.options.settings_changed.connect(self._on_settings_changed)
        self.options.run_requested.connect(self.run_requested)
        self.options.stop_requested.connect(steps.stop)
        steps.progress.connect(self._on_progress)
        self.show_step()

    def show_step(self) -> None:
        """Show the step's settings and whether it can run."""
        state = self._steps.states()[self.step]
        chosen = self._steps.steps[self.step].settings
        plugin = state.plugin
        self.options.show_step(
            [] if plugin is None else plugin.settings,
            {} if plugin is None else plugin.settings_for(chosen),
            state.problem,
            state.can_run,
        )
        self.options.set_running(self._steps.is_running)

    def show_pages(self, pages: StepPages) -> None:
        """Say which pages the step runs on and how many are left.

        Args:
            pages (StepPages): The pages, kept in ``pages``.
        """
        self.pages = pages
        used = len(pages.used) if pages.limited else None
        shown_is_used = self._page is None or self._page in pages.used
        self.options.set_pages(used, pages.total, len(pages.waiting), shown_is_used)

    def show_page(self, page: PageId | None, file: Path | None) -> None:
        """Show an output page.

        Args:
            page (PageId | None): The page, or None when the project has none.
            file (pathlib.Path | None): The page's output file, or None while the
                page has none.
        """
        self._page, self._file = page, file
        self.view.show_page(file)
        self.show_pages(self.pages)
        self.show_result()

    def show_result(self) -> None:
        """Show what was found on the page, or why there is nothing."""
        self.options.set_running(self._steps.is_running)
        if self._page is None or self._file is None:
            self.view.show_note(
                self.tr("This page has no output yet. Start the batch to make it.")
            )
        elif (lines := self._steps.lines_of(self.step, self._file)) is None:
            self.view.show_note(self._steps.note_of(self.step, self._page, self._file))
        elif not lines:
            self.view.show_note(self.tr("The plugin found no words on this page."))
        else:
            self.view.show_lines(lines)

    def _on_settings_changed(self, values: dict[str, Any]) -> None:
        try:
            self._steps.change_settings(self.step, values)
        except (PluginError, OSError) as error:
            logger.warning("Cannot store the plugin's settings: {}", error)
            self.show_step()
            return
        self.show_result()

    def _on_progress(self, _number: int, progress: StepProgress) -> None:
        if progress.starting:
            name = self._steps.states()[self.step].name
            self.view.show_note(self.tr("Starting {plugin}").format(plugin=name))
        elif progress.image is not None and progress.image == self._file:
            self.show_result()
