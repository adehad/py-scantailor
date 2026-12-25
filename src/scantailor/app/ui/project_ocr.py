"""The open project's OCR: which plugin it uses, its running job and its words."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from loguru import logger
from PySide6 import QtCore
from scantailor_plugin import Line, PluginError
from scantailor_plugin.manifest import Manifest
from scantailor_plugin.settings import check_settings

from scantailor.app.ui.pdf_worker import PdfJob
from scantailor.core.models import PageId
from scantailor.core.plugins.ocr_cache import OcrCache
from scantailor.core.plugins.ocr_runner import OcrProgress, OcrResult, OcrRunner
from scantailor.core.plugins.ocr_text import recognise_pages
from scantailor.core.plugins.registry import PluginRegistry, RegisteredPlugin
from scantailor.core.project import OcrBlock, Project


class ProjectOcr(QtCore.QObject):
    """Runs the project's OCR plugin in the background and finds saved words.

    Signals:
        progress: A page was read or the plugin is starting. Args: OcrProgress.
        finished: The job ended or was stopped. Args: OcrResult.
        failed: The plugin could not run. Args: message (str).
    """

    progress = QtCore.Signal(object)
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    _reported = QtCore.Signal(object)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        """Create it without a project.

        Args:
            parent (QtCore.QObject | None): Parent object.
        """
        super().__init__(parent)
        self._project: Project | None = None
        self._notes: dict[Path, str] = {}
        self._files: list[Path] = []
        self._runner: OcrRunner | None = None
        self._job = PdfJob(self)
        self._job.finished.connect(self._on_job_finished)
        self._job.failed.connect(self._on_job_failed)
        # Emitted on the job's thread.
        self._reported.connect(
            self._on_reported, QtCore.Qt.ConnectionType.QueuedConnection
        )

    @property
    def block(self) -> OcrBlock | None:
        """The project's choice, or None when it has no OCR."""
        return None if self._project is None else self._project.ocr_block

    @property
    def is_running(self) -> bool:
        """Whether the plugin is working."""
        return self._job.is_running

    def set_project(self, project: Project | None) -> None:
        """Work for another project.

        Args:
            project (Project | None): The project, or None when none is open.
        """
        self._project = project
        self._notes = {}

    def set_block(self, block: OcrBlock | None) -> None:
        """Change the project's choice.

        Args:
            block (OcrBlock | None): The new choice, or None for no OCR.
        """
        assert self._project is not None
        self._project.ocr_block = block
        self._notes = {}

    def settings(self) -> dict[str, Any]:
        """Return the project's settings with the paths of this computer.

        Raises:
            PluginError: When the plugin is not installed or its manifest cannot be
                read.
        """
        assert self.block is not None
        plugin = PluginRegistry.load().find(self.block.plugin)
        return plugin.settings_for(self.block.settings)

    def change_settings(self, values: Mapping[str, Any], replace_text: bool) -> None:
        """Store settings in the project, and paths on this computer.

        Args:
            values (Mapping[str, Any]): Settings that differ from their default.
            replace_text (bool): Also recognise pages that have source text.

        Raises:
            PluginError: When the plugin's manifest or the list of plugins cannot be
                read.
            OSError: When the paths cannot be saved.
        """
        assert self.block is not None
        plugin = PluginRegistry.load().find(self.block.plugin)
        shared, paths = plugin.split_settings(values)
        if paths != plugin.paths:
            with PluginRegistry.changing() as registry:
                registry.set_paths(plugin.id, paths)
        self.set_block(
            OcrBlock(plugin=plugin.id, settings=shared, replace_text=replace_text)
        )

    def choices(self) -> list[tuple[str, str]]:
        """List the plugins the user has enabled.

        Returns:
            list[tuple[str, str]]: Id and name of each.
        """
        try:
            plugins = PluginRegistry.load().plugins
        except PluginError as error:
            logger.warning("No plugins: {}", error)
            return []
        return [(p.id, _name_of(p)) for p in plugins if p.enabled]

    def name(self) -> str:
        """Return the chosen plugin's name, or its id when that is not known."""
        assert self.block is not None
        manifest = self.manifest()
        return self.block.plugin if manifest is None else manifest.name

    def manifest(self) -> Manifest | None:
        """Return the chosen plugin's manifest, or None when it cannot be read."""
        assert self.block is not None
        try:
            return PluginRegistry.load().find(self.block.plugin).manifest()
        except PluginError:
            return None

    def problem(self) -> str:
        """Say why the chosen plugin cannot run, or return an empty text."""
        assert self.block is not None
        plugin_id = self.block.plugin
        try:
            plugins = {plugin.id: plugin for plugin in PluginRegistry.load().plugins}
            if plugin_id not in plugins:
                text = self.tr("The plugin {plugin} is not installed.")
                return text.format(plugin=plugin_id)
            if not plugins[plugin_id].enabled:
                text = self.tr("The plugin {plugin} is turned off.")
                return text.format(plugin=plugin_id)
            plugin = plugins[plugin_id]
            check_settings(
                plugin.manifest().settings, plugin.settings_for(self.block.settings)
            )
        except PluginError as error:
            return str(error)
        return ""

    def runner(self) -> OcrRunner:
        """Prepare the chosen plugin.

        Returns:
            OcrRunner: Ready to read pages.

        Raises:
            PluginError: When the plugin cannot run.
        """
        assert self._project is not None and self.block is not None
        plugin = PluginRegistry.load().find_enabled(self.block.plugin)
        settings = plugin.settings_for(self.block.settings)
        return OcrRunner(plugin, settings, self._project.output_directory)

    def start(self, files: Mapping[PageId, Path]) -> None:
        """Read pages in the background, leaving those with source text alone.

        Args:
            files (Mapping[PageId, pathlib.Path]): The output file of each page.

        Raises:
            PluginError: When the plugin cannot run.
        """
        project, block, runner = self._project, self.block, self.runner()
        assert project is not None and block is not None

        def work(_report: object, _cancel: object) -> OcrResult | PluginError:
            try:
                return recognise_pages(
                    project, files, block, runner, self._reported.emit
                )
            except PluginError as error:
                return error

        self._job.start(work)
        self._runner, self._files = runner, list(files.values())
        for file in self._files:
            self._notes.pop(file, None)

    def stop(self) -> None:
        """End the plugin; ``finished`` follows."""
        if self._runner is not None:
            self._runner.cancel()

    def stop_and_wait(self) -> None:
        """End the plugin and deliver ``finished`` before returning."""
        self.stop()
        self._job.wait()

    def lines_of(self, file: Path) -> list[Line] | None:
        """Look up the words found on a page.

        Args:
            file (pathlib.Path): The page's output file.

        Returns:
            list[Line] | None: The lines, or None when the page was not read with
                the current settings.
        """
        assert self._project is not None and self.block is not None
        manifest = self.manifest()
        if manifest is None:
            return None
        try:
            settings = check_settings(manifest.settings, self.settings())
        except PluginError:
            return None
        return OcrCache(self._project.output_directory, manifest, settings).find(file)

    def note_of(self, file: Path) -> str:
        """Say why a page has no words.

        Args:
            file (pathlib.Path): The page's output file.

        Returns:
            str: A sentence for the user.
        """
        return self._notes.get(file) or self.tr("This page has not been recognised.")

    def _on_reported(self, progress: OcrProgress) -> None:
        if self.is_running:
            self.progress.emit(progress)

    def _on_job_finished(self, outcome: OcrResult | PluginError) -> None:
        self._runner = None
        if isinstance(outcome, PluginError):
            self.failed.emit(str(outcome))
            return
        for file, error in outcome.failed.items():
            self._notes[file] = self.tr("No text: {error}").format(error=error)
        if not outcome.cancelled:
            for file in self._files:
                if file not in outcome.lines and file not in outcome.failed:
                    self._notes[file] = self.tr(
                        "This page keeps the text of its source PDF."
                    )
        self.finished.emit(outcome)

    def _on_job_failed(self, message: str) -> None:
        self._runner = None
        self.failed.emit(message)


def _name_of(plugin: RegisteredPlugin) -> str:
    try:
        return plugin.manifest().name
    except PluginError:
        return plugin.id
