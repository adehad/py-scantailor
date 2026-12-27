"""The open project's plugin steps: their settings, running jobs and results."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger
from PySide6 import QtCore
from scantailor_plugin import Line, PluginError
from scantailor_plugin.settings import check_settings, find_problems

from scantailor.app.ui.pdf_worker import PdfJob
from scantailor.app.ui.plugin_kinds import effect, short_effect
from scantailor.core.debug_images import DebugImages
from scantailor.core.models import PageId
from scantailor.core.plugins.cache import ResultCache
from scantailor.core.plugins.registry import PluginRegistry, RegisteredPlugin
from scantailor.core.plugins.runner import RUNNABLE_KINDS, StepProgress, StepResult
from scantailor.core.plugins.steps import StepsRun
from scantailor.core.project import PluginStep, Project


@dataclass(frozen=True)
class StepState:
    """What the window shows about one step.

    Attributes:
        name: The plugin's name, or its id when it is not installed.
        detail: What it does, or in a few words why it cannot run.
        problem: Why it cannot run or failed to start, or empty.
        can_run: Whether running it is worth a try. Also true after it failed to
            start, because the user may have mended it since.
        plugin: The plugin, or None when it is not installed.
    """

    name: str
    detail: str
    problem: str = ""
    can_run: bool = True
    plugin: RegisteredPlugin | None = None


@dataclass(frozen=True)
class StepPages:
    """How far a step is with the pages of the project.

    Attributes:
        total: How many pages the project has.
        limited: Whether the step is limited to some of them.
        used: The pages it runs on.
        waiting: Those of them without a result that still applies.
    """

    total: int = 0
    limited: bool = False
    used: frozenset[PageId] = frozenset()
    waiting: frozenset[PageId] = frozenset()


class ProjectSteps(QtCore.QObject):
    """Changes the project's plugin steps and runs them in the background.

    Steps are named by their place in the project's list, from 0.

    Signals:
        changed: The list of steps or a setting changed.
        progress: A page was read or a plugin is starting. Args: the number of the
            step in this run (int), StepProgress.
        finished: The run ended or was stopped. Args: list[StepResult], one per step.
    """

    changed = QtCore.Signal()
    progress = QtCore.Signal(int, object)
    finished = QtCore.Signal(object)
    _reported = QtCore.Signal(int, object)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        """Create it without a project.

        Args:
            parent (QtCore.QObject | None): Parent object.
        """
        super().__init__(parent)
        self._project: Project | None = None
        # Why a page has no result, by plugin id and output file.
        self._notes: dict[tuple[str, Path], str] = {}
        # Why a plugin could not start the last time, by its id.
        self._failures: dict[str, str] = {}
        self._run: StepsRun | None = None
        self._job = PdfJob(self)
        self._job.finished.connect(self._on_job_finished)
        self._job.failed.connect(self._on_job_failed)
        # Emitted on the job's thread.
        self._reported.connect(
            self._on_reported, QtCore.Qt.ConnectionType.QueuedConnection
        )

    @property
    def steps(self) -> list[PluginStep]:
        """The project's steps, none when no project is open."""
        return [] if self._project is None else self._project.plugin_steps

    @property
    def is_running(self) -> bool:
        """Whether a plugin is working."""
        return self._job.is_running

    def set_project(self, project: Project | None) -> None:
        """Work for another project.

        Args:
            project (Project | None): The project, or None when none is open.
        """
        self._project = project
        self._notes = {}
        self._failures = {}

    def forget_failures(self) -> None:
        """Stop warning of plugins that failed to start, after a change to them."""
        self._failures = {}

    def add(self, plugin_id: str) -> int:
        """Add a step at the end.

        Args:
            plugin_id (str): The plugin's id.

        Returns:
            int: The new step.
        """
        self._set_steps([*self.steps, PluginStep(plugin=plugin_id)])
        return len(self.steps) - 1

    def remove(self, step: int) -> None:
        """Take a step out of the project.

        Args:
            step (int): The step.
        """
        self._set_steps([s for n, s in enumerate(self.steps) if n != step])

    def move(self, step: int, place: int) -> None:
        """Move a step.

        Args:
            step (int): The step.
            place (int): Its new place.
        """
        steps = list(self.steps)
        steps.insert(place, steps.pop(step))
        self._set_steps(steps)

    def set_pages(self, step: int, pages: Sequence[PageId] | None) -> None:
        """Limit a step to some pages.

        Args:
            step (int): The step.
            pages (Sequence[PageId] | None): The pages, or None for all.
        """
        limit = None if pages is None else list(pages)
        self._replace(step, self.steps[step].model_copy(update={"pages": limit}))

    def uses(self, step: int, page: PageId) -> bool:
        """Whether a step runs on a page.

        Args:
            step (int): The step.
            page (PageId): The page.

        Returns:
            bool: False when the step is limited to others.
        """
        return bool(self.steps[step].select([page]))

    def pages_of(self, step: int, files: Mapping[PageId, Path]) -> StepPages:
        """Find the pages a step runs on and those it still has to run on.

        Args:
            step (int): The step.
            files (Mapping[PageId, pathlib.Path]): Every page of the project, with
                the place of its output file.

        Returns:
            StepPages: The pages.
        """
        chosen = self.steps[step]
        used = chosen.select(files)
        cache = self._cache_of(step)
        done = set() if cache is None else cache.select_done(files[p] for p in used)
        return StepPages(
            total=len(files),
            limited=chosen.pages is not None,
            used=frozenset(used),
            waiting=frozenset(page for page in used if files[page] not in done),
        )

    def _replace(self, step: int, new: PluginStep) -> None:
        self._set_steps([*self.steps[:step], new, *self.steps[step + 1 :]])

    def _set_steps(self, steps: list[PluginStep]) -> None:
        assert self._project is not None
        self._project.plugin_steps = steps
        self.changed.emit()

    def change_settings(self, step: int, values: Mapping[str, Any]) -> None:
        """Store settings in the project, and paths on this computer.

        Args:
            step (int): The step.
            values (Mapping[str, Any]): Settings that differ from their default.

        Raises:
            PluginError: When the plugin or the list of plugins cannot be read.
            OSError: When the paths cannot be saved.
        """
        old = self.steps[step]
        plugin = PluginRegistry.load().find(old.plugin)
        shared, paths = plugin.split_settings(values)
        # Another version of the plugin may still use what this one does not accept.
        foreign = find_problems(plugin.settings, old.settings)
        shared = {name: old.settings[name] for name in foreign} | shared
        if paths != plugin.paths:
            with PluginRegistry.changing() as registry:
                registry.set_paths(plugin.id, paths)
        self._notes = {k: v for k, v in self._notes.items() if k[0] != old.plugin}
        self._failures.pop(old.plugin, None)
        self._replace(step, old.model_copy(update={"settings": shared}))

    def states(self) -> list[StepState]:
        """Say for every step what it is and whether it can run."""
        try:
            registry = PluginRegistry.load()
        except PluginError as error:
            short = self.tr("Cannot run")
            return [StepState(s.plugin, short, str(error), False) for s in self.steps]
        return [self._state_of(step, registry) for step in self.steps]

    def _state_of(self, step: PluginStep, registry: PluginRegistry) -> StepState:
        try:
            plugin = registry.find(step.plugin)
        except PluginError:
            text = self.tr("The plugin {plugin} is not installed.")
            problem = text.format(plugin=step.plugin)
            return StepState(step.plugin, self.tr("Not installed"), problem, False)
        if not plugin.enabled or plugin.manifest is None:
            text = self.tr("The plugin {plugin} is turned off.")
            problem = text.format(plugin=plugin.name)
            return StepState(plugin.name, self.tr("Turned off"), problem, False, plugin)
        kind = plugin.manifest.kind
        if kind not in RUNNABLE_KINDS:
            return StepState(
                plugin.name, short_effect(kind), effect(kind), False, plugin
            )
        if failure := self._failures.get(plugin.id):
            return StepState(
                plugin.name, self.tr("Failed to start"), failure, True, plugin
            )
        return StepState(plugin.name, short_effect(kind), plugin=plugin)

    def problem_of(self, count: int) -> str:
        """Say why one of the first steps cannot run.

        Args:
            count (int): How many steps, from the first, are to run.

        Returns:
            str: The first problem, or empty.
        """
        if not count:
            return ""
        for state in self.states()[:count]:
            if not state.can_run:
                return state.problem
        try:
            self.prepare(self.steps[:count])
        except PluginError as error:
            return str(error)
        return ""

    def prepare(self, steps: Sequence[PluginStep]) -> StepsRun:
        """Look up the plugins of some steps, without starting any.

        Args:
            steps (Sequence[PluginStep]): The steps.

        Returns:
            StepsRun: Ready to read pages.

        Raises:
            PluginError: When one of them cannot run.
        """
        assert self._project is not None
        return StepsRun.prepare(steps, self._project.output_directory)

    def start(
        self, steps: Sequence[PluginStep], files: Mapping[PageId, Path | None]
    ) -> None:
        """Run steps in the background, each on its own pages of the project.

        Args:
            steps (Sequence[PluginStep]): The steps, in their order.
            files (Mapping[PageId, pathlib.Path | None]): As for
                ``StepsRun.run_book``.

        Raises:
            PluginError: When one of them cannot run.
        """
        run = self.prepare(steps)
        written = [file for file in files.values() if file is not None]
        self._start(run, lambda: run.run_book(files, self._reported.emit), written)

    def try_out(
        self, step: int, files: Mapping[Path, int], debug: DebugImages | None = None
    ) -> None:
        """Run one step in the background on any pages, also on those it does not use.

        Args:
            step (int): The step.
            files (Mapping[pathlib.Path, int]): As for ``StepsRun.run``.
            debug (DebugImages | None): As for ``StepRunner.run``.

        Raises:
            PluginError: When it cannot run.
        """
        run = self.prepare([self.steps[step]])
        self._start(
            run, lambda: run.run(files, self._reported.emit, debug), list(files)
        )

    def _start(
        self, run: StepsRun, work: Callable[[], object], files: Sequence[Path]
    ) -> None:
        self._job.start(lambda *_: work())
        self._run = run
        for runner in run.runners:
            self._failures.pop(runner.plugin.id, None)
            for file in files:
                self._notes.pop((runner.plugin.id, file), None)

    def stop(self) -> None:
        """End the plugins; ``finished`` follows."""
        if self._run is not None:
            self._run.cancel()

    def stop_and_wait(self) -> None:
        """End the plugins and deliver ``finished`` before returning."""
        self.stop()
        self._job.wait()

    def lines_of(self, step: int, file: Path) -> list[Line] | None:
        """Look up the words a step found on a page.

        Args:
            step (int): The step.
            file (pathlib.Path): The page's output file.

        Returns:
            list[Line] | None: The lines, or None when the page was not read with
                the current settings.
        """
        cache = self._cache_of(step)
        return None if cache is None else cache.find(file)

    def _cache_of(self, step: int) -> ResultCache | None:
        """Open the saved results of a step, or return None when it cannot run."""
        assert self._project is not None
        chosen = self.steps[step]
        try:
            plugin = PluginRegistry.load().find_enabled(chosen.plugin)
            settings = check_settings(
                plugin.settings, plugin.settings_for(chosen.settings)
            )
        except PluginError:
            return None
        if plugin.manifest is None:
            return None
        folder = self._project.output_directory
        return ResultCache(folder, plugin.folder, plugin.manifest, settings)

    def note_of(self, step: int, page: PageId, file: Path) -> str:
        """Say why a page has no result.

        Args:
            step (int): The step.
            page (PageId): The page.
            file (pathlib.Path): Its output file.

        Returns:
            str: A sentence for the user.
        """
        if note := self._notes.get((self.steps[step].plugin, file)):
            return note
        state = self.states()[step]
        if not state.can_run:
            return state.problem
        if not self.uses(step, page):
            return self.tr("This step does not use this page.")
        return self.tr("The plugin has not run on this page.")

    def _on_reported(self, number: int, progress: StepProgress) -> None:
        if self.is_running:
            self.progress.emit(number, progress)

    def _on_job_finished(self, results: list[StepResult]) -> None:
        run, self._run = self._run, None
        assert run is not None
        for runner, result in zip(run.runners, results, strict=True):
            if result.problem:
                self._failures[runner.plugin.id] = result.problem
            for file, error in result.failed.items():
                note = self.tr("The plugin failed: {error}").format(error=error)
                self._notes[runner.plugin.id, file] = note
        self.finished.emit(results)

    def _on_job_failed(self, message: str) -> None:
        logger.error("The plugins stopped unexpectedly: {}", message)
        run, self._run = self._run, None
        count = 0 if run is None else len(run.runners)
        self.finished.emit([StepResult(problem=message) for _ in range(count)])
