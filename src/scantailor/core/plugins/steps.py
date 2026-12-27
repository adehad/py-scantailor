"""Run a project's plugin steps, in their order, on its output pages."""

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from scantailor_plugin import PluginError

from scantailor.core.debug_images import DebugImages
from scantailor.core.models import PageId
from scantailor.core.plugins.registry import PluginRegistry
from scantailor.core.plugins.runner import StepProgress, StepResult, StepRunner
from scantailor.core.project import PluginStep


class StepsRun:
    """The steps of one batch or export."""

    def __init__(
        self, steps: Sequence[PluginStep], runners: Sequence[StepRunner]
    ) -> None:
        """Take over runners that have not run yet.

        Args:
            steps (Sequence[PluginStep]): The steps, which say their pages.
            runners (Sequence[StepRunner]): One per step.
        """
        self.steps = list(steps)
        self.runners = list(runners)
        self._cancelled = False

    @classmethod
    def prepare(
        cls,
        steps: Sequence[PluginStep],
        output_directory: Path,
        required: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> StepsRun:
        """Look up the plugins of the steps, without starting any.

        Args:
            steps (Sequence[PluginStep]): The steps.
            output_directory (pathlib.Path): The project's output folder.
            required (Mapping[str, Mapping[str, Any]] | None): Settings by plugin
                id that go over those of the steps and must be valid.

        Returns:
            StepsRun: The run.

        Raises:
            PluginError: When a plugin is not installed, not enabled or of a kind
                this version cannot run, or a required setting is not valid.
        """
        registry = PluginRegistry.load()
        required = required or {}
        return cls(
            steps,
            [
                StepRunner(
                    registry.find_enabled(step.plugin),
                    step.settings,
                    output_directory,
                    required.get(step.plugin),
                )
                for step in steps
            ],
        )

    def run(
        self,
        images: Mapping[Path, int],
        on_progress: Callable[[int, StepProgress], None] = lambda *_: None,
        debug: DebugImages | None = None,
    ) -> list[StepResult]:
        """Try each step on some pages, also on those it is not meant for.

        Args:
            images (Mapping[pathlib.Path, int]): Output files, each with the place of
                its page in the project, from 1.
            on_progress (Callable[[int, StepProgress], None]): Called on this thread
                with the number of the step, from 0, and how far it is.
            debug (DebugImages | None): As for ``StepRunner.run``.

        Returns:
            list[StepResult]: One per step. A step that cannot run says so in its
                result and does not stop the others.
        """
        return self._run_each(
            lambda _, runner, report: runner.run(
                list(images), report, debug, numbers=images
            ),
            on_progress,
        )

    def run_book(
        self,
        files: Mapping[PageId, Path | None],
        on_progress: Callable[[int, StepProgress], None] = lambda *_: None,
    ) -> list[StepResult]:
        """Run each step on its own pages of the project.

        A step whose pages all have an output file also writes its files for the
        whole book. It does so before the next step starts, which may read them.

        Args:
            files (Mapping[PageId, pathlib.Path | None]): Every page of the project
                in book order, with its output file or None when it has none.
            on_progress (Callable[[int, StepProgress], None]): As for ``run``.

        Returns:
            list[StepResult]: As for ``run``.
        """
        numbers = {
            file: number
            for number, file in enumerate(files.values(), 1)
            if file is not None
        }

        def run(
            step: PluginStep,
            runner: StepRunner,
            report: Callable[[StepProgress], None],
        ) -> StepResult:
            own = [files[page] for page in step.select(files)]
            images = [file for file in own if file is not None]
            if images and len(images) == len(own):
                return runner.run_book(images, report, numbers)
            return runner.run(images, report, numbers=numbers)

        return self._run_each(run, on_progress)

    def _run_each(
        self,
        run: Callable[
            [PluginStep, StepRunner, Callable[[StepProgress], None]], StepResult
        ],
        on_progress: Callable[[int, StepProgress], None],
    ) -> list[StepResult]:
        return [
            StepResult(cancelled=True)
            if self._cancelled
            else run(step, runner, partial(on_progress, number))
            for number, (step, runner) in enumerate(
                zip(self.steps, self.runners, strict=True)
            )
        ]

    def cancel(self) -> None:
        """End the running step and leave out the others. Safe from any thread."""
        self._cancelled = True
        for runner in self.runners:
            runner.cancel()


def raise_for_problem(results: Sequence[StepResult]) -> None:
    """Refuse to go on without a step that could not run.

    Args:
        results (Sequence[StepResult]): What the steps did.

    Raises:
        PluginError: With the first step's reason.
    """
    for result in results:
        if result.problem:
            raise PluginError(result.problem)
