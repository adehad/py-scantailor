"""The plugin steps of one ``run`` or ``export pdf`` command."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

from loguru import logger
from scantailor_plugin.settings import find_problems, parse_settings

from scantailor.cli.errors import CliError, ExitCode
from scantailor.cli.plugin_choice import PluginChoice
from scantailor.cli.reports import StepReport
from scantailor.core.models import PageId
from scantailor.core.plugins.document import DocumentResult
from scantailor.core.plugins.registry import PluginRegistry
from scantailor.core.plugins.runner import StepProgress, StepResult
from scantailor.core.plugins.steps import StepsRun
from scantailor.core.project import PluginStep, Project

_HINT_FOR_UNKNOWN = (
    ". If the plugin changed since it was enabled, run: "
    "scantailor-cli plugins enable {}"
)


class CommandSteps:
    """Plugins that are ready to run on a project's output pages."""

    def __init__(self, steps: StepsRun) -> None:
        """Take over steps that have not run yet.

        Args:
            steps (StepsRun): The steps.
        """
        self._steps = steps

    @classmethod
    def prepare(
        cls, project: Project, output_directory: Path, choice: PluginChoice
    ) -> Self:
        """Look up the plugins and check the settings of the command line.

        Args:
            project (Project): The project, which is not changed.
            output_directory (pathlib.Path): Folder of the output pages.
            choice (PluginChoice): What the command line says.

        Returns:
            CommandSteps: The steps.

        Raises:
            CliError: With ExitCode.USAGE when a setting is not valid, or names a
                plugin that is not among the steps.
            PluginError: When a plugin is not installed, not enabled or cannot run.
        """
        steps = _steps_of(project, choice)
        values = _read_files(choice.files)
        assignments = _split_assignments(choice.assignments)
        ids = [step.plugin for step in steps]
        for plugin_id in [*values, *assignments]:
            if plugin_id not in ids:
                raise CliError(
                    ExitCode.USAGE,
                    f"there is a setting for {plugin_id!r}, which is not one of the "
                    f"plugins of this command. Add --plugin {plugin_id}",
                )
        registry = PluginRegistry.load()
        required: dict[str, dict[str, Any]] = {}
        for plugin_id in ids:
            fields = registry.find_enabled(plugin_id).settings
            typed = parse_settings(fields, assignments.get(plugin_id, []))
            required[plugin_id] = values.get(plugin_id, {}) | typed
            known = {field.name for field in fields}
            for name, problem in find_problems(fields, required[plugin_id]).items():
                hint = "" if name in known else _HINT_FOR_UNKNOWN.format(plugin_id)
                raise CliError(ExitCode.USAGE, f"{plugin_id}: {problem}{hint}")
        return cls(StepsRun.prepare(steps, output_directory, required))

    def run(self, files: Mapping[PageId, Path | None]) -> list[StepResult]:
        """Run each step on its own pages and save what it finds for an export.

        Args:
            files (Mapping[PageId, pathlib.Path | None]): As for
                ``StepsRun.run_book``.

        Returns:
            list[StepResult]: What each step did.
        """
        return self._steps.run_book(files, self._log_progress)

    def _log_progress(self, number: int, progress: StepProgress) -> None:
        logger.info(progress.describe(self._steps.runners[number].plugin.name))

    def report(
        self, files: Mapping[PageId, Path | None], results: Sequence[StepResult]
    ) -> list[StepReport]:
        """Describe what the steps did.

        Args:
            files (Mapping[PageId, pathlib.Path | None]): What ``run`` was given.
            results (Sequence[StepResult]): What ``run`` returned.

        Returns:
            list[StepReport]: One per step.
        """
        reports = []
        for step, result in zip(self._steps.steps, results, strict=True):
            document = result.document or DocumentResult()
            reports.append(
                StepReport(
                    plugin=step.plugin,
                    limited_to=None if step.pages is None else len(step.select(files)),
                    pages=len(result.lines) - len(result.empty),
                    empty=[image.name for image in result.empty],
                    failed={file.name: error for file, error in result.failed.items()},
                    files=[file.as_posix() for file in document.written],
                    kept_files={
                        kept.as_posix(): new.as_posix()
                        for kept, new in document.kept.items()
                    },
                    files_error=document.error,
                    problem=result.problem,
                )
            )
        return reports


def _steps_of(project: Project, choice: PluginChoice) -> list[PluginStep]:
    if choice.no_plugins:
        return []
    if not choice.plugins:
        return project.plugin_steps
    if len(set(choice.plugins)) < len(choice.plugins):
        raise CliError(ExitCode.USAGE, "--plugin names the same plugin twice")
    saved = {step.plugin: step for step in project.plugin_steps}
    registry = PluginRegistry.load()
    ids = [registry.find_enabled(name).id for name in choice.plugins]
    return [saved.get(each) or PluginStep(plugin=each) for each in ids]


def _split_assignments(assignments: Sequence[str]) -> Mapping[str, list[str]]:
    """Sort ID.NAME=VALUE texts by plugin, as NAME=VALUE."""
    split: dict[str, list[str]] = {}
    for assignment in assignments:
        target, equals, value = assignment.partition("=")
        plugin_id, dot, name = target.partition(".")
        if not (equals and dot and name):
            raise CliError(
                ExitCode.USAGE, f"{assignment!r} is not of the form ID.NAME=VALUE"
            )
        split.setdefault(plugin_id, []).append(f"{name}={value}")
    return split


def _read_files(files: Sequence[str]) -> dict[str, dict[str, Any]]:
    values: dict[str, dict[str, Any]] = {}
    for text in files:
        plugin_id, equals, name = text.partition("=")
        if not (equals and name):
            raise CliError(ExitCode.USAGE, f"{text!r} is not of the form ID=FILE.json")
        try:
            found = json.loads(Path(name).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise CliError(ExitCode.USAGE, f"cannot read {name}: {error}") from error
        if not isinstance(found, dict):
            raise CliError(ExitCode.USAGE, f"{name} must hold one JSON object")
        values[plugin_id] = values.get(plugin_id, {}) | found
    return values
