"""The commands that manage plugins."""

from argparse import Namespace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_serializer
from scantailor_plugin import PluginError
from scantailor_plugin.check import StepReport

from scantailor.cli.errors import CliError, ExitCode
from scantailor.cli.reports import Report, absolute
from scantailor.core.plugins.checking import check_plugin, draw_words
from scantailor.core.plugins.environments import (
    ApplicationEnvironment,
    Environment,
    PythonEnvironment,
    UvEnvironment,
)
from scantailor.core.plugins.registry import PluginRegistry, RegisteredPlugin


class PluginStatus(BaseModel):
    """A plugin the user has added.

    Args:
        id (str): What the commands call it.
        plugin (RegisteredPlugin): The plugin as it is stored, without the values of
            its path settings.
        commands (list[str]): What ScanTailor runs for it.
        problem (str | None): Why it cannot run, when it cannot.
    """

    id: str
    plugin: RegisteredPlugin
    commands: list[str] = Field(default_factory=list)
    problem: str | None = None

    @field_serializer("plugin")
    def _without_paths(self, plugin: RegisteredPlugin) -> dict[str, Any]:
        return plugin.model_dump(mode="json", exclude={"paths"})


class PluginsReport(Report):
    """Outcome of every ``plugins`` command but ``check``.

    Args:
        plugins (list[PluginStatus]): Every added plugin.
    """

    plugins: list[PluginStatus]


class PluginCheckReport(Report):
    """Outcome of ``plugins check``.

    Args:
        passed (bool): Whether every step passed.
        steps (list[StepReport]): The steps in order, with what they found.
        page_words (int | None): Words found on the image given with ``--page``.
        page_image (str | None): The copy of that image with the words marked.
    """

    passed: bool
    steps: list[StepReport]
    page_words: int | None = None
    page_image: str | None = None

    @property
    def exit_code(self) -> ExitCode:
        """FAILED when a step failed."""
        return ExitCode.OK if self.passed else ExitCode.FAILED


def manage_plugins(args: Namespace) -> PluginsReport | PluginCheckReport:
    """Run one of the ``plugins`` commands.

    Args:
        args (argparse.Namespace): The parsed command line.

    Returns:
        PluginsReport | PluginCheckReport: The plugins after the command, or the
            result of ``check``.

    Raises:
        PluginError: When the command cannot be carried out.
    """
    match args.plugins_command:
        case "check":
            return _check(PluginRegistry.load(), args)
        case "add":
            with PluginRegistry.changing() as registry:
                registry.add(args.folder, _environment_of(args))
        case "enable":
            PluginRegistry.enable(args.plugin)
        case "disable":
            with PluginRegistry.changing() as registry:
                registry.set_enabled(args.plugin, False)
        case "remove":
            with PluginRegistry.changing() as registry:
                registry.remove(args.plugin)
    plugins = PluginRegistry.load().plugins
    return PluginsReport(plugins=[_status(plugin) for plugin in plugins])


def _environment_of(args: Namespace) -> Environment:
    if args.python is not None:
        return PythonEnvironment(path=args.python.absolute())
    return UvEnvironment() if args.uv else ApplicationEnvironment()


def _check(registry: PluginRegistry, args: Namespace) -> PluginCheckReport:
    plugin = _plugin_to_check(registry, args)
    report = check_plugin(plugin, args.set)
    if args.page is None or not report.passed:
        return PluginCheckReport(passed=report.passed, steps=report.steps)
    image, destination = args.page
    checked = plugin.model_copy(update={"manifest": report.manifest})
    lines = draw_words(checked, args.set, image, destination)
    return PluginCheckReport(
        passed=True,
        steps=report.steps,
        page_words=sum(len(line.words) for line in lines),
        page_image=absolute(destination),
    )


def _plugin_to_check(registry: PluginRegistry, args: Namespace) -> RegisteredPlugin:
    """Find an added plugin by id or folder, or describe a folder not added yet."""
    environment_named = args.uv or args.python or args.app_python
    try:
        plugin = registry.look_up(args.plugin)
    except PluginError:
        folder = Path(args.plugin)
        if not folder.is_dir():
            raise
    else:
        if not environment_named:
            return plugin
        return plugin.model_copy(update={"environment": _environment_of(args)})
    if not environment_named:
        raise CliError(
            ExitCode.USAGE,
            "say what runs this folder with --uv, --python PATH or --app-python",
        )
    return PluginRegistry().add(folder, _environment_of(args))


def _status(plugin: RegisteredPlugin) -> PluginStatus:
    status = PluginStatus(id=plugin.id, plugin=plugin)
    try:
        status.commands = plugin.commands()
    except PluginError as error:
        status.problem = str(error)
    return status
