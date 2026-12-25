"""The commands that manage plugins."""

from argparse import Namespace
from pathlib import Path

from pydantic import BaseModel, Field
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
        id (str): Its id.
        folder (str): Its folder.
        environment (str): What runs it: ``uv``, ``python`` or ``application``.
        enabled (bool): Whether it may run.
        name (str | None): Its name.
        version (str | None): Its version.
        settings (dict[str, object]): Default value per setting.
        commands (list[str]): What ScanTailor runs for it.
        problem (str | None): Why it cannot run, when it cannot.
    """

    id: str
    folder: str
    environment: str
    enabled: bool
    name: str | None = None
    version: str | None = None
    settings: dict[str, object] = Field(default_factory=dict)
    commands: list[str] = Field(default_factory=list)
    problem: str | None = None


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
    def has_failures(self) -> bool:
        """Whether a step failed."""
        return not self.passed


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
            PluginRegistry.enable(args.id)
        case "disable":
            with PluginRegistry.changing() as registry:
                registry.set_enabled(args.id, False)
        case "remove":
            with PluginRegistry.changing() as registry:
                registry.remove(args.id)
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
    lines = draw_words(plugin, args.set, image, destination)
    return PluginCheckReport(
        passed=True,
        steps=report.steps,
        page_words=sum(len(line.words) for line in lines),
        page_image=absolute(destination),
    )


def _plugin_to_check(registry: PluginRegistry, args: Namespace) -> RegisteredPlugin:
    """Find an added plugin by id or folder, or describe a folder not added yet."""
    folder = Path(args.plugin).resolve()
    environment_named = args.uv or args.python or args.app_python
    for plugin in registry.plugins:
        if args.plugin == plugin.id or folder == plugin.folder:
            if not environment_named:
                return plugin
            return plugin.model_copy(update={"environment": _environment_of(args)})
    if not folder.is_dir():
        return registry.find(args.plugin)
    if not environment_named:
        raise CliError(
            ExitCode.USAGE,
            "say what runs this folder with --uv, --python PATH or --app-python",
        )
    return PluginRegistry().add(folder, _environment_of(args))


def _status(plugin: RegisteredPlugin) -> PluginStatus:
    status = PluginStatus(
        id=plugin.id,
        folder=str(plugin.folder),
        environment=plugin.environment.kind,
        enabled=plugin.enabled,
    )
    try:
        manifest = plugin.manifest()
        found = {
            "name": manifest.name,
            "version": manifest.version,
            "settings": {field.name: field.default for field in manifest.settings},
            "commands": plugin.commands(),
        }
    except PluginError as error:
        found = {"problem": str(error)}
    return status.model_copy(update=found)
