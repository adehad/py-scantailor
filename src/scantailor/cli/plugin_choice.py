"""Which plugins one ``run`` or ``export pdf`` command uses.

Importing this module loads no plugin code, so a command without a plugin does not
pay for it.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from scantailor.core.project import Project

if TYPE_CHECKING:
    from scantailor.cli.plugin_steps import CommandSteps


@dataclass(frozen=True)
class PluginChoice:
    """What the command line says about plugins.

    Attributes:
        plugins (tuple[str, ...]): Ids that replace the project's steps, or empty to
            keep those.
        no_plugins (bool): Run none.
        assignments (tuple[str, ...]): Settings as ID.NAME=VALUE.
        files (tuple[str, ...]): Files of settings as ID=FILE.
    """

    plugins: tuple[str, ...] = ()
    no_plugins: bool = False
    assignments: tuple[str, ...] = ()
    files: tuple[str, ...] = ()


def prepare_steps(
    project: Project, output_directory: Path, choice: PluginChoice
) -> CommandSteps | None:
    """Combine the project's steps with the command line, without starting them.

    Args:
        project (Project): The project, which is not changed.
        output_directory (pathlib.Path): Folder of the output pages.
        choice (PluginChoice): What the command line says.

    Returns:
        CommandSteps | None: The steps, or None when there are none.

    Raises:
        CliError: With ExitCode.USAGE when a setting is not valid, or names a plugin
            that is not among the steps.
        PluginError: When a plugin is not installed, not enabled or cannot run.
    """
    has_steps = bool(choice.plugins or project.plugin_steps) and not choice.no_plugins
    if not has_steps and not choice.assignments and not choice.files:
        return None
    from scantailor.cli.plugin_steps import CommandSteps

    return CommandSteps.prepare(project, output_directory, choice)
