"""Opening and saving project files with their stage settings applied.

A project keeps the explicit per-page parameters and the stage-wide defaults as
plain JSON. The stages are rebuilt from those on every open and written back on
every save, the same way the GUI does it.
"""

from pathlib import Path

from scantailor.cli.errors import CliError, ExitCode
from scantailor.core.project import Project
from scantailor.core.stage_params import (
    collect_stage_defaults,
    collect_stage_params,
    restore_stages,
)
from scantailor.core.stage_sequence import StageSequence


def load_project(project_path: Path) -> tuple[Project, StageSequence]:
    """Open a project and rebuild its stage settings.

    Args:
        project_path (pathlib.Path): The project JSON file.

    Returns:
        tuple[Project, StageSequence]: The project and its stages, with the
            saved parameters applied.

    Raises:
        CliError: With ExitCode.PROJECT when the file is missing, unreadable or
            holds values the stages reject.
    """
    project = read_project(project_path)
    return project, restore_project_stages(project, project_path)


def read_project(project_path: Path) -> Project:
    """Open a project without building its stages, which loads the image libraries.

    Args:
        project_path (pathlib.Path): The project JSON file.

    Returns:
        Project: The project as stored.

    Raises:
        CliError: With ExitCode.PROJECT when the file is missing or unreadable.
    """
    if not project_path.is_file():
        msg = f"no project file at {project_path}"
        raise CliError(ExitCode.PROJECT, msg)
    try:
        return Project.load(project_path)
    except (OSError, ValueError) as error:
        msg = f"cannot read project {project_path}: {error}"
        raise CliError(ExitCode.PROJECT, msg) from error


def restore_project_stages(project: Project, project_path: Path) -> StageSequence:
    """Build the stages of a project with its saved parameters applied.

    Args:
        project (Project): The project from ``read_project``.
        project_path (pathlib.Path): Its file, named in the error message.

    Returns:
        StageSequence: The stages.

    Raises:
        CliError: With ExitCode.PROJECT when the stages reject a stored value.
    """
    try:
        return restore_stages(project.stage_defaults, project.stage_params)
    except ValueError as error:
        msg = f"project {project_path} holds invalid settings: {error}"
        raise CliError(ExitCode.PROJECT, msg) from error


def save_project(project: Project, stages: StageSequence, project_path: Path) -> None:
    """Write the project with the current stage settings folded into it.

    Args:
        project (Project): The project to write; its stage fields are replaced.
        stages (StageSequence): The settings to store.
        project_path (pathlib.Path): Destination JSON file.
    """
    project.stage_params = collect_stage_params(stages, project.get_pages())
    project.stage_defaults = collect_stage_defaults(stages)
    project.save(project_path)


def output_directory_of(project: Project, project_path: Path) -> Path:
    """Resolve the output folder, which may be stored relative to the project file.

    Args:
        project (Project): The project whose output folder is wanted.
        project_path (pathlib.Path): The project file it was opened from.

    Returns:
        pathlib.Path: An absolute output folder.
    """
    return (project_path.resolve().parent / project.output_directory).resolve()
