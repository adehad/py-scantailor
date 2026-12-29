"""Opening and saving project files with their stage settings applied.

A project keeps the explicit per-page parameters and the stage-wide defaults as
plain JSON. The stages are rebuilt from those on every open and written back on
every save, the same way the GUI does it.
"""

from pathlib import Path

from loguru import logger

from scantailor.__about__ import APP_NAME
from scantailor.cli.errors import CliError, ExitCode
from scantailor.core.project import LoadedProject, Project
from scantailor.core.stage_sequence import StageSequence


def load_project(
    project_path: Path, *, refuse_unknown: bool = False
) -> tuple[Project, StageSequence]:
    """Open a project and rebuild its stage settings.

    Args:
        project_path (pathlib.Path): The project JSON file.
        refuse_unknown (bool): As for :func:`warn_of_unknown_parts`.

    Returns:
        tuple[Project, StageSequence]: The project and its stages, with the
            saved parameters applied.

    Raises:
        CliError: With ExitCode.PROJECT when the file is missing, unreadable or
            holds broken values without a default, or as :func:`warn_of_unknown_parts`.
    """
    loaded = read_project(project_path)
    warn_of_unknown_parts(loaded, project_path, refuse_unknown=refuse_unknown)
    return loaded.project, restore_project_stages(loaded.project, project_path)


def read_project(project_path: Path) -> LoadedProject:
    """Open a project without building its stages, which loads the image libraries.

    Args:
        project_path (pathlib.Path): The project JSON file.

    Returns:
        LoadedProject: The project and what this version left out of it.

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


def warn_of_unknown_parts(
    loaded: LoadedProject, project_path: Path, *, refuse_unknown: bool
) -> None:
    """Log what a project holds that this version does not know.

    Args:
        loaded (LoadedProject): The project from :func:`read_project`.
        project_path (pathlib.Path): Its file, named in the messages.
        refuse_unknown (bool): Whether to stop the command then, because it
            would save the project.

    Raises:
        CliError: With ExitCode.PROJECT when saving would lose such a part and
            ``refuse_unknown`` is set.
    """
    from scantailor.core.unknown_parts import find_unknown_parts

    parts = find_unknown_parts(loaded)
    if not parts:
        return
    writer = loaded.project.written_by
    logger.warning(
        "{} was saved by {} and has parts this version does not know:{}",
        project_path,
        f"{APP_NAME} {writer}" if writer else "another version",
        "".join(f"\n  {part}" for part in parts),
    )
    if refuse_unknown and any(not part.kept for part in parts):
        msg = (
            f"saving {project_path} would lose what this version does not know; "
            "use the version that wrote it, or back it up and pass --force"
        )
        raise CliError(ExitCode.PROJECT, msg)


def restore_project_stages(project: Project, project_path: Path) -> StageSequence:
    """Build the stages of a project with its saved parameters applied.

    Args:
        project (Project): The project from :func:`read_project`.
        project_path (pathlib.Path): Its file, named in the error message.

    Returns:
        StageSequence: The stages.

    Raises:
        CliError: With ExitCode.PROJECT when a stored value is broken and has no
            default.
    """
    # This loads NumPy, which ``run`` must not do before its workers start.
    from scantailor.core.stage_list import restore_settings

    try:
        return restore_settings(project)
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
    # As in restore_project_stages.
    from scantailor.core.stage_list import store_settings

    store_settings(project, stages)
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
