"""The stage list of a project, and moving settings between it and its stages.

A project can list a stage this version does not have, or one that a newer
version of the stage saved. Such a stage cannot run here. Its values stay in the
project as they were stored, and no settings are made from them.
"""

from collections.abc import Collection, Mapping
from itertools import chain
from typing import Any, Final

from scantailor.core.known_values import read_known_values
from scantailor.core.models import PageId, SubPage
from scantailor.core.pipeline import DEFAULT_STAGES
from scantailor.core.project import Project, StageParamsEntry
from scantailor.core.project_migrations import STAGE_PARAMS_KEYS
from scantailor.core.propagation import forget_measured_sizes
from scantailor.core.stage_params import (
    STAGE_KEYS,
    collect_stage_defaults,
    collect_stage_params,
    params_type,
    restore_stages,
)
from scantailor.core.stage_sequence import StageSequence
from scantailor.core.stages import Stage, StageListError

type _StageParams = dict[str, list[StageParamsEntry]]

_BUILT_IN: Final = {stage.id: stage for stage in DEFAULT_STAGES}


def kept_stages(project: Project) -> dict[str, str]:
    """List the stages whose values this version only keeps.

    Args:
        project (Project): The project.

    Returns:
        dict[str, str]: The name to show for each stage, by its key in
            :attr:`~scantailor.core.project.Project.stage_params`. A stage that is
            not in the list but has values is among them.
    """
    kept: dict[str, str] = {}
    for entry in project.stages:
        built_in = _BUILT_IN.get(entry.id)
        if built_in is None:
            kept[entry.id] = _name_of(entry.id)
        elif entry.version > built_in.version:
            name = f"{built_in.name}, version {entry.version}"
            kept[STAGE_PARAMS_KEYS[entry.id]] = name
    for key in chain(
        project.stage_params, project.unlisted_params, project.new_page_params
    ):
        if key not in STAGE_PARAMS_KEYS.values():
            kept.setdefault(key, _name_of(key))
    return kept


def _name_of(unknown_id: str) -> str:
    name = unknown_id.removeprefix("st-")
    return name if name == unknown_id else name.replace("-", " ")


def stages_of(project: Project) -> tuple[Stage, ...]:
    """Return the stages a project runs, first to last.

    :func:`~scantailor.core.stages.plan` can still refuse them.

    Args:
        project (Project): The project.

    Raises:
        StageListError: If this version cannot run a listed stage.
    """
    kept = kept_stages(project)
    keys = (STAGE_PARAMS_KEYS.get(entry.id, entry.id) for entry in project.stages)
    missing = [f'"{kept[key]}"' for key in keys if key in kept]
    if missing:
        msg = f"This version does not have the stage {', '.join(missing)}"
        raise StageListError(msg)
    return tuple(_BUILT_IN[entry.id] for entry in project.stages)


def restore_settings(project: Project) -> StageSequence:
    """Build the stages of a project with its saved settings.

    The settings of pages outside the page list are among them, without the
    size that was measured on the page, which would count for the listed pages.
    A page without stored settings starts from
    :attr:`~scantailor.core.project.Project.new_page_params`.

    Args:
        project (Project): The project.

    Returns:
        StageSequence: New stages holding the settings.

    Raises:
        ValueError: As :func:`~scantailor.core.stage_params.restore_stages`.
    """
    kept = kept_stages(project)
    params: _StageParams = {
        key: [
            *project.unlisted_params.get(key, ()),
            *project.stage_params.get(key, ()),
        ]
        for key in STAGE_PARAMS_KEYS.values()
        if key not in kept
    }
    new_page_params = {
        key: values
        for key, values in project.new_page_params.items()
        if key not in kept
    }
    for page in _untouched_pages(project, params):
        for key, values in new_page_params.items():
            params.setdefault(key, []).append(
                StageParamsEntry(page=page, params=values)
            )
    stages = restore_stages(project.stage_defaults, params)
    stages.new_page_params = {
        stage: read_known_values(params_type(stage), new_page_params[key]).model
        for stage, key in STAGE_KEYS.items()
        if key in new_page_params
    }
    # Pages leave the list here when the stage list was changed in the project alone.
    forget_measured_sizes(stages, project.get_unlisted_pages())
    return stages


def _untouched_pages(project: Project, params: _StageParams) -> list[PageId]:
    """List the whole scans and halves that have no settings of their own.

    A removed half is among them, since it starts anew when it returns.
    """
    touched = set(_values_by_page(params))
    return [
        page
        for info in project.images
        for sub_page in SubPage
        if (page := PageId(image_id=info.id, sub_page=sub_page)) not in touched
    ]


def _values_by_page(params: _StageParams) -> dict[PageId, dict[str, Any]]:
    """Group the values of the stages that work on pages by page, then stage key."""
    values: dict[PageId, dict[str, Any]] = {}
    for stage, key in STAGE_KEYS.items():
        if not stage.lists_images:
            for entry in params.get(key, ()):
                values.setdefault(entry.page, {})[key] = entry.params
    return values


def store_settings(project: Project, stages: StageSequence) -> None:
    """Put the settings of the stages into a project, for saving it.

    The values of :func:`kept_stages` stay as they are.

    Args:
        project (Project): The project, whose stage fields are replaced.
        stages (StageSequence): The settings to store.
    """
    kept = kept_stages(project)
    listed = collect_stage_params(stages, project.get_pages())
    new_page_params = {
        STAGE_KEYS[stage]: params.model_dump(mode="json")
        for stage, params in stages.new_page_params.items()
    }
    # The stages that work on scans are left out, as a listed page has their record.
    unlisted: _StageParams = {}
    for page, values in _values_by_page(
        collect_stage_params(stages, project.get_unlisted_pages())
    ).items():
        if values != new_page_params:
            for key, params in values.items():
                unlisted.setdefault(key, []).append(
                    StageParamsEntry(page=page, params=params)
                )
    project.stage_params = _with_kept(listed, project.stage_params, kept)
    project.unlisted_params = _with_kept(unlisted, project.unlisted_params, kept)
    project.new_page_params = _with_kept(new_page_params, project.new_page_params, kept)
    project.stage_defaults = collect_stage_defaults(stages)
    project.stages = [
        entry
        if STAGE_PARAMS_KEYS.get(entry.id, entry.id) in kept
        else entry.model_copy(update={"version": _BUILT_IN[entry.id].version})
        for entry in project.stages
    ]


def _with_kept[T](
    collected: Mapping[str, T], stored: Mapping[str, T], kept: Collection[str]
) -> dict[str, T]:
    current = {key: value for key, value in collected.items() if key not in kept}
    return current | {key: value for key, value in stored.items() if key in kept}
