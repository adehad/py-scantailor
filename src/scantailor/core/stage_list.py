"""The stage list of a project, and moving settings between it and its stages.

A project can list a stage this version does not have, or one that a newer
version of the stage saved. Such a stage cannot run here, and neither can any that
depends on it. The others run as they do without it. Its values stay in the project
as they were stored, and no settings are made from them.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from typing import Any, Final

from scantailor.core.known_values import read_known_values
from scantailor.core.models import ImageId, PageId, SubPage
from scantailor.core.pipeline import (
    DEFAULT_STAGES,
    FILTER_STAGES,
    PipelineOptions,
    checked_stages,
    in_run_order,
    run_order,
)
from scantailor.core.project import Project, StageListEntry, StageParamsEntry
from scantailor.core.project_migrations import STAGE_PARAMS_KEYS
from scantailor.core.propagation import (
    forget_measured_sizes,
    propagate_content_boxes,
    record_box_views,
)
from scantailor.core.stage_params import (
    STAGE_KEYS,
    collect_stage_defaults,
    collect_stage_params,
    params_type,
    restore_stages,
)
from scantailor.core.stage_sequence import (
    DEFAULT_ORDER,
    FilterStage,
    StageSequence,
    stages_above,
)
from scantailor.core.stages import (
    PageRun,
    Scope,
    Stage,
    StageListError,
    StageOutput,
    dependents,
    outputs_named,
    stored_names,
)

type _StageParams = dict[str, list[StageParamsEntry]]

_BUILT_IN: Final = {stage.id: stage for stage in DEFAULT_STAGES}


@dataclass(frozen=True)
class ListedStage:
    """One entry of a project's stage list, as this version knows it."""

    id: str
    """The id in the project's list."""
    name: str
    """The name to show in English; an unknown stage's is made from its id."""
    stage: Stage | None
    """The stage as declared here, or None when this version does not have it."""
    waits_for: str | None = None
    """The name of a listed stage that this version lacks and this one depends on."""

    @property
    def runs(self) -> bool:
        """Whether this version can run the stage in its place in the list."""
        return self.stage is not None and self.waits_for is None

    @property
    def filter_stage(self) -> FilterStage | None:
        """The number of the stage's settings, or None when :attr:`stage` is."""
        return None if self.stage is None else FILTER_STAGES[self.stage.id]


@dataclass(frozen=True)
class StageList:
    """The stages of an open project, and what runs of them.

    Nothing in it changes, so a worker thread can read one that it was given.
    """

    rows: tuple[ListedStage, ...]
    """Every listed stage, first to last."""
    refusal: str | None = None
    """Why no page can run through any stage of the list, or None when one can."""
    runnable: tuple[Stage, ...] = ()
    """The stages that run, first to last; empty when the list is refused.

    A stage that does not run can sit between two that do, see
    :attr:`ListedStage.waits_for`.
    """
    order: tuple[FilterStage, ...] = ()
    """:attr:`runnable` in the order of :func:`~scantailor.core.pipeline.run_order`."""

    @classmethod
    def of(cls, project: Project, stages: StageSequence) -> StageList:
        """Read the list of a project and check it for the project's pages.

        Args:
            project (Project): The project.
            stages (StageSequence): The project's settings.
        """
        rows = tuple(_listed_stages(project))
        runnable = tuple(row.stage for row in rows if row.stage and row.runs)
        if rows and not runnable:
            return cls(rows, _lacks(row.name for row in rows if row.stage is None))
        try:
            options = PipelineOptions(stages=runnable)
            checked_stages(project.get_pages(), stages, options)
        except StageListError as error:
            return cls(rows, str(error))
        return cls(rows, None, runnable, tuple(run_order(runnable)))

    def refusal_of(self, stage: FilterStage) -> str | None:
        """Return why no page can run to a stage.

        Args:
            stage (FilterStage): The stage.

        Returns:
            str | None: The reason; None when pages can run to it, or when the only
            reason is that the project does not list it.
        """
        rows = (row for row in self.rows if FILTER_STAGES.get(row.id) == stage)
        row = next(rows, None)
        if self.refusal is not None or row is None or row.runs:
            return self.refusal
        return _lacks([row.waits_for or row.name])

    def stage_at(self, row: int) -> FilterStage | None:
        """Return the stage of a row; None below the list or when it cannot run.

        Args:
            row (int): Zero-based row.
        """
        if not 0 <= row < len(self.rows) or not self.rows[row].runs:
            return None
        return self.rows[row].filter_stage

    def row_kept_from(self, before: StageList, row: int) -> int:
        """Return the row to stay at when this list replaces another.

        Args:
            before (StageList): The list so far.
            row (int): The row of ``before`` that is current.

        Returns:
            int: The row of the same stage. When that stage left, the row of the
            nearest one below it in ``before`` that is still here, or the last
            row that can run. The first such row when no stage was current.
        """
        here = {
            stage: number
            for number in reversed(range(len(self.rows)))
            if (stage := self.stage_at(number)) is not None
        }
        if before.stage_at(row) is None:
            return min(here.values(), default=0)
        following = (entry.filter_stage for entry in before.rows[row:])
        kept = (here[stage] for stage in following if stage in here)
        return next(kept, max(here.values(), default=0))


def change_stage_list(
    project: Project, stages: StageSequence, entries: Sequence[StageListEntry]
) -> StageList:
    """Give a project another stage list and carry its pages over to it.

    Every box stays on the content it is around, the pages that leave no longer
    count for the size the listed ones share, and that size is worked out again.
    The settings of every stage stay, also of one that is left out.

    Args:
        project (Project): The project, whose list is replaced.
        stages (StageSequence): The project's settings, updated in place.
        entries (Sequence[StageListEntry]): The new list, first to last. A stage
            that the project has values of keeps the version stored for them.

    Raises:
        StageListError: If a box would leave its content, because the project has no
            size for its image and the file cannot be read. The list then stays.
    """
    stored = {entry.id: entry for entry in project.known_stages}
    entries = [stored.get(entry.id, entry) for entry in entries]
    unread = _record_box_views(project, stages, run_order(_built_in_stages(project)))
    if unread:
        names = ", ".join(f'"{image.file_path.name}"' for image in unread)
        msg = f"The content boxes of {names} would move, as the size cannot be read."
        raise StageListError(msg)
    stages.unread_images = {}
    left = project.get_pages()
    project.stages = entries
    project.unlisted_stages = list(stored.values())
    _prune_unlisted_stages(project)
    listed = set(project.get_pages())
    forget_measured_sizes(stages, [page for page in left if page not in listed])
    after = StageList.of(project, stages)
    if after.refusal is None:
        propagate_content_boxes(project, stages, after.runnable)
    return after


def _prune_unlisted_stages(project: Project) -> None:
    """Drop the entries that say nothing, of the stages outside the list.

    1.0.0 refuses a project with an entry of a stage it lacks, so one without values
    to protect must not stay.
    """

    def has_values(entry: StageListEntry) -> bool:
        key = STAGE_PARAMS_KEYS.get(entry.id, entry.id)
        held = (project.stage_params, project.unlisted_params, project.new_page_params)
        # Under the key of a built-in stage are the values of that stage.
        is_own = key != entry.id or key not in STAGE_PARAMS_KEYS.values()
        return is_own and any(values.get(key) for values in held)

    project.unlisted_stages = [
        entry
        for entry in project.known_stages[len(project.stages) :]
        if missing_name(entry) is None or has_values(entry)
    ]


def _built_in_stages(project: Project) -> tuple[Stage, ...]:
    """Return the built-in stages of a list, also those a newer version saved."""
    ids = (entry.id for entry in project.stages)
    return tuple(_BUILT_IN[each] for each in ids if each in _BUILT_IN)


def _newer_built_in(project: Project) -> list[StageListEntry]:
    """Return the entries of built-in stages that a newer version saved."""
    return [
        entry
        for entry in project.known_stages
        if entry.id in _BUILT_IN and missing_name(entry) is not None
    ]


def _record_box_views(
    project: Project, stages: StageSequence, order: Sequence[FilterStage]
) -> dict[ImageId, tuple[FilterStage, ...]]:
    """Record the view of boxes that have none, if this version can work it out.

    It cannot when a newer version saved a stage that turns or cuts the page, as
    those numbers are not read. Its place in the list does not matter, because a box
    without a view does not say whether it was placed above or below that stage.

    Returns:
        dict[ImageId, tuple[FilterStage, ...]]: As
            :func:`~scantailor.core.propagation.record_box_views`.
    """
    unread = {FILTER_STAGES[entry.id] for entry in _newer_built_in(project)}
    if unread.isdisjoint(stages_above(DEFAULT_ORDER, FilterStage.SELECT_CONTENT)):
        return record_box_views(project, stages, order)
    return {}


def _has_default_order(project: Project) -> bool:
    return [entry.id for entry in project.stages] == list(_BUILT_IN)


def _listed_stages(project: Project) -> list[ListedStage]:
    """Describe each entry of the stage list, and tell which ones can run."""
    listed, declared = [], []
    for entry in project.stages:
        name = missing_name(entry)
        if name is None:
            stage = _BUILT_IN[entry.id]
            listed.append(ListedStage(entry.id, stage.name, stage))
            declared.append(stage)
        else:
            listed.append(ListedStage(entry.id, name, None))
            declared.append(_stand_in(entry, name))
    missing = {each.id for each in listed if each.stage is None}
    waiting = dependents(in_run_order(declared), missing)
    return [
        replace(each, waits_for=waiting[each.id].name) if each.id in waiting else each
        for each in listed
    ]


def _stand_in(entry: StageListEntry, name: str) -> Stage:
    """Declare a stage this version does not have, by what the project says of it.

    A stage of which nothing is said may write any output.
    """
    writes: tuple[type[StageOutput], ...] = (StageOutput,)
    if entry.writes is not None:
        writes = outputs_named(entry.writes)
    elif entry.id in _BUILT_IN:
        writes = _BUILT_IN[entry.id].writes
    return Stage(
        id=entry.id, name=name, scope=Scope.PAGE, run=_refuse_to_run, writes=writes
    )


def _refuse_to_run(run: PageRun) -> None:
    raise NotImplementedError


def _lacks(names: Iterable[str]) -> str:
    quoted = ", ".join(f'"{name}"' for name in names)
    return f"This version does not have the stage {quoted}."


def missing_name(entry: StageListEntry) -> str | None:
    """Return the name to show for a listed stage that this version cannot run.

    Args:
        entry (StageListEntry): The stage's entry in the list.

    Returns:
        str | None: The name, or None when this version has the stage.
    """
    built_in = _BUILT_IN.get(entry.id)
    if built_in is None:
        return _name_of(entry.id)
    if entry.version > built_in.version:
        return f"{built_in.name}, version {entry.version}"
    return None


def kept_stages(project: Project) -> dict[str, str]:
    """List the stages whose values this version only keeps.

    Args:
        project (Project): The project.

    Returns:
        dict[str, str]: The name to show for each stage, by its key in
            :attr:`~scantailor.core.project.Project.stage_params`. A stage that is
            not in the list but has values is among them. An unknown stage whose id
            is the key of a built-in one is not, as the values are the built-in's.
    """
    kept: dict[str, str] = {}
    for entry in project.known_stages:
        name = missing_name(entry)
        if name is not None and entry.id not in STAGE_PARAMS_KEYS.values():
            kept[STAGE_PARAMS_KEYS.get(entry.id, entry.id)] = name
    for key in chain(
        project.stage_params, project.unlisted_params, project.new_page_params
    ):
        if key not in STAGE_PARAMS_KEYS.values():
            kept.setdefault(key, _name_of(key))
    return kept


def _name_of(unknown_id: str) -> str:
    name = unknown_id.removeprefix("st-")
    if not name:
        return unknown_id or "?"
    return name if name == unknown_id else name.replace("-", " ")


def stages_of(project: Project) -> tuple[Stage, ...]:
    """Return the stages a project lists, when this version has all of them.

    :func:`~scantailor.core.stages.plan` can still refuse them.

    Args:
        project (Project): The project.

    Raises:
        StageListError: If this version does not have a listed stage.
    """
    missing = [each.name for each in _listed_stages(project) if each.stage is None]
    if missing:
        raise StageListError(_lacks(missing))
    return _built_in_stages(project)


def restore_settings(project: Project) -> StageSequence:
    """Build the stages of a project with its saved settings.

    The settings of pages outside the page list are among them, without the
    size that was measured on the page, which would count for the listed pages.
    A page without stored settings starts from
    :attr:`~scantailor.core.project.Project.new_page_params`. A box without a
    recorded view was placed under the default stage list, and stays on its
    content when the project has another.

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
    if not _has_default_order(project):
        # Saving under another list records every view, see store_settings.
        stages.unread_images = _record_box_views(project, stages, DEFAULT_ORDER)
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

    The values of :func:`kept_stages` stay as they are. Under another stage list
    than the default, the settings get the view of every box that has none, as
    :func:`restore_settings` takes such a box for one placed under the default.

    Args:
        project (Project): The project, whose stage fields are replaced.
        stages (StageSequence): The settings to store.
    """
    _prune_unlisted_stages(project)
    if not _has_default_order(project):
        order = run_order(_built_in_stages(project))
        stages.unread_images = _record_box_views(project, stages, order)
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
    project.stages = list(map(_as_saved_here, project.stages))
    project.unlisted_stages = list(map(_as_saved_here, project.unlisted_stages))


def _as_saved_here(entry: StageListEntry) -> StageListEntry:
    """Return the entry to save, which stays as it was for a kept stage."""
    if missing_name(entry) is not None:
        return entry
    stage = _BUILT_IN[entry.id]
    return StageListEntry(
        id=stage.id, version=stage.version, writes=stored_names(stage.writes)
    )


def _with_kept[T](
    collected: Mapping[str, T], stored: Mapping[str, T], kept: Collection[str]
) -> dict[str, T]:
    current = {key: value for key, value in collected.items() if key not in kept}
    return current | {key: value for key, value in stored.items() if key in kept}
