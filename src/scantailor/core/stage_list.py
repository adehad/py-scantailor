"""The stage list of a project, and moving settings between it and its stages.

A project can list a stage this version does not have, or one that a newer
version of the stage saved. Such a stage cannot run here, and neither can any that
depends on it. The others run as they do without it. Its values stay in the project
as they were stored, and no settings are made from them.
"""

from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain, combinations
from typing import Any, Final

from scantailor.core.known_values import read_known_values
from scantailor.core.models import ImageId, PageId, SubPage
from scantailor.core.pipeline import (
    DEFAULT_STAGES,
    FILTER_STAGES,
    run_order,
    turned_scans,
)
from scantailor.core.project import Project, StageListEntry, StageParamsEntry
from scantailor.core.project_migrations import STAGE_PARAMS_KEYS
from scantailor.core.propagation import (
    boxes_without_view,
    forget_measured_sizes,
    propagate_content_boxes,
    record_box_views,
)
from scantailor.core.stage_findings import (
    CANNOT_RETURN,
    SETTINGS_STAY,
    Effect,
    Finding,
    Rule,
    StageListError,
    StageName,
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
    Plan,
    Stage,
    StageOutput,
    dependents,
    in_run_order,
    outputs_named,
    plan,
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
    waits_for: StageName | None = None
    """A listed stage that this version lacks and this one depends on."""

    @property
    def named(self) -> StageName:
        """How a finding names the stage."""
        return StageName(self.id, self.name)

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
    refusals: tuple[Finding, ...] = ()
    """Why no page can run through any stage of the list; empty when one can."""
    warnings: tuple[Finding, ...] = ()
    """What works in this order but gives a worse result."""
    notes: tuple[Finding, ...] = ()
    """What a user may not expect of this order, though the result is as good."""
    runnable: tuple[Stage, ...] = ()
    """The stages that run, first to last; empty when the list is refused.

    A stage that does not run can sit between two that do, see
    :attr:`ListedStage.waits_for`.
    """
    order: tuple[FilterStage, ...] = ()
    """:attr:`runnable` in the order of :func:`~scantailor.core.pipeline.run_order`."""

    @classmethod
    def of(
        cls,
        project: Project,
        stages: StageSequence,
        reset: Collection[ImageId] = (),
    ) -> StageList:
        """Read the list of a project and check it for the project's pages.

        Args:
            project (Project): The project.
            stages (StageSequence): The project's settings.
            reset (Collection[ImageId]): Scans to take for ones without a turn or a
                trim.
        """
        rows = tuple(_listed_stages(project.stages))
        runnable = tuple(row.stage for row in rows if row.stage and row.runs)
        if rows and not runnable:
            missing = [row.named for row in rows if row.stage is None]
            return cls(rows, tuple(_lacking(missing)))
        turned = [s for s in _turned_scans(project, stages) if s not in reset]
        found = plan(runnable, turned)
        if found.refusals:
            return cls(rows, found.refusals, found.warnings, found.notes)
        order = tuple(run_order(runnable))
        return cls(rows, (), found.warnings, found.notes, runnable, order)

    def refusals_of(self, stage: FilterStage) -> tuple[Finding, ...]:
        """Return why no page can run to a stage.

        Args:
            stage (FilterStage): The stage.

        Returns:
            tuple[Finding, ...]: The reasons; empty when pages can run to it.
        """
        if self.refusals:
            return self.refusals
        (id_,) = (id_ for id_, number in FILTER_STAGES.items() if number == stage)
        row = next((row for row in self.rows if row.id == id_), None)
        if row is None:
            return (Finding(Rule.NOT_LISTED, (_BUILT_IN[id_].named,)),)
        return () if row.runs else tuple(_lacking([row.waits_for or row.named]))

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
            row that can run. A stage that ran and no longer can counts as gone.
        """
        here = {each.id: number for number, each in enumerate(self.rows)}
        running = {each.id: here[each.id] for each in self.rows if each.runs}
        following = before.rows[row:]
        if following and not following[0].runs and following[0].id in here:
            return here[following[0].id]
        kept = (running[each.id] for each in following if each.id in running)
        return next(kept, max(running.values(), default=0))


def left_out_stages(project: Project) -> list[StageName]:
    """Name the stages that :func:`add_stage` can put back in the list.

    Args:
        project (Project): The project.

    Returns:
        list[StageName]: The built-in ones in their default order, then those this
            version lacks. A built-in one is the version whose values the project
            keeps.
    """
    listed = {entry.id for entry in project.stages}
    kept = {entry.id: entry for entry in project.known_stages}
    offered = {each.id: _built_in_entry(each.id) for each in DEFAULT_STAGES} | kept
    return [_declared_stage(e).named for id_, e in offered.items() if id_ not in listed]


def propose_stage_list(
    project: Project, stages: StageSequence, entries: Sequence[StageListEntry]
) -> Plan:
    """Tell what a change to another stage list would bring, without making it.

    Only what the change brings is in it: a refusal or a warning that the project's
    list has already is not. Stages that this version cannot run are checked by what
    the project says of them. :func:`change_stage_list` can still fail, as only the
    change itself reads image files.

    Args:
        project (Project): The project.
        stages (StageSequence): The project's settings.
        entries (Sequence[StageListEntry]): The proposed list, first to last.
    """
    turned = _turned_scans(project, stages)
    known = {_problem(each) for each in _findings(project.stages, turned)}
    entries = entries_as_stored(project, entries)
    ids = {entry.id for entry in entries}
    leaving = [entry for entry in project.stages if entry.id not in ids]
    return Plan(
        (
            *(
                each
                for each in _findings(entries, turned)
                if _problem(each) not in known
            ),
            *_boxes_of_unknown_view(project, stages, entries),
            *(
                Finding(
                    Rule.LEFT_OUT,
                    (_declared_stage(entry).named,),
                    detail=_loss_without(project, entry),
                )
                for entry in leaving
            ),
        )
    )


def _loss_without(project: Project, entry: StageListEntry) -> str:
    """Say what goes with a stage that leaves the list, in English."""
    if missing_name(entry) is None:
        return _BUILT_IN[entry.id].left_out
    return SETTINGS_STAY if _has_values(project, entry) else CANNOT_RETURN


def _built_in_entry(stage_id: str) -> StageListEntry:
    return StageListEntry(id=stage_id, version=_BUILT_IN[stage_id].version)


def add_stage(project: Project, stage_id: str) -> list[StageListEntry]:
    """Return a project's list with a stage added where it works best.

    That is where the least is refused, then where the most stages run, and then where
    the result is best. Of such places it takes the one closest to the default order,
    or the last one for a stage that has no place there.

    Args:
        project (Project): The project, which stays as it is.
        stage_id (str): The id of one of :func:`left_out_stages`.
    """
    entries = project.stages
    (added,) = entries_as_stored(project, [StageListEntry(id=stage_id)])
    if missing_name(added) is None:
        added = _built_in_entry(stage_id)
    rank = {id_: number for number, id_ in enumerate(_BUILT_IN)}

    def flaws(place: int) -> tuple[int, ...]:
        listed = [*entries[:place], added, *entries[place:]]
        found = plan(list(map(_declared_stage, listed)))
        idle = sum(not row.runs for row in _listed_stages(listed))
        ranks = [rank[each.id] for each in listed if each.id in rank]
        swapped = sum(first > second for first, second in combinations(ranks, 2))
        from_end = 0 if stage_id in rank else -place
        return len(found.refusals), idle, len(found.warnings), swapped, from_end

    place = min(range(len(entries) + 1), key=flaws)
    return [*entries[:place], added, *entries[place:]]


def move_stage(
    entries: Sequence[StageListEntry], row: int, *, up: bool
) -> list[StageListEntry] | Finding:
    """Move a stage one place, together with the stages that hold it back.

    The stages between it and the first one that can be passed move along, as each
    of them has to stay on its side. So Margins below Select Content takes it along
    when it moves above Deskew. A list that runs still runs after the move.

    Args:
        entries (Sequence[StageListEntry]): The list, which stays as it is.
        row (int): Zero-based row of the stage.
        up (bool): Move it towards the first stage, else towards the last.

    Returns:
        list[StageListEntry] | Finding: The new list, or why there is none.

    Raises:
        IndexError: If the list has no such row.
    """
    if not 0 <= row < len(entries):
        msg = f"No row {row} in a list of {len(entries)}"
        raise IndexError(msg)

    def refused(listed: Iterable[StageListEntry]) -> set[tuple[object, ...]]:
        return {
            _problem(each) for each in plan(list(map(_declared_stage, listed))).refusals
        }

    step = -1 if up else 1
    known = refused(entries)
    passed = row + step
    while 0 <= passed < len(entries):
        moved = list(entries)
        moved.insert(row, moved.pop(passed))
        if refused(moved) <= known:
            return moved
        passed += step
    last_tried = passed - step
    stage = _declared_stage(entries[row]).named
    if last_tried == row:
        return Finding(Rule.FIRST_ALREADY if up else Rule.LAST_ALREADY, (stage,))
    holding = _declared_stage(entries[last_tried]).named
    return Finding(Rule.HELD_BELOW if up else Rule.HELD_ABOVE, (stage, holding))


def _problem(finding: Finding) -> tuple[object, ...]:
    """Return what makes a finding the same one in two lists.

    A refusal names the furthest stage that another has to pass, which can change
    while the problem stays.
    """
    refused = finding.effect is Effect.REFUSED
    about = finding.stages[:1] if refused else finding.stages
    return finding.rule, about, finding.detail


def _findings(
    entries: Sequence[StageListEntry], turned: Sequence[ImageId]
) -> tuple[Finding, ...]:
    rows = _listed_stages(entries)
    found = plan([_declared_stage(entry) for entry in entries], turned).findings
    if any(row.runs for row in rows):
        return found
    return (*found, *_lacking(row.named for row in rows if row.stage is None))


def entries_as_stored(
    project: Project, entries: Iterable[StageListEntry]
) -> list[StageListEntry]:
    """Return a list with the project's own entry of each stage it has one of.

    Args:
        project (Project): The project.
        entries (Iterable[StageListEntry]): The list, first to last.
    """
    known = {entry.id: entry for entry in project.known_stages}
    return [known.get(entry.id, entry) for entry in entries]


def copy_with_settings(project: Project, stages: StageSequence) -> Project:
    """Return a copy of a project with its settings stored, as a save would.

    :func:`restore_settings` gives the settings back, so the copy can return a
    project to where it was.

    Args:
        project (Project): The project.
        stages (StageSequence): The project's settings.
    """
    copy = project.model_copy(deep=True)
    store_settings(copy, stages)
    return copy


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
        StageListError: If a stage is in the list twice, or if a box would leave its
            content. That is when the project has no size for its image and the file
            cannot be read, or when a newer version saved a stage that placed the box.
            The list then stays. Any other list is taken, also one that cannot run.
    """
    known = project.known_stages
    entries = entries_as_stored(project, entries)
    refusals = plan(list(map(_declared_stage, entries))).refusals
    twice = [each for each in refusals if each.rule is Rule.LISTED_TWICE]
    refused = twice or _boxes_of_unknown_view(project, stages, entries)
    if refused:
        raise StageListError(*refused)
    unread = _record_box_views(project, stages, run_order(_built_in_stages(project)))
    if unread:
        raise StageListError(
            *(Finding(Rule.BOX_WOULD_MOVE, scans=(image,)) for image in unread)
        )
    stages.unread_images = {}
    left = project.get_pages()
    project.stages = entries
    project.unlisted_stages = known
    _prune_unlisted_stages(project)
    listed = set(project.get_pages())
    forget_measured_sizes(stages, [page for page in left if page not in listed])
    after = StageList.of(project, stages)
    if not after.refusals:
        propagate_content_boxes(project, stages, after.runnable)
    return after


def _prune_unlisted_stages(project: Project) -> None:
    """Drop the entries that say nothing, of the stages outside the list.

    1.0.0 refuses a project with an entry of a stage it lacks, so one without values
    to protect must not stay.
    """
    project.unlisted_stages = [
        entry
        for entry in project.known_stages[len(project.stages) :]
        if missing_name(entry) is None or _has_values(project, entry)
    ]


def _has_values(project: Project, entry: StageListEntry) -> bool:
    """Tell whether a project stores values of a stage this version cannot run."""
    key = STAGE_PARAMS_KEYS.get(entry.id, entry.id)
    held = (project.stage_params, project.unlisted_params, project.new_page_params)
    # Under the key of a built-in stage are the values of that stage.
    is_own = key != entry.id or key not in STAGE_PARAMS_KEYS.values()
    return is_own and any(values.get(key) for values in held)


def _turned_scans(project: Project, stages: StageSequence) -> tuple[ImageId, ...]:
    return turned_scans((info.id for info in project.images), stages)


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
    if _newer_placing(project):
        return {}
    return record_box_views(project, stages, order)


def _newer_placing(project: Project) -> list[StageListEntry]:
    """Return the entries a newer version saved of stages that can place a box."""
    placing = stages_above(DEFAULT_ORDER, FilterStage.SELECT_CONTENT)
    return [
        entry
        for entry in _newer_built_in(project)
        if FILTER_STAGES[entry.id] in placing
    ]


def _boxes_of_unknown_view(
    project: Project, stages: StageSequence, entries: Sequence[StageListEntry]
) -> tuple[Finding, ...]:
    """Refuse a list that would place boxes anew whose view cannot be worked out.

    A box without a view is read in the view of the next run, so it stays on its
    content only while the same stages run above Select Content.
    """
    newer = _newer_placing(project)
    placed_by = _run_above_content(entries)
    if not newer or placed_by in (None, _run_above_content(project.stages)):
        return ()
    scans = tuple(
        info.id for info in project.images if boxes_without_view(info, stages)
    )
    if not scans:
        return ()
    stage = _declared_stage(newer[0]).named
    return (Finding(Rule.BOXES_OF_UNKNOWN_VIEW, (stage,), scans=scans),)


def _run_above_content(
    entries: Iterable[StageListEntry],
) -> tuple[FilterStage, ...] | None:
    """Return the stages that run above Select Content, or None if it does not run."""
    rows = _listed_stages(entries)
    order = run_order([row.stage for row in rows if row.stage and row.runs])
    if FilterStage.SELECT_CONTENT not in order:
        return None
    return stages_above(order, FilterStage.SELECT_CONTENT)


def _has_default_order(project: Project) -> bool:
    return [entry.id for entry in project.stages] == list(_BUILT_IN)


def _listed_stages(entries: Iterable[StageListEntry]) -> list[ListedStage]:
    """Describe each entry of a stage list, and tell which ones can run."""
    declared = list(map(_declared_stage, entries))
    listed = [
        ListedStage(each.id, each.name, each if each in DEFAULT_STAGES else None)
        for each in declared
    ]
    missing = {each.id for each in listed if each.stage is None}
    waiting = dependents(in_run_order(declared), missing)
    return [
        replace(each, waits_for=waiting[each.id].named) if each.id in waiting else each
        for each in listed
    ]


def _declared_stage(entry: StageListEntry) -> Stage:
    """Return the stage of an entry, or one that stands in for it and cannot run.

    A newer version of a stage is taken to read what the one here reads. An unknown
    stage is declared by what the project says of it, and may write any output when
    the project says nothing.
    """
    name = missing_name(entry)
    if name is None:
        return _BUILT_IN[entry.id]
    known = _BUILT_IN.get(entry.id) or Stage(
        id=entry.id, name="", scope=None, run=_refuse_to_run, writes=(StageOutput,)
    )
    writes = known.writes if entry.writes is None else outputs_named(entry.writes)
    return replace(known, name=name, run=_refuse_to_run, writes=writes)


def _refuse_to_run(run: PageRun) -> None:
    raise NotImplementedError


def _lacking(missing: Iterable[StageName]) -> Iterator[Finding]:
    return (Finding(Rule.NOT_IN_THIS_VERSION, (stage,)) for stage in missing)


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
    missing = [
        each.named for each in _listed_stages(project.stages) if each.stage is None
    ]
    if missing:
        raise StageListError(*_lacking(missing))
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
