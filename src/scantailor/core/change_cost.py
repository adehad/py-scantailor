"""What another stage list would do to the pages of a project, from stored numbers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

from scantailor.core.models import PageId
from scantailor.core.project import Project, StageListEntry
from scantailor.core.stage_findings import StageName
from scantailor.core.stage_list import StageList, entries_as_stored
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.page_split.page_layout import PageLayout, PageLayoutType


@dataclass(frozen=True)
class ChangeCost:
    """How many pages a change of stage list reaches.

    No more pages change than :attr:`changed` and :attr:`unmeasured` together, except
    that a scan Split Pages has not seen counts as one page and can become two.
    """

    changed: int = 0
    """Pages with stored numbers that can come out different, and pages that join.

    A page that shares its size with one that may change counts, although the largest
    of them may stay the largest. So does one whose content is found again, although
    the box may come out the same.
    """
    rendered_again: int = 0
    """Pages with output that the next batch may render again, changed or not.

    One whose settings or files changed since the last batch counts too, as that batch
    renders it whatever the list. So does one that returns to the list, although its
    output may still be right.
    """
    unmeasured: int = 0
    """Pages that may change, as a stage has something to detect on them."""

    @property
    def may_change_pages(self) -> bool:
        """Whether any page may come out different."""
        return self.changed > 0 or self.unmeasured > 0


class _Shape(NamedTuple):
    """The stored numbers that decide how a stage list shapes a page."""

    split: PageLayout | None
    angles: tuple[float, float]
    selected_under: tuple[float, float] | None
    """The angles the page has where Select Content finds its content."""
    laid_out: bool
    waits_for: frozenset[StageName]
    """The stages this version lacks that others wait for."""


def cost_of_change(
    project: Project, stages: StageSequence, entries: Sequence[StageListEntry]
) -> ChangeCost:
    """Work out what another stage list would do to the pages, without making it.

    It reads no image and does not look at the output files.

    Args:
        project (Project): The project.
        stages (StageSequence): The project's settings.
        entries (Sequence[StageListEntry]): The proposed list, which
            :func:`~scantailor.core.stage_list.propose_stage_list` does not refuse.
    """
    proposed = project.model_copy(
        update={"stages": entries_as_stored(project, entries)}
    )
    before, after = StageList.of(project, stages), StageList.of(proposed, stages)
    listed, pages = set(project.get_pages()), proposed.get_pages()
    kept = [page for page in pages if page in listed]

    placing, placing_then = _placing(before), _placing(after)
    unmeasured = set()
    if placing != placing_then:
        running = {*placing, *placing_then}
        unmeasured = {p for p in kept if not _is_measured(p, running, stages)}
    changed = set(pages) - listed
    changed |= {
        page
        for page in kept
        if page not in unmeasured
        and _shape(page, before, stages) != _shape(page, after, stages)
    }
    layout = stages.page_layout_filter
    if (
        FilterStage.PAGE_LAYOUT in after.order
        and not layout.settings.is_aggregate_hard_size_frozen()
    ):
        aligned = {
            page
            for page in listed | set(pages)
            if layout.get_alignment(page).aligned_with_others()
        }
        if aligned & (changed | unmeasured | (listed - set(pages))):
            changed |= aligned & set(kept) - unmeasured

    again = before.order != after.order and FilterStage.OUTPUT in after.order
    with_output = project.output_record_map().keys() & set(pages)
    return ChangeCost(
        changed=len(changed),
        rendered_again=len(with_output) if again else 0,
        unmeasured=len(unmeasured),
    )


def _placing(stage_list: StageList) -> list[FilterStage]:
    """Return the stages that can place a page, as they run.

    Fix Orientation is not one, as it only leaves the list while it does nothing.
    """
    others = (FilterStage.FIX_ORIENTATION, FilterStage.OUTPUT)
    return [stage for stage in stage_list.order if stage not in others]


def _shape(page: PageId, stage_list: StageList, stages: StageSequence) -> _Shape:
    order = stage_list.order
    split = angles = selected_under = None
    if FilterStage.PAGE_SPLIT in order:
        layout = stages.page_split_filter.get_page_layout(page)
        if layout and layout.layout_type is not PageLayoutType.SINGLE_PAGE_UNCUT:
            split = layout
    for stage in order:
        if stage is FilterStage.DESKEW:
            deskew = stages.deskew_filter.get_params(page)
            angles = (deskew.deskew_angle_deg, deskew.oblique_angle_deg)
        elif stage is FilterStage.SELECT_CONTENT:
            selected_under = angles or (0.0, 0.0)
    return _Shape(
        split=split,
        angles=angles or (0.0, 0.0),
        selected_under=selected_under,
        laid_out=FilterStage.PAGE_LAYOUT in order,
        waits_for=frozenset(row.waits_for for row in stage_list.rows if row.waits_for),
    )


def _is_measured(
    page: PageId, running: set[FilterStage], stages: StageSequence
) -> bool:
    """Tell whether no stage has to detect anything before a page has its shape.

    Settings can be stored for a page that waits for detection.
    """
    split, deskew = stages.page_split_filter, stages.deskew_filter
    measured = {
        FilterStage.PAGE_SPLIT: split.get_page_layout(page) is not None,
        FilterStage.DESKEW: deskew.settings.is_params_set(page)
        and not deskew.get_params(page).needs_redetection(),
        FilterStage.SELECT_CONTENT: stages.select_content_filter.is_params_set(page),
    }
    return all(measured[each] for each in running & {*measured})
