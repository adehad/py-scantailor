"""What a change of stage list costs, worked out from stored numbers."""

import numpy as np
import pytest
from PIL import Image

from scantailor.core.change_cost import ChangeCost, cost_of_change
from scantailor.core.image_io import list_image_pages
from scantailor.core.models import Dpi, ImageId, OrthogonalRotation, PageId, SubPage
from scantailor.core.pipeline import DEFAULT_STAGES, PipelineOptions, process_page
from scantailor.core.project import (
    FileStamp,
    ImageInfo,
    ImageMetadata,
    PageOutputRecord,
    Project,
    StageListEntry,
)
from scantailor.core.propagation import reset_orientation
from scantailor.core.stage_list import change_stage_list
from scantailor.core.stage_sequence import StageSequence
from scantailor.core.stages import Stage
from scantailor.filters.page_layout.alignment import Alignment
from scantailor.filters.page_split.page_layout import PageLayout
from tests.core.dark_pages import printed_page

FIX, SPLIT, DESKEW, CONTENT, MARGINS, OUTPUT = DEFAULT_STAGES
CONTENT_FIRST = (FIX, SPLIT, CONTENT, DESKEW, MARGINS, OUTPUT)
MARGINS_FIRST = (FIX, SPLIT, CONTENT, MARGINS, DESKEW, OUTPUT)


def _entries(*stages: Stage) -> list[StageListEntry]:
    return [StageListEntry(id=stage.id, version=stage.version) for stage in stages]


def _without(*dropped: Stage) -> tuple[Stage, ...]:
    return tuple(stage for stage in DEFAULT_STAGES if stage not in dropped)


@pytest.fixture
def book(tmp_path):
    """A skewed page, a straight one and one no stage has seen, sized on their own.

    The first two have output. Returns the project and its settings.
    """
    images = [
        ImageInfo(id=ImageId(file_path=tmp_path / f"{name}.png"))
        for name in ("skewed", "straight", "unseen")
    ]
    project, stages = Project(images=images), StageSequence()
    skewed, straight, unseen = project.get_pages()
    for page, angle in ((skewed, 2.0), (straight, 0.0)):
        stages.deskew_filter.set_manual_angle(page, angle)
        stages.page_split_filter.set_manual_layout(
            page, PageLayout.single_page_uncut(1000, 1400)
        )
        content = stages.select_content_filter
        content.set_params(page, content.get_params(page))
    for page in (skewed, straight, unseen):
        stages.page_layout_filter.set_alignment(page, Alignment(is_null=True))
    stamp = FileStamp(size=1, mtime_ns=1)
    project.set_output_records(
        {
            page: PageOutputRecord(page=page, params_hash="", source=stamp, files={})
            for page in (skewed, straight)
        }
    )
    return project, stages


@pytest.mark.parametrize(
    ("listed", "changed", "rendered_again", "unmeasured", "unsplit"),
    [
        (DEFAULT_STAGES, 0, 0, 0, 0),
        (CONTENT_FIRST, 1, 2, 1, 1),
        (_without(FIX), 0, 2, 0, 0),
        (_without(SPLIT), 0, 2, 1, 0),
        (_without(DESKEW), 1, 2, 1, 1),
        (_without(CONTENT), 2, 2, 1, 1),
        (_without(OUTPUT), 0, 0, 0, 0),
    ],
    ids=["same", "content first", *(f"no {s.name}" for s in _without(MARGINS))],
)
def test_only_pages_whose_stored_numbers_the_change_reaches_count(
    book, listed, changed, rendered_again, unmeasured, unsplit
):
    cost = cost_of_change(*book, _entries(*listed))

    assert cost == ChangeCost(changed, rendered_again, unmeasured, unsplit)
    assert cost.may_change_pages == (changed + unmeasured > 0)


def test_margins_above_deskew_costs_nothing_where_it_ran_after_it_already(book):
    project, stages = book
    project.stages = _entries(*CONTENT_FIRST)

    assert cost_of_change(project, stages, _entries(*MARGINS_FIRST)) == ChangeCost()


@pytest.mark.parametrize(("frozen", "changed"), [(False, 2), (True, 1)])
def test_a_page_that_shares_its_size_with_a_changed_one_counts_unless_it_is_frozen(
    book, frozen, changed
):
    project, stages = book
    for page in project.get_pages():
        stages.page_layout_filter.set_alignment(page, Alignment())
    stages.page_layout_filter.settings.set_aggregate_hard_size_frozen(frozen)

    assert cost_of_change(*book, _entries(*_without(DESKEW))).changed == changed


def test_a_scan_that_loses_its_turn_with_the_stage_counts(book):
    project, stages = book
    turned = project.images[1].id
    stages.fix_orientation_filter.set_rotation(turned, OrthogonalRotation(degrees=90))

    cost = cost_of_change(*book, _entries(*_without(FIX)), reset=[turned])

    assert cost == ChangeCost(changed=1, rendered_again=2, unsplit=1)


def test_halves_that_return_as_a_scan_loses_its_turn_count(book):
    project, stages = book
    spread = project.images[1]
    spread.metadata = ImageMetadata(width=2000, height=1000, dpi=Dpi.uniform(300))
    stages.fix_orientation_filter.set_rotation(
        spread.id, OrthogonalRotation(degrees=90)
    )
    records = project.output_record_map()
    (record, *_) = records.values()
    halves = [
        PageId(image_id=spread.id, sub_page=half)
        for half in (SubPage.LEFT_PAGE, SubPage.RIGHT_PAGE)
    ]
    records |= {half: record.model_copy(update={"page": half}) for half in halves}
    project.set_output_records(records)
    entries = _entries(*_without(FIX))

    cost = cost_of_change(project, stages, entries, reset=[spread.id])
    assert spread.num_sub_pages == 1
    reset_orientation(project, stages, [spread.id])

    assert set(halves) <= set(project.get_pages())
    # The two halves, and the skewed page has output too.
    assert cost == ChangeCost(changed=2, rendered_again=3)


def test_a_page_that_shares_its_size_with_an_unmeasured_one_counts(book):
    project, stages = book
    for page in project.get_pages():
        stages.page_layout_filter.set_alignment(page, Alignment())

    assert cost_of_change(*book, _entries(*_without(SPLIT))) == ChangeCost(2, 2, 1)


@pytest.mark.parametrize(
    ("reset", "stage", "unsplit"),
    [
        (lambda stages, page: stages.deskew_filter.redetect_rotation(page), DESKEW, 0),
        (lambda stages, page: stages.page_split_filter.reset_to_auto(page), SPLIT, 2),
    ],
    ids=["Deskew", "Split Pages"],
)
def test_a_page_that_waits_to_be_detected_again_is_unmeasured(
    book, reset, stage, unsplit
):
    project, stages = book
    _, straight, _unseen = project.get_pages()
    reset(stages, straight)
    project.stages = _entries(OUTPUT)

    cost = cost_of_change(project, stages, _entries(stage, OUTPUT))

    # The straight page and the unseen one.
    assert (cost.unmeasured, cost.unsplit) == (2, unsplit)


def test_halves_that_return_with_output_are_rendered_again(book):
    project, stages = book
    project.images[0].num_sub_pages = 2
    skewed, *_ = project.images
    halves = [page for page in project.get_pages() if page.image_id == skewed.id]
    records = project.output_record_map()
    (record, *_) = records.values()
    records |= {half: record.model_copy(update={"page": half}) for half in halves}
    project.set_output_records(records)
    change_stage_list(project, stages, _entries(*_without(SPLIT)))

    # The two halves and the straight page.
    assert cost_of_change(*book, _entries(*CONTENT_FIRST)).rendered_again == 3


def test_a_spread_that_becomes_one_page_changes_the_pages_aligned_with_it(book):
    project, stages = book
    project.images[2].num_sub_pages = 2
    _, straight, *halves = project.get_pages()
    for page in (straight, *halves):
        stages.page_layout_filter.set_alignment(page, Alignment())

    assert cost_of_change(*book, _entries(*_without(SPLIT))).changed == 2


def test_every_page_may_change_when_a_stage_leaves_that_others_waited_for(book):
    project, _ = book
    newer = StageListEntry(id=DESKEW.id, version=DESKEW.version + 1)
    project.stages = [*_entries(FIX, SPLIT), newer, *_entries(CONTENT, MARGINS, OUTPUT)]

    assert cost_of_change(*book, _entries(*_without(DESKEW))).changed == 2
    assert cost_of_change(*book, _entries(*DEFAULT_STAGES)) == ChangeCost()


def test_every_page_may_change_when_an_unknown_stage_that_edits_the_scan_leaves(book):
    project, _ = book
    dye = StageListEntry(id="st-dye", writes=("pixels/scan",))
    project.stages = [*_entries(*_without(OUTPUT)), dye, *_entries(OUTPUT)]

    assert cost_of_change(*book, _entries(*DEFAULT_STAGES)) == ChangeCost(3, 2, 0)


@pytest.mark.parametrize("angle", [0.0, 2.0])
@pytest.mark.parametrize(
    "listed",
    [CONTENT_FIRST, *(_without(each) for each in _without(OUTPUT))],
    ids=["content first", *(f"no {s.name}" for s in _without(OUTPUT))],
)
def test_a_page_is_said_to_change_when_its_picture_does(tmp_path, listed, angle):
    scan = printed_page(angle=angle)
    Image.fromarray(scan).save(tmp_path / "page.png", dpi=(300, 300))
    project, stages = Project(), StageSequence()
    for image_id, metadata in list_image_pages(tmp_path / "page.png"):
        project.add_image(image_id, metadata)
    (page,) = project.get_pages()
    stages.deskew_filter.set_manual_angle(page, angle)

    def rendered(order: tuple[Stage, ...]):
        options = PipelineOptions(dpi=300.0, stages=order)
        return process_page(scan, page, stages, options).image

    before = rendered(DEFAULT_STAGES)
    cost = cost_of_change(project, stages, _entries(*listed))
    change_stage_list(project, stages, _entries(*listed))

    assert bool(cost.changed) != np.array_equal(before, rendered(listed))
    assert cost.unmeasured == 0
