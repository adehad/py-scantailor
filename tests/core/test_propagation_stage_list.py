"""Settings carried between stages and pages follow the project's stage list."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scantailor.core import pipeline
from scantailor.core.models import Dpi, ImageId, PageId
from scantailor.core.pipeline import PipelineOptions, process_page
from scantailor.core.project import ImageMetadata, Project, StageListEntry
from scantailor.core.propagation import (
    adopt_stored_page_counts,
    apply_select_content,
    propagate_content_boxes,
    propagate_page_orientations,
)
from scantailor.core.stage_findings import StageListError
from scantailor.core.stage_list import change_stage_list, store_settings
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.core.stages import Stage
from scantailor.filters.select_content.content_box import ContentBox, PageBox
from scantailor.filters.select_content.detection import ContentDetectionMode
from scantailor.filters.select_content.params import Params as SelectContentParams
from tests.core.dark_pages import printed_page

SCAN = printed_page(angle=2.0)
HEIGHT, WIDTH = SCAN.shape
CONTENT_FIRST = tuple(pipeline.DEFAULT_STAGES[i] for i in (0, 1, 3, 2, 4, 5))
DRAWN = ContentBox(x=150, y=200, width=600, height=900)


def _without(dropped: Stage) -> tuple[Stage, ...]:
    return tuple(stage for stage in pipeline.DEFAULT_STAGES if stage != dropped)


def _entries(stage_list: tuple[Stage, ...]) -> list[StageListEntry]:
    return [StageListEntry(id=each.id, version=each.version) for each in stage_list]


def _project(stage_list: tuple[Stage, ...], *names: str, width: int = WIDTH) -> Project:
    """Build a project of upright pages of the size of :data:`SCAN`.

    Args:
        stage_list (tuple[Stage, ...]): Its stages.
        *names (str): A name for each scan.
        width (int): Width of the scans.
    """
    project = Project(stages=_entries(stage_list))
    for name in names:
        metadata = ImageMetadata(width=width, height=HEIGHT, dpi=Dpi.uniform(300))
        project.add_image(ImageId(file_path=Path(name)), metadata)
    return project


def _run(
    page: PageId, stages: StageSequence, stage_list: tuple[Stage, ...], end: FilterStage
) -> None:
    options = PipelineOptions(stages=stage_list, end_stage=end, dpi=300.0)
    process_page(SCAN, page, stages, options)


@pytest.mark.parametrize(
    "stage_list",
    [CONTENT_FIRST, _without(pipeline.deskew), _without(pipeline.select_content)],
    ids=["content first", "no deskew", "no select content"],
)
def test_the_size_worked_out_from_stored_numbers_is_the_one_a_run_measures(stage_list):
    project = _project(stage_list, "a.png")
    (page,) = project.get_pages()
    stages = StageSequence()
    _run(page, stages, stage_list, FilterStage.PAGE_LAYOUT)
    layout = stages.page_layout_filter
    measured = layout.get_aggregate_hard_size()
    layout.settings.invalidate_content_size(page)

    propagate_content_boxes(project, stages, stage_list)

    worked_out = layout.get_aggregate_hard_size()
    assert worked_out.width_mm == pytest.approx(measured.width_mm)
    assert worked_out.height_mm == pytest.approx(measured.height_mm)


def test_a_page_deskew_has_not_seen_has_no_size_when_deskew_is_below_the_content():
    project = _project(CONTENT_FIRST, "a.png")
    (page,) = project.get_pages()
    stages = StageSequence()
    _run(page, stages, CONTENT_FIRST, FilterStage.SELECT_CONTENT)

    propagate_content_boxes(project, stages, CONTENT_FIRST)

    assert not stages.page_layout_filter.settings.check_everything_defined([page])


def test_a_page_select_content_has_not_seen_has_no_size_when_deskew_is_below_it():
    project = _project(CONTENT_FIRST, "a.png")
    (page,) = project.get_pages()
    stages = StageSequence()
    stages.deskew_filter.set_manual_angle(page, 2.0)

    propagate_content_boxes(project, stages, CONTENT_FIRST)

    assert not stages.page_layout_filter.settings.check_everything_defined([page])


def test_a_copied_box_is_placed_in_the_unturned_view_above_deskew():
    project = _project(CONTENT_FIRST, "a.png", "b.png")
    source, target = project.get_pages()
    stages = StageSequence()
    stages.deskew_filter.set_manual_angle(target, 5.0)
    stages.select_content_filter.set_manual_content(source, DRAWN)

    apply_select_content(
        stages, source, [target], project=project, stage_list=CONTENT_FIRST
    )

    copied = stages.select_content_filter.get_params(target)
    np.testing.assert_allclose(copied.dependencies.view_transform, np.eye(3))


def test_a_copied_box_keeps_its_size_on_a_page_last_run_under_another_list():
    project = _project(pipeline.DEFAULT_STAGES, "a.png", "b.png")
    source, target = project.get_pages()
    stages = StageSequence()
    stages.deskew_filter.set_manual_angle(target, 5.0)
    _run(target, stages, pipeline.DEFAULT_STAGES, FilterStage.SELECT_CONTENT)

    change_stage_list(project, stages, _entries(CONTENT_FIRST))
    stages.select_content_filter.set_manual_content(source, DRAWN)
    apply_select_content(
        stages, source, [target], project=project, stage_list=CONTENT_FIRST
    )
    _run(target, stages, CONTENT_FIRST, FilterStage.SELECT_CONTENT)

    copied = stages.select_content_filter.get_params(target).content_box
    assert (copied.width, copied.height) == pytest.approx((DRAWN.width, DRAWN.height))


def test_a_page_box_drawn_after_a_list_change_is_copied_before_the_next_run():
    project = _project(pipeline.DEFAULT_STAGES, "a.png", "b.png")
    source, target = project.get_pages()
    stages = StageSequence()
    stages.deskew_filter.set_manual_angle(source, 5.0)
    _run(source, stages, pipeline.DEFAULT_STAGES, FilterStage.SELECT_CONTENT)
    box = PageBox(**DRAWN.model_dump())

    change_stage_list(project, stages, _entries(CONTENT_FIRST))
    selection = stages.select_content_filter
    selection.set_manual_page(source, box, np.eye(3).tolist())
    apply_select_content(
        stages, source, [target], project=project, stage_list=CONTENT_FIRST
    )

    assert selection.get_params(target).page_box == box


def test_an_automatic_box_is_found_again_when_the_list_changes():
    project = _project(pipeline.DEFAULT_STAGES, "a.png")
    (page,) = project.get_pages()
    stages, fresh = StageSequence(), StageSequence()
    _run(page, stages, pipeline.DEFAULT_STAGES, FilterStage.SELECT_CONTENT)

    change_stage_list(project, stages, _entries(CONTENT_FIRST))
    _run(page, stages, CONTENT_FIRST, FilterStage.SELECT_CONTENT)
    _run(page, fresh, CONTENT_FIRST, FilterStage.SELECT_CONTENT)

    found = stages.select_content_filter.get_params(page)
    assert found == fresh.select_content_filter.get_params(page)


def test_a_drawn_box_without_a_view_stays_on_its_content_when_the_list_changes():
    project = _project(pipeline.DEFAULT_STAGES, "a.png")
    (page,) = project.get_pages()
    stages = StageSequence()
    stages.deskew_filter.set_manual_angle(page, 5.0)
    imported = SelectContentParams(
        content_box=DRAWN, content_detection_mode=ContentDetectionMode.MANUAL
    )
    selection = stages.select_content_filter
    selection.set_params(page, imported)

    change_stage_list(project, stages, _entries(CONTENT_FIRST))
    _run(page, stages, CONTENT_FIRST, FilterStage.SELECT_CONTENT)
    assert selection.get_params(page).content_box != DRAWN
    _run(page, stages, pipeline.DEFAULT_STAGES, FilterStage.SELECT_CONTENT)

    assert selection.get_params(page).content_box == DRAWN


@pytest.mark.parametrize("readable", [True, False])
def test_a_box_of_an_image_without_a_size_stays_put_or_stops_the_change(
    tmp_path, readable
):
    path = tmp_path / "a.png"
    if readable:
        Image.fromarray(SCAN).save(path)
    project = _project(pipeline.DEFAULT_STAGES, str(path))
    project.images[0].metadata = ImageMetadata()
    (page,) = project.get_pages()
    stages = StageSequence()
    stages.deskew_filter.set_manual_angle(page, 5.0)
    selection = stages.select_content_filter
    imported = SelectContentParams(
        content_box=DRAWN, content_detection_mode=ContentDetectionMode.MANUAL
    )
    selection.set_params(page, imported)

    if not readable:
        with pytest.raises(StageListError, match=r'"a\.png" cannot be read'):
            change_stage_list(project, stages, _entries(CONTENT_FIRST))
        assert project.stages == _entries(pipeline.DEFAULT_STAGES)
        assert selection.get_params(page) == imported
        return
    change_stage_list(project, stages, _entries(CONTENT_FIRST))
    _run(page, stages, CONTENT_FIRST, FilterStage.SELECT_CONTENT)
    _run(page, stages, pipeline.DEFAULT_STAGES, FilterStage.SELECT_CONTENT)
    assert selection.get_params(page).content_box == DRAWN


def test_a_drawn_box_without_a_view_gets_none_when_a_newer_deskew_is_listed():
    project = _project(pipeline.DEFAULT_STAGES, "a.png")
    project.stages[2] = StageListEntry(id=pipeline.deskew.id, version=2)
    (page,) = project.get_pages()
    stages = StageSequence()
    selection = stages.select_content_filter
    imported = SelectContentParams(
        content_box=DRAWN, content_detection_mode=ContentDetectionMode.MANUAL
    )
    selection.set_params(page, imported)

    change_stage_list(project, stages, _entries(CONTENT_FIRST))
    store_settings(project, stages)

    assert selection.get_params(page) == imported


def test_a_wide_scan_keeps_its_page_count_and_split_without_split_pages():
    project = _project(_without(pipeline.split_pages), "a.png", width=2 * WIDTH)
    (page,) = project.get_pages()
    stages = StageSequence()
    split = stages.page_split_filter
    split.detect_split(np.hstack([SCAN, SCAN]), page)
    stored = split.get_params(page)

    assert propagate_page_orientations(project, stages) == []
    assert adopt_stored_page_counts(project, stages, [page.image_id]) == []

    assert project.images[0].num_sub_pages == 1
    assert split.get_params(page) == stored
