"""A manual angle keeps the detected one, and Auto goes back to it."""

from pathlib import Path

import pytest

from scantailor.core.models import ImageId, OrthogonalRotation, PageId, SubPage
from scantailor.core.pipeline import PipelineOptions, process_page
from scantailor.core.propagation import apply_deskew
from scantailor.core.stage_params import (
    apply_stage_params,
    collect_stage_params,
)
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.deskew import filter as deskew_filter
from scantailor.filters.deskew.filter import Filter, find_oblique
from scantailor.filters.deskew.params import Params

from .synthetic_pages import sheared_page

PAGE = PageId(
    image_id=ImageId(file_path=Path("/scan.tiff")), sub_page=SubPage.SINGLE_PAGE
)
OTHER = PageId(
    image_id=ImageId(file_path=Path("/other.tiff")), sub_page=SubPage.SINGLE_PAGE
)


@pytest.fixture
def detections(monkeypatch: pytest.MonkeyPatch) -> list[PageId]:
    """The page of every detection that runs."""
    seen: list[PageId] = []
    real = Filter.detect_skew

    def counting(self, image, page_id, **kwargs):
        seen.append(page_id)
        return real(self, image, page_id, **kwargs)

    monkeypatch.setattr(Filter, "detect_skew", counting)
    return seen


def _run(stages: StageSequence, page: PageId = PAGE) -> Params:
    process_page(
        sheared_page(4.0),
        page,
        stages,
        PipelineOptions(end_stage=FilterStage.DESKEW, dpi=300.0),
    )
    return stages.deskew_filter.get_params(page)


@pytest.fixture
def stages(detections: list[PageId]) -> StageSequence:
    """Stages with the rotation and the oblique angle of ``PAGE`` detected."""
    sequence = StageSequence()
    sequence.deskew_filter.auto_oblique_default = True
    found = _run(sequence)
    assert found.oblique_angle_deg != 0.0
    assert detections == [PAGE]
    detections.clear()
    return sequence


def test_auto_after_a_manual_rotation_restores_the_detected_one(stages, detections):
    deskew = stages.deskew_filter
    detected = deskew.get_params(PAGE)
    deskew.set_manual_angle(PAGE, 5.0)
    assert _run(stages).deskew_angle_deg == 5.0

    deskew.redetect_rotation(PAGE)

    assert deskew.get_params(PAGE) == detected
    assert _run(stages) == detected
    assert detections == []


def test_auto_after_a_manual_oblique_restores_the_detected_one(stages, detections):
    deskew = stages.deskew_filter
    detected = deskew.get_params(PAGE)
    deskew.set_manual_oblique(PAGE, 0.0)
    _run(stages)

    deskew.redetect_oblique(PAGE)

    assert deskew.get_params(PAGE) == detected
    assert _run(stages) == detected
    assert detections == []


def test_auto_detects_when_the_page_was_turned_under_the_manual_angle(
    stages, detections
):
    deskew = stages.deskew_filter
    deskew.set_manual_angle(PAGE, 5.0)
    stages.fix_orientation_filter.set_rotation(
        PAGE.image_id, OrthogonalRotation(degrees=180)
    )

    deskew.redetect_rotation(PAGE)
    _run(stages)

    assert detections == [PAGE]


def test_auto_detects_when_the_method_changed_under_the_manual_angle(stages):
    deskew = stages.deskew_filter
    deskew.set_manual_angle(PAGE, 5.0)
    deskew.content_based = False

    deskew.redetect_rotation(PAGE)

    assert not deskew.is_rotation_known(PAGE)


def test_auto_oblique_is_measured_again_under_another_rotation(stages, detections):
    deskew = stages.deskew_filter
    deskew.set_manual_oblique(PAGE, 0.0)
    deskew.set_manual_angle(PAGE, 3.0)

    deskew.redetect_oblique(PAGE)
    _run(stages)

    assert detections == [PAGE]


def test_auto_rotation_detects_when_the_oblique_was_measured_under_the_manual_one(
    stages, detections
):
    """Restoring the rotation would leave an oblique angle that belongs to another."""
    deskew = stages.deskew_filter
    deskew.set_manual_angle(PAGE, 3.0)
    deskew.redetect_oblique(PAGE)
    _run(stages)
    detections.clear()

    deskew.redetect_rotation(PAGE)
    _run(stages)

    assert detections == [PAGE]


def test_auto_oblique_detects_when_the_page_was_turned_under_the_manual_one(
    stages, detections
):
    deskew = stages.deskew_filter
    deskew.set_manual_oblique(PAGE, 0.0)
    stages.fix_orientation_filter.set_rotation(
        PAGE.image_id, OrthogonalRotation(degrees=180)
    )

    deskew.redetect_oblique(PAGE)
    _run(stages)

    assert detections == [PAGE]


def test_auto_rotation_during_an_oblique_detection_detects_both_again(
    stages, monkeypatch
):
    """The oblique angle under way belongs to the manual rotation the user left."""
    deskew = stages.deskew_filter
    detected = deskew.get_params(PAGE)
    deskew.set_manual_angle(PAGE, 3.0)
    deskew.set_manual_oblique(PAGE, 0.0)
    deskew.redetect_oblique(PAGE)

    def click_auto_meanwhile(*args):
        monkeypatch.undo()
        deskew.redetect_rotation(PAGE)
        return find_oblique(*args)

    monkeypatch.setattr(deskew_filter, "find_oblique", click_auto_meanwhile)
    _run(stages)

    assert _run(stages) == detected


def test_a_late_oblique_result_leaves_a_newer_detection_settled(stages, monkeypatch):
    deskew = stages.deskew_filter
    detected = deskew.get_params(PAGE)
    deskew.set_manual_angle(PAGE, 3.0)
    deskew.redetect_oblique(PAGE)

    def finish_a_newer_run_meanwhile(*args):
        monkeypatch.undo()
        deskew.redetect_rotation(PAGE)
        assert _run(stages) == detected
        return find_oblique(*args)

    monkeypatch.setattr(deskew_filter, "find_oblique", finish_a_newer_run_meanwhile)

    assert _run(stages) == detected


def test_auto_on_an_automatic_page_still_detects_again(stages, detections):
    stages.deskew_filter.redetect_rotation(PAGE)
    _run(stages)

    assert detections == [PAGE]


def test_a_project_keeps_the_detected_angle_under_the_manual_one(stages, detections):
    detected = stages.deskew_filter.get_params(PAGE)
    stages.deskew_filter.set_manual_angle(PAGE, 5.0)
    reopened = StageSequence()
    apply_stage_params(reopened, collect_stage_params(stages, [PAGE]))

    reopened.deskew_filter.redetect_rotation(PAGE)

    assert _run(reopened) == detected
    assert detections == []


def test_apply_to_never_hands_over_the_sources_detected_angle(stages, detections):
    deskew = stages.deskew_filter
    deskew.set_manual_angle(PAGE, 5.0)
    apply_deskew(stages, PAGE, [OTHER])

    deskew.redetect_rotation(OTHER)
    _run(stages, OTHER)

    assert detections == [OTHER]


def test_apply_to_auto_restores_a_targets_own_detected_angle(stages, detections):
    deskew = stages.deskew_filter
    detected = deskew.get_params(PAGE)
    _run(stages, OTHER)
    detections.clear()
    deskew.set_manual_angle(PAGE, 5.0)

    apply_deskew(stages, OTHER, [PAGE], apply_oblique=False)

    assert _run(stages) == detected
    assert detections == []
