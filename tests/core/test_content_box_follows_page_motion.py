"""Hand-drawn boxes stay on their content when the page moves under them.

The boxes are stored in the cropped and deskewed page's coordinates, so moving a
cutter or turning the page shifts the page under them. Each box is mapped from
the view it was drawn in into the new view, then clipped to the page box (or,
for the page box, to the image).
"""

from pathlib import Path

import numpy as np
import pytest

from scantailor.core.models import Dpi, ImageId, PageId, SubPage
from scantailor.core.page_geometry import build_transformation
from scantailor.core.pipeline import PipelineOptions, process_page
from scantailor.core.project import ImageInfo, ImageMetadata, Project
from scantailor.core.propagation import apply_select_content
from scantailor.core.stage_sequence import FilterStage, StageSequence
from scantailor.filters.select_content.content_box import ContentBox, PageBox
from scantailor.filters.select_content.dependencies import Dependencies
from scantailor.filters.select_content.detection import (
    ContentDetectionMode,
    PageDetectionMode,
)
from scantailor.filters.select_content.filter import Filter
from scantailor.filters.select_content.params import Params

WIDTH = 400
HEIGHT = 300
DPI = 254.0
PAGE = PageId(
    image_id=ImageId(file_path=Path("offcut.tiff")), sub_page=SubPage.SINGLE_PAGE
)
TARGET = PageId(
    image_id=ImageId(file_path=Path("target.tiff")), sub_page=SubPage.SINGLE_PAGE
)
MANUAL_BOX = ContentBox(x=50.0, y=60.0, width=110.0, height=140.0)


def _image() -> np.ndarray:
    return np.full((HEIGHT, WIDTH), 200, dtype=np.uint8)


def _sequence(left: float, right: float) -> StageSequence:
    sequence = StageSequence()
    sequence.page_split_filter.set_manual_cutters(PAGE, left, right, WIDTH, HEIGHT)
    sequence.deskew_filter.set_manual_angle(PAGE, 0.0)
    sequence.select_content_filter.set_manual_content(PAGE, MANUAL_BOX)
    return sequence


def _run(sequence: StageSequence, page: PageId = PAGE):
    options = PipelineOptions(end_stage=FilterStage.SELECT_CONTENT, dpi=DPI)
    return process_page(_image(), page, sequence, options)


def _move_cutters(sequence: StageSequence, left: float, right: float) -> None:
    sequence.page_split_filter.set_manual_cutters(PAGE, left, right, WIDTH, HEIGHT)


def _content(sequence: StageSequence) -> ContentBox:
    return sequence.select_content_filter.get_params(PAGE).content_box


def _moved_by(dx: float, box: ContentBox = MANUAL_BOX) -> ContentBox:
    return box.model_copy(update={"x": box.x + dx})


class TestManualContentBoxStaysOnItsContent:
    def test_the_box_is_left_alone_while_the_cutters_stay(self) -> None:
        sequence = _sequence(30, 350)
        _run(sequence)

        _run(sequence)

        assert _content(sequence) == MANUAL_BOX

    def test_moving_the_left_cutter_shifts_the_box_by_the_whole_move(self) -> None:
        """The page's left edge moves 40 px right; its content is 40 px further left."""
        sequence = _sequence(30, 350)
        _run(sequence)

        _move_cutters(sequence, 70, 350)
        _run(sequence)

        assert _content(sequence) == _moved_by(-40.0)

    def test_moving_the_right_cutter_leaves_the_box_where_it_is(self) -> None:
        sequence = _sequence(30, 350)
        _run(sequence)

        _move_cutters(sequence, 30, 310)
        _run(sequence)

        assert _content(sequence) == MANUAL_BOX

    def test_moving_both_cutters_inwards_follows_the_left_one_only(self) -> None:
        sequence = _sequence(30, 350)
        _run(sequence)

        _move_cutters(sequence, 70, 310)
        _run(sequence)

        assert _content(sequence) == _moved_by(-40.0)

    def test_shifting_both_cutters_together_shifts_the_box_the_other_way(self) -> None:
        """The page outline keeps its size, yet the content under it has moved."""
        sequence = _sequence(30, 350)
        _run(sequence)

        _move_cutters(sequence, 50, 370)
        _run(sequence)

        assert _content(sequence) == _moved_by(-20.0)

    def test_the_box_is_clipped_where_the_cutter_cuts_into_it(self) -> None:
        """The left cutter passes 20 px into the box, which loses that strip."""
        sequence = _sequence(30, 350)
        _run(sequence)

        _move_cutters(sequence, 100, 350)
        _run(sequence)

        assert _content(sequence) == ContentBox(x=0.0, y=60.0, width=90.0, height=140.0)

    def test_an_automatic_box_is_detected_again_rather_than_moved(self) -> None:
        sequence = _sequence(30, 350)
        sequence.select_content_filter.reset_content_to_auto(PAGE)
        _run(sequence)

        _move_cutters(sequence, 70, 350)
        _run(sequence)

        params = sequence.select_content_filter.get_params(PAGE)
        assert params.is_content_auto()

    def test_a_manual_page_box_follows_the_content_too(self) -> None:
        sequence = _sequence(30, 350)
        sequence.select_content_filter.set_manual_page(
            PAGE, PageBox(x=20, y=0, width=300, height=HEIGHT)
        )
        _run(sequence)

        _move_cutters(sequence, 70, 350)
        _run(sequence)

        params = sequence.select_content_filter.get_params(PAGE)
        assert params.page_detection_mode is PageDetectionMode.MANUAL
        assert params.page_box == PageBox(x=0.0, y=0.0, width=280.0, height=HEIGHT)
        assert _content(sequence) == _moved_by(-40.0)

    @pytest.mark.parametrize("moves", [1, 2])
    def test_repeated_runs_move_the_box_only_when_the_view_changed(
        self, moves: int
    ) -> None:
        sequence = _sequence(30, 350)
        _run(sequence)
        _move_cutters(sequence, 70, 350)

        for _ in range(moves):
            _run(sequence)

        assert _content(sequence) == _moved_by(-40.0)

    def test_a_change_of_deskew_angle_keeps_the_box_around_its_content(self) -> None:
        sequence = _sequence(30, 350)
        _run(sequence)
        before = build_transformation(
            sequence, PAGE, (WIDTH, HEIGHT), DPI, FilterStage.SELECT_CONTENT
        )

        sequence.deskew_filter.set_manual_angle(PAGE, 2.0)
        _run(sequence)

        after = build_transformation(
            sequence, PAGE, (WIDTH, HEIGHT), DPI, FilterStage.SELECT_CONTENT
        )
        expected_centre = after.transform_point(
            *before.transform_point_back(MANUAL_BOX.center_x, MANUAL_BOX.center_y)
        )
        box = _content(sequence)
        assert (box.center_x, box.center_y) == pytest.approx(expected_centre, abs=0.01)
        assert box.width == pytest.approx(MANUAL_BOX.width, abs=5.0)
        assert box.height == pytest.approx(MANUAL_BOX.height, abs=5.0)


class TestBoxesDrawnInAnUnknownView:
    """Boxes stored without the view they were drawn in stay where they are."""

    def test_the_box_is_only_clipped(self) -> None:
        filter_ = Filter()
        filter_.set_params(
            PAGE,
            Params(
                content_detection_mode=ContentDetectionMode.MANUAL,
                content_box=MANUAL_BOX,
                dependencies=Dependencies(
                    content_detection_mode=ContentDetectionMode.MANUAL,
                    rotated_page_outline=[(0, 0), (320, 0), (320, 300), (0, 300)],
                ),
            ),
        )
        narrower = np.full((HEIGHT, 280), 200, dtype=np.uint8)

        filter_.process(
            narrower,
            PAGE,
            page_outline=[(0, 0), (280, 0), (280, 300), (0, 300)],
            view_transform=np.array([[1, 0, -70], [0, 1, 0], [0, 0, 1]], dtype=float),
        )

        assert filter_.get_params(PAGE).content_box == MANUAL_BOX


PAGE_BOX = PageBox(x=20.0, y=30.0, width=280.0, height=240.0)


def _params(sequence: StageSequence) -> Params:
    return sequence.select_content_filter.get_params(PAGE)


def _run_at_angle(sequence: StageSequence, degrees: float) -> Params:
    sequence.deskew_filter.set_manual_angle(PAGE, degrees)
    _run(sequence)
    return _params(sequence)


def _drawn_sequence() -> StageSequence:
    """Stages with both boxes drawn on the settled page, as in the window."""
    sequence = _sequence(30, 350)
    _run(sequence)
    sequence.select_content_filter.set_manual_page(PAGE, PAGE_BOX)
    sequence.select_content_filter.set_manual_content(PAGE, MANUAL_BOX)
    _run(sequence)
    return sequence


def _through_1_0_0(sequence: StageSequence) -> None:
    """Save and load the boxes with only the fields ScanTailor 1.0.0 knows."""
    known = {
        "content_box",
        "page_box",
        "content_size_mm",
        "content_detection_mode",
        "page_detection_mode",
        "fine_tune_corners",
        "dependencies",
    }
    saved = _params(sequence).model_dump(mode="json", include=known)
    sequence.select_content_filter.set_params(PAGE, Params.model_validate(saved))


class TestADrawingSurvivesEveryChangeOfView:
    """A run works the boxes out from the drawing and never changes the drawing."""

    def test_turning_the_page_and_back_three_times_restores_both_boxes_exactly(self):
        sequence = _drawn_sequence()

        for _ in range(3):
            turned = _run_at_angle(sequence, 5.0)
            assert turned.content_box != MANUAL_BOX
            back = _run_at_angle(sequence, 0.0)

        assert back.content_box == MANUAL_BOX
        assert back.page_box == PAGE_BOX

    def test_a_cutter_moved_into_the_boxes_clips_them_until_it_moves_back(self):
        sequence = _drawn_sequence()

        _move_cutters(sequence, 100, 350)
        _run(sequence)
        clipped = _params(sequence)
        _move_cutters(sequence, 30, 350)
        _run(sequence)

        assert clipped.content_box == ContentBox(x=0, y=60, width=90, height=140)
        assert clipped.page_box == PageBox(x=0, y=30, width=230, height=240)
        assert _params(sequence).content_box == MANUAL_BOX
        assert _params(sequence).page_box == PAGE_BOX

    def test_a_box_drawn_on_a_turned_page_replaces_the_earlier_drawing(self):
        sequence = _drawn_sequence()
        _run_at_angle(sequence, 5.0)
        newer = ContentBox(x=80, y=80, width=60, height=70)
        sequence.select_content_filter.set_manual_content(PAGE, newer)

        _run_at_angle(sequence, 0.0)

        assert _run_at_angle(sequence, 5.0).content_box == newer

    def test_a_detected_box_switched_to_manual_replaces_the_earlier_drawing(self):
        sequence = _drawn_sequence()
        filter_ = sequence.select_content_filter
        filter_.disable_content_detection(PAGE)
        whole_page = _run_at_angle(sequence, 5.0).content_box
        filter_.set_params(
            PAGE,
            _params(sequence).with_content_box(whole_page, ContentDetectionMode.MANUAL),
        )

        assert _run_at_angle(sequence, 5.0).content_box == whole_page

    def test_restoring_earlier_params_restores_their_drawing(self):
        sequence = _drawn_sequence()
        earlier = _params(sequence)
        filter_ = sequence.select_content_filter
        filter_.set_manual_content(PAGE, ContentBox(x=1, y=2, width=30, height=40))
        _run_at_angle(sequence, 5.0)

        filter_.set_params(PAGE, earlier)
        _run_at_angle(sequence, 5.0)

        assert _run_at_angle(sequence, 0.0).content_box == MANUAL_BOX

    def test_a_saved_project_keeps_the_drawing_of_a_turned_page(self):
        sequence = _drawn_sequence()
        turned = _run_at_angle(sequence, 5.0)

        loaded = Params.model_validate_json(turned.model_dump_json())
        sequence.select_content_filter.set_params(PAGE, loaded)

        back = _run_at_angle(sequence, 0.0)
        assert (back.content_box, back.page_box) == (MANUAL_BOX, PAGE_BOX)


class TestProjectsSavedBy100:
    """1.0.0 stores the boxes and the view they are in, but no drawing."""

    def test_its_boxes_become_the_drawing_and_stop_growing(self):
        sequence = _drawn_sequence()
        _through_1_0_0(sequence)

        for _ in range(3):
            _run_at_angle(sequence, 5.0)
            back = _run_at_angle(sequence, 0.0)

        assert (back.content_box, back.page_box) == (MANUAL_BOX, PAGE_BOX)

    def test_it_reads_the_boxes_in_the_view_stored_with_them(self):
        sequence = _drawn_sequence()
        turned = _run_at_angle(sequence, 5.0)

        _through_1_0_0(sequence)

        view = build_transformation(
            sequence, PAGE, (WIDTH, HEIGHT), DPI, FilterStage.SELECT_CONTENT
        )
        reopened = _params(sequence)
        np.testing.assert_allclose(reopened.dependencies.view_transform, view.transform)
        assert _run_at_angle(sequence, 5.0).content_box == turned.content_box


class TestApplyToBeforeTheTargetRuns:
    """The target's left cutter stands at 50 for the copy and moves to 70 after it."""

    PROJECT = Project(
        images=[
            ImageInfo(
                id=TARGET.image_id,
                metadata=ImageMetadata(
                    width=WIDTH, height=HEIGHT, dpi=Dpi.uniform(int(DPI))
                ),
            )
        ]
    )

    @staticmethod
    def _cut_target(sequence: StageSequence, left: float) -> None:
        sequence.page_split_filter.set_manual_cutters(TARGET, left, 370, WIDTH, HEIGHT)

    @pytest.mark.parametrize("processed", [False, True])
    @pytest.mark.parametrize("copies", [1, 2])
    def test_a_copied_box_follows_the_cutter(self, processed, copies):
        sequence = _sequence(30, 350)
        _run(sequence)
        self._cut_target(sequence, 50)
        if processed:
            _run(sequence, TARGET)

        for _ in range(copies):
            apply_select_content(sequence, PAGE, [TARGET], project=self.PROJECT)
        self._cut_target(sequence, 70)
        _run(sequence, TARGET)

        copied = sequence.select_content_filter.get_params(TARGET).content_box
        assert copied == _moved_by(-20.0)

    def test_a_second_copy_is_placed_on_the_page_as_it_is_then(self):
        sequence = _sequence(30, 350)
        _run(sequence)
        self._cut_target(sequence, 10)
        _run(sequence, TARGET)
        apply_select_content(sequence, PAGE, [TARGET], project=self.PROJECT)
        self._cut_target(sequence, 50)

        apply_select_content(sequence, PAGE, [TARGET], project=self.PROJECT)
        _run(sequence, TARGET)

        copied = sequence.select_content_filter.get_params(TARGET).content_box
        assert copied == MANUAL_BOX

    def test_a_kept_box_follows_the_cutter(self):
        sequence = _sequence(30, 350)
        _run(sequence)
        self._cut_target(sequence, 50)
        sequence.select_content_filter.set_manual_content(TARGET, MANUAL_BOX)

        apply_select_content(
            sequence, PAGE, [TARGET], apply_content_box=False, project=self.PROJECT
        )
        self._cut_target(sequence, 70)
        _run(sequence, TARGET)

        kept = sequence.select_content_filter.get_params(TARGET).content_box
        assert kept == _moved_by(-20.0)
